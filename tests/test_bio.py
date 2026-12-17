"""CPU validation for the biosequence (RNA / cDNA) causal-LM modality.

Covers: alphabet contract shared with the builder; config derivation and
presets; model forward shape, sliced softcapped logits and the loss; the
index-driven reader (filters, rank sharding, deterministic val order) and the
packing loader on a tiny built dataset; eval metrics; config round trip;
registration. Skips without pyarrow/numpy.

Run: uv run python tests/test_bio.py
"""
from __future__ import annotations

import gzip
import importlib.util
import math
import os
import random
import shutil
import sys
import tempfile
from dataclasses import asdict

import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
try:
    import numpy as np
    import pyarrow  # noqa: F401
except ModuleNotFoundError as e:
    print(f"SKIP test_bio: {e}")
    sys.exit(0)

from acuity.bio.config import BIO_PRESETS, BioConfig, bio_config_preset
from acuity.bio.data import (EOS, MASK, KmerLayout, kmer_layout, BioIndexDataset, BioPackingLoader, SyntheticBioDataset,
                             alphabet, chunk_doc, translation_table)
from acuity.bio.eval import evaluate_bio_loss_metrics
from acuity.bio.model import BioLM
from acuity.modality import MODALITIES, get_modality

spec = importlib.util.spec_from_file_location("bio_prepare", os.path.join(REPO, "scripts", "bio_prepare.py"))
B = importlib.util.module_from_spec(spec)
sys.modules["bio_prepare"] = B
spec.loader.exec_module(B)


def _raises(fn):
    try:
        fn()
        return False
    except AssertionError:
        return True


def check(name, cond):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}")
    return bool(cond)


def _cfg(**kw):
    base = dict(kind="cdna", num_layers=2, dim_embd=64, dim_head=16, seq_len=32)
    base.update(kw)
    return BioConfig(**base)


def _tiny_dataset(tmp, rng):
    """Build a tiny real dataset through the builder (two kingdoms, a held-out species)."""
    root = os.path.join(tmp, "src")
    for kdir, sps in {"Animal16": ["Cat", "Goat"], "Plant16": ["Rice"]}.items():
        for sp in sps:
            d = os.path.join(root, kdir, sp); os.makedirs(d)
            recs = []
            for i in range(300):
                L = rng.randint(8, 120)
                seq = "".join(rng.choice("ACGT" * 50 + "N") for _ in range(L))
                recs.append((f"T{sp}{i}.1 cdna A:1:{i}:{i+L}:1 gene:G{i}", seq))
            fai, off, chunks = [], 0, []
            for hdr, seq in recs:
                h = f">{hdr}\n".encode(); chunks.append(h); off += len(h)
                fai.append((hdr.split()[0], len(seq), off, 60, 61))
                body = "".join(seq[j:j + 60] + "\n" for j in range(0, len(seq), 60)).encode()
                chunks.append(body); off += len(body)
            with gzip.open(os.path.join(d, "cdna.fa.bgz"), "wb") as f:
                f.write(b"".join(chunks))
            with open(os.path.join(d, "cdna.fa.bgz.fai"), "w") as f:
                for r in fai:
                    f.write("\t".join(map(str, r)) + "\n")
    out = os.path.join(tmp, "out")
    B.build(root, out, "cdna", workers=2)
    return out


def main() -> int:
    oks = []
    # alphabet contract: one definition, both sides
    oks.append(check("alphabet contract shared with the builder",
                     B.alphabet is alphabet and B.translation_table is translation_table and B.EOS == EOS))
    a = alphabet("cdna")
    oks.append(check("vocab size cdna 6, EOS = 0", a["vocab_size"] == 6 and a["token"]["<eos>"] == 0))
    # config
    c = _cfg()
    oks.append(check("embed padded to 8, head sliced to vocab", c.embed_vocab_size == 8 and c.vocab_size == 6))
    oks.append(check("baseline scale = sqrt(dim_head)", math.isclose(c.softmax_scale, 4.0)))
    oks.append(check("presets d8..d30", set(BIO_PRESETS) == {"d8", "d12", "d20", "d26", "d30"}
                     and bio_config_preset("d8").dim_embd == 512))
    try:
        _cfg(kind="rna"); oks.append(check("bad kind rejected", False))
    except AssertionError:
        oks.append(check("bad kind rejected", True))
    # model
    torch.manual_seed(0)
    m = BioLM(c); m.init_weights()
    x = torch.randint(0, c.vocab_size, (2, c.seq_len))
    logits = m(x)
    oks.append(check("forward → [B,T,vocab] fp32 softcapped", tuple(logits.shape) == (2, c.seq_len, 6)
                     and logits.dtype == torch.float32 and float(logits.detach().abs().max()) < 15.0))
    mod = get_modality("bio")
    loss = mod.loss(logits, x)
    oks.append(check("loss finite ≈ ln(6) at init", math.isfinite(float(loss)) and abs(float(loss) - math.log(6)) < 0.5))
    # groups
    from acuity.optimizer import GroupBuilder
    from acuity.config import OptimizerConfig
    groups = m.optim_param_spec(GroupBuilder(OptimizerConfig()))
    oks.append(check("6 optimizer groups (fixed s)", len(groups) == 6))
    # chunking + synthetic loader (BOS-aligned rows)
    pieces = list(chunk_doc(list(range(1, 71)), max_doc_len=33))
    oks.append(check("chunk_doc: delimiter-prefixed pieces ≤ max_doc_len, tails kept",
                     [len(p) for p in pieces] == [33, 33, 7] and all(p[0] == EOS for p in pieces)
                     and sum(len(p) - 1 for p in pieces) == 70))
    ld = iter(BioPackingLoader(SyntheticBioDataset(6, seed=1, max_doc_len=33), batch_size=2, seq_len=32))
    x0, y0, st = next(ld); x1, _, _ = next(ld)
    oks.append(check("packing loader shapes + shift", tuple(x0.shape) == (2, 32) and torch.equal(x0[:, 1:], y0[:, :-1])
                     and int(y0.max()) < 6 and int(x0.min()) >= 0))
    oks.append(check("every row starts with the delimiter (as text rows start with BOS)",
                     bool((x0[:, 0] == EOS).all()) and bool((x1[:, 0] == EOS).all())))
    # real tiny dataset through the builder
    tmp = tempfile.mkdtemp()
    try:
        out = _tiny_dataset(tmp, random.Random(3))
        ds = BioIndexDataset("cdna", "train", data_dir=out, min_length=32, max_unknown_frac=0.10, shuffle=True, seed=0)
        oks.append(check("index filter drops short sequences", ds.n_kept < ds.n_total and ds.n_kept > 0))
        seq = next(iter(ds))
        oks.append(check("sequence yields a delimiter-prefixed document", isinstance(seq, np.ndarray) and seq.dtype == np.int64 and seq[0] == EOS
                         and all(1 <= t < 6 for t in seq[1:]) and len(seq) >= 33))
        dsc = BioIndexDataset("cdna", "train", data_dir=out, min_length=32, shuffle=False, max_doc_len=40)
        oks.append(check("index reader chunks long sequences to max_doc_len", all(len(d) <= 40 and d[0] == EOS
                         for d, _ in zip(iter(dsc), range(50)))))
        r0 = BioIndexDataset("cdna", "train", data_dir=out, rank=0, world_size=2, seed=0)
        r1 = BioIndexDataset("cdna", "train", data_dir=out, rank=1, world_size=2, seed=0)
        oks.append(check("rank sharding partitions the rows", len(r0.rows) + len(r1.rows) == ds.n_kept
                         and not set(r0.rows.tolist()) & set(r1.rows.tolist())))
        v1 = BioIndexDataset("cdna", "val", data_dir=out, shuffle=False); v2 = BioIndexDataset("cdna", "val", data_dir=out, shuffle=False)
        oks.append(check("val order deterministic", np.array_equal(next(iter(v1)), next(iter(v2)))))
        vs = BioIndexDataset("cdna", "val_species", data_dir=out, shuffle=False)
        oks.append(check("val_species split readable (held-out Goat)", vs.n_kept > 0))
        ld = iter(BioPackingLoader(ds, batch_size=2, seq_len=32))
        xb, yb, _ = next(ld)
        oks.append(check("loader over the real index: tokens in vocab, rows BOS-aligned",
                         int(xb.max()) < 6 and tuple(xb.shape) == (2, 32) and bool((xb[:, 0] == EOS).all())))
        met = evaluate_bio_loss_metrics(m, BioPackingLoader(ds, batch_size=2, seq_len=32), steps=3)
        oks.append(check("eval metrics consistent", math.isclose(met["bpt"], met["loss"] / math.log(2)) and math.isclose(met["ppl"], math.exp(met["loss"]))))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # config round trip (checkpoint meta path)
    d = asdict(c); d = {k: v for k, v in d.items() if k in BioConfig.__dataclass_fields__}
    oks.append(check("config round trip", BioConfig(**d).vocab_size == 6 and BioConfig(**d).kind == "cdna"))
    oks.append(check("registered: 'bio' in MODALITIES, primary metric bits per symbol (= per token at k = 1)", "bio" in MODALITIES and mod.primary_metric == ("bpb", "min")))
    # ---------------- the k-mer knob ----------------
    L5 = kmer_layout("cdna", 5)
    oks.append(check("k = 1 layout is the per-symbol contract (vocab 6, no mask, all tokens one symbol)",
                     kmer_layout("cdna", 1).vocab_size == 6 and kmer_layout("cdna", 1).mask_id is None
                     and kmer_layout("cdna", 1).token_bases.tolist() == [1] * 6))
    oks.append(check("cDNA k=5 vocab = 2 + (4^5+1)+(4^4+1)+(4^3+1)+(4^2+1)+(4+1) = 1371",
                     L5.vocab_size == 1371 and L5.radix == 4))
    oks.append(check("eos 0, mask 1 reserved, full frames before residuals",
                     L5.eos_id == 0 and L5.mask_id == MASK == 1 and L5.offsets[5] == 2 and L5.offsets[4] == 2 + 1025 and L5.offsets[1] == 1371 - 5))
    a = alphabet("cdna"); T = a["token"]
    doc = [T[c] for c in "ACGTACGTACGTA"]                  # 13 symbols = 2 full frames + a 3-residual
    toks = L5.tokenize(doc)
    oks.append(check("tokenise: n//k frames then one residual, ids in the right blocks",
                     len(toks) == 3 and L5.offsets[5] < toks[0] < L5.offsets[4] and L5.offsets[5] < toks[1] < L5.offsets[4]
                     and L5.offsets[3] < toks[2] < L5.offsets[2]))
    oks.append(check("detokenise round-trips", L5.detokenize(toks) == doc))
    oks.append(check("token_bases: 5, 5, 3 for that document (eos counts 1)",
                     L5.token_bases[toks].tolist() == [5, 5, 3] and L5.token_bases[0] == 1))
    docN = [T[c] for c in "ACGTNACGTAAC"]                  # first frame has an N → <unk_5>; residual AC
    tN = L5.tokenize(docN)
    oks.append(check("a frame containing the unknown symbol collapses to <unk_ℓ>",
                     tN[0] == L5.offsets[5] and tN[1] > L5.offsets[5] and tN[2] > L5.offsets[2]
                     and L5.detokenize(tN) == [a["unknown_id"]] * 5 + docN[5:]))
    oks.append(check("frame value is big-endian base-4 (ACGTA → 0·256+1·64+2·16+3·4+0 = 108)",
                     toks[0] == L5.offsets[5] + 1 + 108))
    oks.append(check("empty document → no tokens; k must be ≥ 1", len(L5.tokenize([])) == 0 and _raises(lambda: KmerLayout("cdna", 0))))
    # config carries kmer; vocab/pad follow; k = 1 unchanged
    c5 = _cfg(kmer=5)
    oks.append(check("config kmer=5 → vocab 1371 padded 1376, mask_id 1; kmer=1 → mask_id None",
                     c5.vocab_size == 1371 and c5.embed_vocab_size == 1376 and c5.mask_id == 1 and _cfg().mask_id is None))
    oks.append(check("asdict carries kmer (checkpoint round trip)", asdict(c5)["kmer"] == 5 and BioConfig(**asdict(c5)).vocab_size == 1371))
    # per-symbol eval: bpb = nats / symbols; equals bpt at k = 1
    torch.manual_seed(0)
    m5 = BioLM(c5); m5.init_weights()
    lay = c5.layout()
    rows = torch.tensor([[0] + lay.tokenize([T[c] for c in "ACGTACGTACGTACGTACGTACGTACGTACGTA"]).tolist()[:c5.seq_len]], dtype=torch.long)
    rows = torch.cat([rows, rows[:, :1].expand(1, c5.seq_len + 1 - rows.shape[1])], dim=1) if rows.shape[1] < c5.seq_len + 1 else rows
    x, y = rows[:, :-1], rows[:, 1:]
    r5 = evaluate_bio_loss_metrics(m5, [(x, y, {})], 1, token_bases=lay.token_bases)
    nb = int(lay.token_bases[y.view(-1)].sum())
    oks.append(check("bpb = total nats / symbols covered, bases_per_token reported",
                     abs(r5["bpb"] - r5["loss"] * y.numel() / nb / math.log(2)) < 1e-6 and abs(r5["bases_per_token"] - nb / y.numel()) < 1e-9))
    r1 = evaluate_bio_loss_metrics(m, [(torch.randint(0, 6, (2, c.seq_len)), torch.randint(0, 6, (2, c.seq_len)), {})], 1,
                                   token_bases=c.layout().token_bases)
    oks.append(check("at k = 1 bpb == bpt exactly", r1["bpb"] == r1["bpt"] and r1["bases_per_token"] == 1.0))
    # loader on the tiny real dataset at k = 5: rows delimiter-aligned, tokens in range, symbol count preserved
    with tempfile.TemporaryDirectory() as tmp:
        rng = random.Random(0)
        out = _tiny_dataset(tmp, rng)
        ds5 = BioIndexDataset("cdna", "train", data_dir=out, min_length=8, max_unknown_frac=0.5, shuffle=False, kmer=5)
        ds1 = BioIndexDataset("cdna", "train", data_dir=out, min_length=8, max_unknown_frac=0.5, shuffle=False, kmer=1)
        it5, it1 = iter(ds5), iter(ds1)
        d5, d1 = next(it5), next(it1)
        while a["unknown_id"] in d1[1:]:                       # the round trip is exact only without unknowns
            d5, d1 = next(it5), next(it1)
        oks.append(check("k=5 loader: doc starts with the delimiter, tokens < vocab, symbol count preserved, round-trips",
                         d5[0] == EOS and int(max(d5)) < 1371 and int(lay.token_bases[d5[1:]].sum()) == len(d1) - 1
                         and lay.detokenize(d5[1:]) == d1[1:].tolist()))
        ld = BioPackingLoader(ds5, batch_size=2, seq_len=32)
        x5, y5, _ = next(iter(ld))
        oks.append(check("k=5 packed rows: position 0 is the delimiter, shape [B, T]",
                         tuple(x5.shape) == (2, 32) and bool((x5[:, 0] == EOS).all())))
        # chunking of a long document happens in tokens, so frames never straddle a chunk
        long_doc = [T["A"], T["C"], T["G"], T["T"]] * 50                       # 200 symbols → 40 frames
        ds_chunk = list(chunk_doc(lay.tokenize(long_doc), 17))                   # 16 tokens per chunk + delimiter
        oks.append(check("chunks fall on frame boundaries (40 frames → 16 + 16 + 8 tokens, each chunk delimiter-led)",
                         [len(c) - 1 for c in ds_chunk] == [16, 16, 8] and all(c[0] == EOS for c in ds_chunk)
                         and lay.detokenize(np.concatenate([c[1:] for c in ds_chunk])) == long_doc))
    # modality CLI carries --kmer
    import argparse
    pr = argparse.ArgumentParser(); mod.add_cli_args(pr)
    ns = pr.parse_args(["--kmer", "3"])
    oks.append(check("--kmer flag registered (default 1)", ns.kmer == 3 and pr.parse_args([]).kmer == 1))
    # the head lr scale touches only the two head groups
    from acuity.bio.modality import bio_opt_config
    from acuity.config import BudgetConfig
    bud = BudgetConfig(device_batch_size=1, device_world_size=1, num_scaling_params=1000, num_ref_params=1000,
                       target_param_data_ratio=1.0, target_seq_len=32)
    o1, o4 = bio_opt_config(bud, 1.0), bio_opt_config(bud, 0.25)
    oks.append(check("head_lr_scale 0.25: embedding + unembedding lr × 0.25, matrix lr unchanged, 1.0 = the shared recipe",
                     abs(o4.embedding_lr - 0.25 * o1.embedding_lr) < 1e-12 and abs(o4.unembedding_lr - 0.25 * o1.unembedding_lr) < 1e-12
                     and o4.matrix_lr == o1.matrix_lr and o1.embedding_lr == 0.2 * bud.lr_scale))
    ns = pr.parse_args(["--head-lr-scale", "0.25"])
    oks.append(check("--head-lr-scale flag registered (default 1.0)", ns.head_lr_scale == 0.25 and pr.parse_args([]).head_lr_scale == 1.0))
    n = sum(oks); print(f"{n}/{len(oks)} bio checks passed")
    return 0 if n == len(oks) else 1


if __name__ == "__main__":
    sys.exit(main())
