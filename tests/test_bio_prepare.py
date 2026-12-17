"""CPU validation for the dataset builder (`scripts/bio_prepare.py`) on a
synthetic two-kingdom corpus. Checks the alphabet mapping,
deterministic splits, the parquet tables, and that `--validate`
passes on a correct build and fails on a corrupted one. Skips cleanly without
pyarrow/numpy.

Run: uv run python tests/test_bio_prepare.py
"""
from __future__ import annotations

import gzip
import importlib.util
import os
import random
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    import numpy  # noqa: F401
    import pyarrow.parquet as pq
except ModuleNotFoundError as e:
    print(f"SKIP test_bio_prepare: {e}")
    sys.exit(0)

spec = importlib.util.spec_from_file_location("bio_prepare", os.path.join(REPO, "scripts", "bio_prepare.py"))
B = importlib.util.module_from_spec(spec)
sys.modules["bio_prepare"] = B      # pickling worker fns by reference needs the name
spec.loader.exec_module(B)

SPECIES = {"Animal16": ["Cat", "Goat", "Human"], "Plant16": ["Rice", "Potato"]}


def write_fasta(path, records, width=60):
    """gzip FASTA + a .fai (name, length, offset, linebases, linewidth)."""
    fai, offset, chunks = [], 0, []
    for hdr, seq in records:
        h = f">{hdr}\n".encode()
        chunks.append(h); offset += len(h)
        lines = [seq[i:i + width] for i in range(0, len(seq), width)] or [""]
        fai.append((hdr.split()[0], len(seq), offset, width, width + 1))
        body = "".join(l + "\n" for l in lines).encode()
        chunks.append(body); offset += len(body)
    with gzip.open(path, "wb") as f:
        f.write(b"".join(chunks))
    with open(path + ".fai", "w") as f:
        for r in fai:
            f.write("\t".join(map(str, r)) + "\n")


def make_root(root, rng):
    for kdir, sps in SPECIES.items():
        for k, sp in enumerate(sps):
            d = os.path.join(root, kdir, sp); os.makedirs(d)
            cd = []
            for i in range(400):
                L = rng.randint(20, 400)
                seq = "".join(rng.choice("ACGTacgt" * 40 + "NR") for _ in range(L))   # unknowns ≈ 0.6%
                cd.append((f"T{sp}{i}.1 cdna ASM:{k}:{i}:{i+L}:-1 gene:G{i} gene_biotype:protein_coding "
                           f"transcript_biotype:protein_coding gene_symbol:S{i} description:\"a b c\"", seq))
            write_fasta(os.path.join(d, "cdna.fa.bgz"), cd)


def check(name, cond):
    print(f"  [{'ok' if cond else 'FAIL'}] {name}")
    return bool(cond)


def main() -> int:
    rng = random.Random(1)
    tmp = tempfile.mkdtemp()
    try:
        root, out = os.path.join(tmp, "src"), os.path.join(tmp, "out")
        make_root(root, rng)
        oks = []
        mod = "cdna"
        meta = B.build(root, out, mod, workers=2)
        idx = pq.read_table(os.path.join(out, mod, "index.parquet")).to_pydict()
        md = pq.read_table(os.path.join(out, mod, "metadata.parquet")).to_pydict()
        oks.append(check(f"{mod}: 2000 sequences indexed", meta["n_sequences"] == 2000 and len(idx["id"]) == 2000))
        oks.append(check(f"{mod}: metadata joined on id", md["id"] == idx["id"] and md["gene_id"][0] == "G0"))
        oks.append(check(f"{mod}: held-out species only in val_species",
                         all((s in B.HELD_OUT) == (sp == "val_species") for s, sp in zip(idx["species"], idx["split"]))))
        res = B.validate(root, out, mod, n_roundtrip=200)
        oks.append(check(f"{mod}: validation PASS on a correct build ({res['roundtrip']['checked']} round trips)", res["status"] == "PASS"))
        oks.append(check(f"{mod}: split rule deterministic", B.id_split("TCat3.1") == B.id_split("TCat3.1")))
        # alphabet mapping
        t = B.translation_table("cdna"); a = B.alphabet("cdna")
        oks.append(check("cdna: IUPAC codes → N, lowercase handled by upper()",
                         b"ACGTRY".translate(t) == bytes([a["token"][c] for c in "ACGTNN"])))
        # header parse
        h = B.parse_header('>ENST1.1 cdna GRCh38:1:100:200:1 gene:ENSG1.2 gene_biotype:protein_coding transcript_biotype:protein_coding gene_symbol:KAZN description:"kazrin, x [Source:HGNC]"')
        oks.append(check("header parse", h["id"] == "ENST1.1" and h["gene_id"] == "ENSG1.2" and h["transcript_biotype"] == "protein_coding" and h["start"] == 100
                         and h["strand"] == "1" and h["description"].startswith("kazrin")))
        # corruption: flip a byte in a shard → the round trip fails
        cidx = pq.read_table(os.path.join(out, "cdna", "index.parquet")).to_pydict()
        p0 = os.path.join(out, "cdna", cidx["shard"][0])
        with open(p0, "r+b") as f:
            f.seek(cidx["offset"][0]); b = f.read(1); f.seek(cidx["offset"][0]); f.write(bytes([(b[0] % 4) + 1]))
        res = B.validate(root, out, "cdna", n_roundtrip=600)
        oks.append(check("cdna: round trip fails on a corrupted shard byte", res["status"] == "FAIL" and not res["roundtrip"]["ok"]))
        n = sum(oks)
        print(f"{n}/{len(oks)} bio_prepare checks passed")
        return 0 if n == len(oks) else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
