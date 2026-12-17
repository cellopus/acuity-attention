#!/usr/bin/env python
"""Build the RNA (cDNA) dataset from Ensembl reference FASTA.

Turns the Ensembl reference FASTA files at
`<root>/{Animal16,Plant16}/<species>/cdna.fa.bgz` (bgzipped, with their
`.fai` indexes; one directory per species, grouped by kingdom) into an
index-addressed layout:

    <out>/<modality>/meta.json
    <out>/<modality>/index.parquet        id, species, kingdom, split, length,
                                          n_unknown, shard, offset
    <out>/<modality>/metadata.parquet     id, gene_id, transcript_id, gene_biotype,
                                          transcript_biotype, gene_symbol, assembly,
                                          region, start, end, strand, description
    <out>/<modality>/shards/<split>/<species>.bin   uint8 tokens, EOS-terminated

    uv run python scripts/bio_prepare.py --root <ensembl-fasta-dir> --modality cdna --workers 16
    uv run python scripts/bio_prepare.py --root <ensembl-fasta-dir> --modality cdna --validate

`--out` defaults to `$ACUITY_BIO_DATA_DIR`. Alphabets, splits and filters are
constants here; the loader applies the filters, the builder only records
`length`/`n_unknown`. `--validate` checks a finished build: coverage against
the `.fai` indexes, the alphabet, the splits, and a byte-exact round trip of
sampled records.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import os
import random
import re
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

BUILDER_VERSION = "1.0"
DEFAULT_OUT = os.path.expanduser(os.environ.get("ACUITY_BIO_DATA_DIR", "~/.cache/acuity/bio"))
KINGDOMS = {"Animal16": "animal", "Plant16": "plant"}
HELD_OUT = {"Goat", "Medaka", "Mustard", "Potato"}        # held-out species → split val_species
VAL_FRAC = 0.02                                           # val = lowest 2% of sha1(id)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# The alphabet contract lives in the package (single definition shared with the
# model); this script only needs the package importable (`uv run`).
sys.path.insert(0, os.path.join(REPO, "src"))
from acuity.bio.data import EOS, ALPHABETS, alphabet, translation_table  # noqa: E402

MODALITY_FILE = {"cdna": "cdna.fa.bgz"}


def id_split(seq_id: str) -> str:
    h = int(hashlib.sha1(seq_id.encode()).hexdigest()[:8], 16) / 2 ** 32
    return "val" if h < VAL_FRAC else "train"


_KV = re.compile(r'(\w+):("(?:[^"\\]|\\.)*"|\S+)')


def parse_header(line: str) -> dict:
    """`>ID type assembly:region:start:end:strand key:value ... description:"..."`."""
    body = line[1:].rstrip("\n")
    parts = body.split(" ", 3)
    rec = dict(id=parts[0], seqtype=parts[1] if len(parts) > 1 else "",
               assembly="", region="", start=None, end=None, strand="",
               gene_id="", transcript_id="", gene_biotype="", transcript_biotype="",
               gene_symbol="", description="")
    if len(parts) > 2:
        loc = parts[2].split(":")
        if len(loc) >= 5:
            rec.update(assembly=loc[0], region=":".join(loc[1:-3]),
                       strand=loc[-1])
            try:
                rec["start"], rec["end"] = int(loc[-3]), int(loc[-2])
            except ValueError:
                pass
    rest = parts[3] if len(parts) > 3 else ""
    for k, v in _KV.findall(rest):
        v = v[1:-1] if v.startswith('"') else v
        if k == "gene":
            rec["gene_id"] = v
        elif k == "transcript":
            rec["transcript_id"] = v
        elif k in rec:
            rec[k] = v
    return rec


# ------------------------------ BGZF random access (validation round trip) ------------------------------

def _load_gzi(path: str) -> list[tuple[int, int]] | None:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        pairs = [(0, 0)]
        for _ in range(n):
            c, u = struct.unpack("<QQ", f.read(16))
            pairs.append((c, u))
    return pairs


def bgzf_read(path: str, uoff: int, n: int) -> bytes:
    """Read `n` uncompressed bytes at uncompressed offset `uoff` (uses .gzi if present)."""
    gzi = _load_gzi(path + ".gzi")
    if gzi is None:                       # plain gzip fallback (tests)
        with gzip.open(path, "rb") as f:
            f.seek(uoff)
            return f.read(n)
    # find last block with u <= uoff
    lo, hi = 0, len(gzi) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if gzi[mid][1] <= uoff:
            lo = mid
        else:
            hi = mid - 1
    out = bytearray()
    with open(path, "rb") as f:
        f.seek(gzi[lo][0])
        skip = uoff - gzi[lo][1]
        while len(out) < skip + n:
            d = zlib.decompressobj(31)
            chunk = bytearray()
            while not d.eof:
                buf = f.read(65536)
                if not buf:
                    break
                chunk += d.decompress(buf)
                if d.eof:
                    f.seek(-len(d.unused_data), 1)
            if not chunk:
                break
            out += chunk
    return bytes(out[skip:skip + n])


def fasta_fetch(path: str, fai_row: tuple) -> bytes:
    """Fetch one record's sequence bytes (line breaks removed) via its .fai row."""
    name, length, offset, linebases, linewidth = fai_row
    nlines = (length + linebases - 1) // linebases if linebases else 1
    raw = bgzf_read(path, offset, length + nlines * (linewidth - linebases))
    return raw.replace(b"\n", b"").replace(b"\r", b"")[:length]


def read_fai(path: str) -> list[tuple]:
    rows = []
    for line in open(path):
        p = line.rstrip("\n").split("\t")
        rows.append((p[0], int(p[1]), int(p[2]), int(p[3]), int(p[4])))
    return rows


# ------------------------------ per-species build ------------------------------

def build_species(job: dict) -> dict:
    modality, kingdom, species, src, out = (job[k] for k in ("modality", "kingdom", "species", "src", "out"))
    table = translation_table(modality)
    unk = alphabet(modality)["unknown_id"]
    held = species in HELD_OUT
    handles, offsets = {}, {}

    def shard_for(split):
        if split not in handles:
            rel = os.path.join("shards", split, f"{species}.bin")
            os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
            handles[split] = (rel, open(os.path.join(out, rel), "wb"))
            offsets[split] = 0
        return handles[split]

    index, meta = [], []
    cur_hdr, cur_seq = None, []

    def flush():
        if cur_hdr is None:
            return
        seq = b"".join(cur_seq).upper()
        toks = seq.translate(table)
        split = "val_species" if held else id_split(cur_hdr["id"])
        rel, fh = shard_for(split)
        off = offsets[split]
        fh.write(toks + bytes([EOS]))
        offsets[split] = off + len(toks) + 1
        index.append((cur_hdr["id"], species, kingdom, split, len(toks),
                      toks.count(unk), rel, off))
        meta.append(tuple(cur_hdr[k] for k in META_COLS))

    with gzip.open(src, "rb") as f:
        for line in f:
            if line.startswith(b">"):
                flush()
                cur_hdr, cur_seq = parse_header(line.decode("utf-8", "replace")), []
            else:
                cur_seq.append(line.rstrip(b"\r\n"))
        flush()
    for _, fh in handles.values():
        fh.close()
    return dict(species=species, kingdom=kingdom, index=index, meta=meta,
                n_sequences=len(index), n_symbols=sum(r[4] for r in index),
                n_unknown=sum(r[5] for r in index),
                fai_sha256=_sha256(src + ".fai") if os.path.exists(src + ".fai") else None)


META_COLS = ("id", "gene_id", "transcript_id", "gene_biotype", "transcript_biotype",
             "gene_symbol", "assembly", "region", "start", "end", "strand", "description")
INDEX_COLS = ("id", "species", "kingdom", "split", "length", "n_unknown", "shard", "offset")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def discover(root: str, modality: str, only: set[str] | None = None) -> list[dict]:
    jobs = []
    for kdir, kingdom in KINGDOMS.items():
        base = os.path.join(root, kdir)
        if not os.path.isdir(base):
            continue
        for species in sorted(os.listdir(base)):
            if only and species not in only:
                continue
            src = os.path.join(base, species, MODALITY_FILE[modality])
            if os.path.exists(src):
                jobs.append(dict(kingdom=kingdom, species=species, src=src))
    return jobs


def build(root: str, out: str, modality: str, workers: int, only=None) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    mdir = os.path.join(out, modality)
    os.makedirs(mdir, exist_ok=True)
    jobs = [dict(j, modality=modality, out=mdir) for j in discover(root, modality, only)]
    if not jobs:
        raise SystemExit(f"no {modality} sources under {root}")
    t0 = time.time()
    results = []
    # fork: the worker inherits this module whether it was run as a script or
    # loaded from a path (the test), so nothing has to be importable by name
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork")) as ex:
        for r in ex.map(build_species, jobs):
            results.append(r)
            sys.stderr.write(f"[{len(results)}/{len(jobs)}] {r['species']:12s} "
                             f"n={r['n_sequences']:8d} symbols={r['n_symbols']/1e6:8.1f}M\n")
    index_rows = [row for r in results for row in r["index"]]
    meta_rows = [row for r in results for row in r["meta"]]
    idx = pa.table({c: [row[i] for row in index_rows] for i, c in enumerate(INDEX_COLS)})
    pq.write_table(idx, os.path.join(mdir, "index.parquet"), compression="zstd")
    md = pa.table({c: [row[i] for row in meta_rows] for i, c in enumerate(META_COLS)})
    pq.write_table(md, os.path.join(mdir, "metadata.parquet"), compression="zstd")
    a = alphabet(modality)
    meta = dict(
        builder_version=BUILDER_VERSION, modality=modality, built_utc=datetime.now(timezone.utc).isoformat(),
        source_root=root, alphabet=a["symbols"], unknown=a["unknown"], token=a["token"],
        vocab_size=a["vocab_size"], eos_id=EOS, dtype="uint8",
        split_policy=dict(val_species=sorted(HELD_OUT), val_frac=VAL_FRAC, val_rule="sha1(id)[:8]/2^32 < val_frac"),
        loader_filters=dict(min_length=32, max_unknown_frac=0.10),
        n_sequences=len(index_rows), n_symbols=sum(r[4] for r in index_rows),
        species={r["species"]: dict(kingdom=r["kingdom"], n_sequences=r["n_sequences"], n_symbols=r["n_symbols"],
                                    n_unknown=r["n_unknown"], fai_sha256=r["fai_sha256"])
                 for r in results},
        build_seconds=round(time.time() - t0, 1),
    )
    json.dump(meta, open(os.path.join(mdir, "meta.json"), "w"), indent=2, sort_keys=True)
    return meta


# ------------------------------ validation ------------------------------

CHECKS = ("coverage", "alphabet", "splits", "roundtrip")


def validate(root: str, out: str, modality: str, n_roundtrip: int = 1000, seed: int = 0) -> dict:
    import numpy as np
    import pyarrow.parquet as pq
    mdir = os.path.join(out, modality)
    meta = json.load(open(os.path.join(mdir, "meta.json")))
    idx = pq.read_table(os.path.join(mdir, "index.parquet")).to_pydict()
    n = len(idx["id"])
    res = {}
    # coverage vs .fai
    cov = {}
    for sp, info in meta["species"].items():
        kdir = "Animal16" if info["kingdom"] == "animal" else "Plant16"
        fai = os.path.join(root, kdir, sp, MODALITY_FILE[modality] + ".fai")
        rows = read_fai(fai)
        fai_n, fai_len = len(rows), sum(r[1] for r in rows)
        ok = fai_n == info["n_sequences"] and fai_len == info["n_symbols"]
        cov[sp] = dict(ok=ok, fai_n=fai_n, fai_len=fai_len, n=info["n_sequences"], symbols=info["n_symbols"])
    res["coverage"] = dict(ok=all(v["ok"] for v in cov.values()), per_species=cov)
    # alphabet
    vocab = set(meta["token"].values())
    present, unk_by_sp = set(), {}
    unk_id = meta["token"][meta["unknown"]]
    for split in sorted(os.listdir(os.path.join(mdir, "shards"))):
        for fn in sorted(os.listdir(os.path.join(mdir, "shards", split))):
            arr = np.memmap(os.path.join(mdir, "shards", split, fn), dtype=np.uint8, mode="r")
            present |= set(np.unique(arr).tolist())
    for sp, info in meta["species"].items():
        unk_by_sp[sp] = info["n_unknown"] / max(info["n_symbols"], 1)
    unk_frac = sum(i["n_unknown"] for i in meta["species"].values()) / max(meta["n_symbols"], 1)
    bar = 0.01                           # at most 1 % unknown symbols
    res["alphabet"] = dict(ok=present <= vocab and unk_frac < bar, present=sorted(present),
                      unknown_frac=unk_frac, bar=bar, unknown_frac_by_species=unk_by_sp)
    # splits
    ids_by_split = {}
    for i in range(n):
        ids_by_split.setdefault(idx["split"][i], set()).add(idx["id"][i])
    splits = list(ids_by_split)
    disjoint = all(not (ids_by_split[a] & ids_by_split[b]) for a in splits for b in splits if a < b)
    held_ok = all((idx["species"][i] in HELD_OUT) == (idx["split"][i] == "val_species") for i in range(n))
    n_non_held = sum(1 for i in range(n) if idx["species"][i] not in HELD_OUT)
    val_frac = len(ids_by_split.get("val", ())) / max(n_non_held, 1)
    tol = max(0.002, 3 * (VAL_FRAC * (1 - VAL_FRAC) / max(n_non_held, 1)) ** 0.5)   # ±0.2% or 3σ binomial
    res["splits"] = dict(ok=disjoint and held_ok and abs(val_frac - VAL_FRAC) <= tol,
                      disjoint=disjoint, held_out_only_in_val_species=held_ok, val_frac=val_frac, tol=tol)
    # round trip
    rng = random.Random(seed)
    table = translation_table(modality)
    inv = {v: k for k, v in meta["token"].items()}
    fai_cache, bad, checked = {}, [], 0
    for i in rng.sample(range(n), min(n_roundtrip, n)):
        sp = idx["species"][i]
        kdir = "Animal16" if meta["species"][sp]["kingdom"] == "animal" else "Plant16"
        src = os.path.join(root, kdir, sp, MODALITY_FILE[modality])
        if src not in fai_cache:
            fai_cache[src] = {r[0]: r for r in read_fai(src + ".fai")}
        row = fai_cache[src].get(idx["id"][i])
        if row is None:
            bad.append(dict(id=idx["id"][i], reason="not in fai")); continue
        seq = fasta_fetch(src, row).upper()
        expect = seq.translate(table)
        arr = np.memmap(os.path.join(mdir, idx["shard"][i]), dtype=np.uint8, mode="r")
        got = bytes(arr[idx["offset"][i]: idx["offset"][i] + idx["length"][i]])
        eos = int(arr[idx["offset"][i] + idx["length"][i]])
        checked += 1
        if got != expect or eos != EOS:
            bad.append(dict(id=idx["id"][i], reason="mismatch", n_expect=len(expect), n_got=len(got), eos=eos))
    res["roundtrip"] = dict(ok=not bad and checked > 0, checked=checked, bad=bad[:20])
    res["status"] = "PASS" if all(res[k]["ok"] for k in CHECKS) else "FAIL"
    res["inputs"] = dict(meta_sha256=_sha256(os.path.join(mdir, "meta.json")),
                         index_sha256=_sha256(os.path.join(mdir, "index.parquet")))
    json.dump(res, open(os.path.join(mdir, "validate.json"), "w"), indent=2, sort_keys=True)
    return res


def main() -> int:
    p = argparse.ArgumentParser(description="Biosequence dataset builder / validator")
    p.add_argument("--root", required=True, help="Ensembl FASTA root: <root>/{Animal16,Plant16}/<species>/")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--modality", choices=("cdna",), default="cdna", help="dataset kind (cDNA)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--species", nargs="*", help="restrict to these species (smoke builds)")
    p.add_argument("--validate", action="store_true", help="validate an existing build")
    p.add_argument("--roundtrip", type=int, default=1000,
                   help="--validate: records checked byte for byte against the FASTA")
    args = p.parse_args()
    if args.validate:
        res = validate(args.root, args.out, args.modality, args.roundtrip)
        for k in CHECKS:
            print(f"{k}: {'PASS' if res[k]['ok'] else 'FAIL'}")
        print(f"validation ({args.modality}): {res['status']}")
        return 0 if res["status"] == "PASS" else 1
    meta = build(args.root, args.out, args.modality, args.workers,
                 set(args.species) if args.species else None)
    print(f"built {args.modality}: {meta['n_sequences']} sequences, {meta['n_symbols']/1e9:.3f} G symbols, "
          f"{meta['build_seconds']} s → {os.path.join(args.out, args.modality)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
