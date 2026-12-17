"""CPU validation for the single-long-document stream (`--min-doc-tokens`).

Standalone, CPU-only, no corpus needed: a temporary parquet and a stub byte-level tokenizer
(one token per byte, BOS = 0). Covers:

  1. off by default: `min_doc_tokens = 0` yields every document, whole, in order;
  2. the filter: only documents of ≥ 2 bytes per needed token pass the byte pre-filter, each is
     tokenized from its first 8 characters per needed token, and only those reaching the token
     count are yielded;
  3. batching: survivors from several row-groups arrive together, in stream order;
  4. the loader with a one-document buffer fills each row from one document's start.

Run::

    uv run python tests/test_longdoc_filter.py
"""
from __future__ import annotations

import os
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from acuity.text.data import (LONGDOC_MIN_BYTES_PER_TOKEN, LONGDOC_PREFIX_CHARS, BestFitPackingLoader,
                              ClimbMixDataset)


class ByteTok:
    """One token per UTF-8 byte (ids 1..256), BOS = 0."""

    def get_bos_token_id(self):
        return 0

    def encode(self, texts, prepend=None, num_threads=1):
        out = []
        for t in texts:
            ids = [b + 1 for b in t.encode()]
            out.append(([prepend] if prepend is not None else []) + ids)
        return out


N = 9                                       # min_doc_tokens for the fixtures (T = 8)


def _docs():
    # lengths in bytes; with 1 token/byte the token count is bytes + 1 (BOS)
    return ["a" * 5, "b" * (2 * N - 1), "c" * (2 * N), "d" * (50 * N), "e" * 3, "f" * (3 * N)]


def _write(d: str) -> None:
    docs = _docs()
    # train = every parquet but the last; put the fixtures in shard 0 over three row-groups, a dummy val shard last
    pq.write_table(pa.table({"text": docs}), os.path.join(d, "shard_00000.parquet"), row_group_size=2)
    pq.write_table(pa.table({"text": ["v" * 40]}), os.path.join(d, "shard_00001.parquet"))


def _take(it, n):
    return [next(it) for _ in range(n)]


def main() -> int:
    ok = True
    with tempfile.TemporaryDirectory() as d:
        _write(d)
        tok = ByteTok()
        base = _take(iter(ClimbMixDataset(tok, "train", data_dir=d)), 6)
        good = [len(x) for x in base] == [len(t) + 1 for t in _docs()]
        print(f"  {'ok ' if good else 'FAIL'} off by default: every document, whole, in order")
        ok &= good

        ds = ClimbMixDataset(tok, "train", data_dir=d, min_doc_tokens=N, tokenizer_batch_size=2)
        got = _take(iter(ds), 3)                     # infinite stream: c, d, f, then wraps to c
        lens = [len(x) for x in got]
        want = [2 * N + 1, LONGDOC_PREFIX_CHARS * N + 1, 3 * N + 1]
        good = lens == want and [chr(x[1] - 1) for x in got] == ["c", "d", "f"]
        print(f"  {'ok ' if good else 'FAIL'} filter: ≥ {LONGDOC_MIN_BYTES_PER_TOKEN} bytes/token kept, "
              f"prefix {LONGDOC_PREFIX_CHARS} chars/token, order kept (got {lens}, want {want})")
        ok &= good

        T = N - 1
        it = iter(BestFitPackingLoader(ClimbMixDataset(tok, "train", data_dir=d, min_doc_tokens=N),
                                       batch_size=3, seq_len=T, device="cpu", buffer_size=1))
        x, y, _ = next(it)
        good = bool(torch.all(x[:, 0] == 0)) and all(int((r == 0).sum()) == 1 for r in x) \
            and [chr(int(r[1]) - 1) for r in x] == ["c", "d", "f"]
        print(f"  {'ok ' if good else 'FAIL'} loader: one document per row, from its BOS, in stream order")
        ok &= good
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
