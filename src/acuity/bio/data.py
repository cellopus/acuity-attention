"""Biosequence data: the **alphabet contract** shared with `scripts/bio_prepare.py`,
an index-driven reader over the prepared dataset, a contiguous-window packing
loader, and a synthetic generator for corpus-free smoke tests.

Dataset layout (index + metadata tables beside flat token shards)::

    $ACUITY_BIO_DATA_DIR/<kind>/index.parquet      id, species, kingdom, split,
                                                   length, n_unknown, shard, offset
    $ACUITY_BIO_DATA_DIR/<kind>/metadata.parquet   header-derived fields (unused here)
    $ACUITY_BIO_DATA_DIR/<kind>/shards/<split>/<species>.bin   uint8, EOS-terminated

The reader filters rows by ``length`` and ``n_unknown`` **from the index** and
addresses each sequence by ``shard`` / ``offset`` / ``length`` (in symbols; with
``kmer`` > 1 they are tokenised at load time, see ``KmerLayout``) — no shard is
scanned to decide what to train on.

**Row discipline = the text side's.** Token 0 is the single delimiter (stored
as a terminator in the shards, written by the builder as ``<eos>``); the
loader uses it the way text uses ``<|bos|>``: every sequence is yielded as
``[0] + symbols`` and rows are packed BOS-aligned by best fit, so **position 0
of every row is the delimiter**, a content-free token exactly as in the text
rows. Sequences longer than the row are pre-chunked into
delimiter-prefixed pieces of at most ``seq_len + 1`` tokens (so transcript
tails are kept, not systematically cropped); a chunk start is therefore also
marked by the delimiter.
"""

from __future__ import annotations

import os
from typing import Iterator

import numpy as np
import torch

EOS = 0

# The single definition of the alphabet. `scripts/bio_prepare.py` imports
# it, so the shards and the model always agree.
ALPHABETS = {
    "cdna": dict(symbols="ACGTN", unknown="N"),
}


def alphabet(kind: str) -> dict:
    a = ALPHABETS[kind]
    tok = {"<eos>": EOS}
    for i, ch in enumerate(a["symbols"], start=1):
        tok[ch] = i
    return dict(symbols=a["symbols"], unknown=a["unknown"], token=tok,
                unknown_id=tok[a["unknown"]], vocab_size=len(tok))


def translation_table(kind: str) -> bytes:
    """``bytes.translate`` table: every byte → token id (unknown for anything else)."""
    a = alphabet(kind)
    table = bytearray([a["unknown_id"]] * 256)
    for ch, i in a["token"].items():
        if len(ch) == 1:
            table[ord(ch)] = i
    return bytes(table)


MASK = 1        # reserved, never used: keeps every k ≥ 2 layout's token ids and vocabulary size fixed


class KmerLayout:
    """The token layout of a fixed-frame k-mer vocabulary.

    ``k = 1`` is the per-symbol contract above, byte for byte. For ``k ≥ 2``:

        0            <eos>   the delimiter / terminator (position 0 of every row)
        1            <mask>  reserved, never used
        then, for ℓ = k, k−1, …, 1 (full frames first, then the tail residuals):
        off[ℓ]       <unk_ℓ> any ℓ-mer containing the unknown symbol
        off[ℓ]+1+v   the ℓ-mer with base-``radix`` value v over the core alphabet

    The core alphabet is the modality's symbols minus its unknown (cDNA: A C G T,
    radix 4). A document of n symbols is
    n // k full frames followed by one residual of n mod k symbols (if any), so
    every token has a definite length in symbols (``token_bases``) and the loss
    can be reported per symbol at any k.
    """

    def __init__(self, kind: str, k: int):
        assert k >= 1, f"kmer must be ≥ 1, got {k}"
        a = alphabet(kind)
        self.kind, self.k = kind, int(k)
        core = [ch for ch in a["symbols"] if ch != a["unknown"]]
        self.radix = len(core)
        self.eos_id = EOS
        # symbol id → core digit (−1 = unknown)
        self.digit = np.full(256, -1, dtype=np.int64)
        for d, ch in enumerate(core):
            self.digit[a["token"][ch]] = d
        if self.k == 1:                                   # per-symbol contract, unchanged
            self.mask_id = None
            self.vocab_size = a["vocab_size"]
            self.offsets = {}
            self.token_bases = np.ones(self.vocab_size, dtype=np.int64)
            return
        self.mask_id = MASK
        self.offsets = {}
        nxt = 2
        bases = [1, 1]                                    # <eos> and <mask> count as one position
        for ell in range(self.k, 0, -1):
            self.offsets[ell] = nxt
            span = 1 + self.radix ** ell                  # <unk_ℓ> + all ℓ-mers
            nxt += span
            bases.extend([ell] * span)
        self.vocab_size = nxt
        self.token_bases = np.asarray(bases, dtype=np.int64)

    def describe(self) -> str:
        if self.k == 1:
            return f"k=1 per-symbol vocab {self.vocab_size}"
        parts = " + ".join(f"{self.radix}^{ell}+1" for ell in range(self.k, 0, -1))
        return f"k={self.k} radix {self.radix}: 2 + {parts} = {self.vocab_size} tokens"

    def _encode_frames(self, sym: np.ndarray, ell: int) -> np.ndarray:
        """``sym``: ``[m, ell]`` symbol ids → ``[m]`` token ids (unknown-containing → <unk_ℓ>)."""
        dig = self.digit[sym]
        unk = (dig < 0).any(axis=1)
        pw = self.radix ** np.arange(ell - 1, -1, -1, dtype=np.int64)
        val = (np.where(dig < 0, 0, dig) * pw).sum(axis=1)
        return np.where(unk, self.offsets[ell], self.offsets[ell] + 1 + val)

    def tokenize(self, symbols) -> np.ndarray:
        """Symbol ids of one document (no delimiter) → token ids (int64)."""
        sym = np.asarray(symbols, dtype=np.int64)
        if self.k == 1:
            return sym
        n = len(sym)
        m, r = divmod(n, self.k)
        out = [self._encode_frames(sym[: m * self.k].reshape(m, self.k), self.k)] if m else []
        if r:
            out.append(self._encode_frames(sym[m * self.k:].reshape(1, r), r))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)

    def detokenize(self, tokens) -> list[int]:
        """Token ids → symbol ids (an <unk_ℓ> becomes ℓ unknown symbols; <eos>/<mask> pass through)."""
        a = alphabet(self.kind)
        core = [a["token"][ch] for ch in a["symbols"] if ch != a["unknown"]]
        out: list[int] = []
        for t in np.asarray(tokens, dtype=np.int64).tolist():
            if self.k == 1 or t in (EOS, MASK):
                out.append(t)
                continue
            ell = next(l for l in range(1, self.k + 1) if t >= self.offsets[l])   # offsets grow as ℓ shrinks
            v = t - self.offsets[ell]
            if v == 0:
                out.extend([a["unknown_id"]] * ell)
                continue
            v -= 1
            digits = []
            for _ in range(ell):
                digits.append(core[v % self.radix]); v //= self.radix
            out.extend(reversed(digits))
        return out


def kmer_layout(kind: str, k: int = 1) -> KmerLayout:
    return KmerLayout(kind, k)


def describe_corpus(data_dir: str, kind: str) -> str:
    return (
        f"Prepared {kind} dataset not found under {data_dir!r}. Build it with\n"
        f"  uv run python scripts/bio_prepare.py --root <ensembl-fasta-dir> --modality {kind} --workers 16\n"
        "and check it with --validate. Override the root with\n"
        "$ACUITY_BIO_DATA_DIR. For a corpus-free smoke test, train with --synthetic."
    )


class BioIndexDataset:
    """Index-driven sequence stream over one split of the prepared dataset.

    Filters ``length ≥ min_length`` and ``n_unknown/length ≤ max_unknown_frac``
    from ``index.parquet``; rank-shards the surviving rows (``rows[rank::world]``);
    iterates them in a deterministic per-epoch permutation (``shuffle=True``) or
    in index order (validation, so every model sees the same tokens).
    Yields ``list[int]`` documents ``[0] + symbols`` (chunked to ``max_doc_len``
    when set), looping forever.
    """

    def __init__(self, kind: str, split: str, *, data_dir: str, min_length: int = 32,
                 max_unknown_frac: float = 0.10, rank: int = 0, world_size: int = 1,
                 shuffle: bool = True, seed: int = 0, max_doc_len: int | None = None, kmer: int = 1):
        self.max_doc_len = max_doc_len          # chunk cap in tokens incl. the leading delimiter
        self.layout = kmer_layout(kind, kmer)   # k = 1 → symbols are the tokens
        import pyarrow.parquet as pq
        self.kind, self.split = kind, split
        self.root = os.path.join(data_dir, kind)
        path = os.path.join(self.root, "index.parquet")
        if not os.path.exists(path):
            raise FileNotFoundError(describe_corpus(data_dir, kind))
        t = pq.read_table(path, columns=["split", "length", "n_unknown", "shard", "offset"],
                          filters=[("split", "=", split)])
        length = np.asarray(t.column("length").to_numpy(), dtype=np.int64)
        n_unk = np.asarray(t.column("n_unknown").to_numpy(), dtype=np.int64)
        keep = (length >= min_length) & (n_unk <= max_unknown_frac * length)
        shards = np.asarray(t.column("shard").to_pylist(), dtype=object)[keep]
        self.shard_names, shard_id = np.unique(shards, return_inverse=True)
        self.shard_id = shard_id.astype(np.int32)
        self.offset = np.asarray(t.column("offset").to_numpy(), dtype=np.int64)[keep]
        self.length = length[keep]
        self.n_total, self.n_kept = len(length), int(keep.sum())
        if self.n_kept == 0:
            raise ValueError(f"no {kind}/{split} sequences survive the filters")
        self.rows = np.arange(self.n_kept)[rank::world_size]
        if len(self.rows) == 0:
            self.rows = np.arange(self.n_kept)
        self.shuffle, self.seed = shuffle, seed
        self._mm: dict[int, np.ndarray] = {}

    def num_symbols(self) -> int:
        return int(self.length[self.rows].sum())

    def _shard(self, sid: int) -> np.ndarray:
        """Whole shard in memory on first use (`np.fromfile`, one sequential read):
        documents are visited in random order, and on a network filesystem a memmap
        pays one I/O round trip per document, which can dominate the step time at
        large k. ``ACUITY_BIO_MEMMAP=1`` restores the memmap for memory-constrained
        hosts."""
        mm = self._mm.get(sid)
        if mm is None:
            path = os.path.join(self.root, str(self.shard_names[sid]))
            if os.environ.get("ACUITY_BIO_MEMMAP") == "1":
                mm = np.memmap(path, dtype=np.uint8, mode="r")
            else:
                mm = np.fromfile(path, dtype=np.uint8)
            self._mm[sid] = mm
        return mm

    def __iter__(self) -> Iterator[np.ndarray]:
        epoch = 0
        while True:
            order = self.rows
            if self.shuffle:
                rng = np.random.default_rng(self.seed * 1_000_003 + epoch)
                order = order[rng.permutation(len(order))]
            for i in order:
                off, n = int(self.offset[i]), int(self.length[i])
                sym = self._shard(int(self.shard_id[i]))[off: off + n]          # symbols only
                toks = self.layout.tokenize(sym)                                # k-mer frames, residual tail
                yield from chunk_doc(toks, self.max_doc_len)                    # chunks fall on frame boundaries
            epoch += 1


def chunk_doc(tokens, max_doc_len: int | None) -> Iterator[np.ndarray]:
    """``tokens`` (symbols at k = 1, k-mer ids otherwise) → one or more documents
    ``[EOS] + piece`` as int64 arrays, each at most ``max_doc_len`` tokens including
    the leading delimiter (None = no cap). Chunks are cut in tokens, so at k > 1 a
    frame never straddles a chunk boundary."""
    toks = np.asarray(tokens, dtype=np.int64)
    if not max_doc_len or len(toks) + 1 <= max_doc_len:
        yield np.concatenate(([EOS], toks))
        return
    step = max_doc_len - 1
    for k in range(0, len(toks), step):
        yield np.concatenate(([EOS], toks[k: k + step]))


class SyntheticBioDataset:
    """Random delimiter-prefixed symbol documents for corpus-free smoke tests (NOT a corpus)."""

    def __init__(self, vocab_size: int, seed: int = 0, mean_length: int = 300, max_doc_len: int | None = None):
        self.vocab_size, self.seed, self.mean_length, self.max_doc_len = vocab_size, seed, mean_length, max_doc_len

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed)
        while True:
            n = int(rng.integers(self.mean_length // 2, self.mean_length * 2))
            yield from chunk_doc(rng.integers(1, self.vocab_size, size=n), self.max_doc_len)


class BioPackingLoader:
    """BOS-aligned best-fit packing — a port of the text side's
    ``BestFitPackingLoader`` row discipline. Rows have capacity ``seq_len + 1``;
    from a length-sorted buffer of documents, the largest that fits is placed,
    repeated until none fits, then the shortest is cropped to fill the row exactly.
    Every document starts with the delimiter, so **position 0 of every row is the
    delimiter** and rows carry no padding. Yields ``(x, y, {})`` as int64 on
    ``device`` with targets shifted by one.

    Rows are filled in numpy and the buffer is keyed on length alone (ties break
    by arrival order), so the per-document cost stays flat as k-mer tokens make
    documents shorter (five times more documents per row at k = 5)."""

    def __init__(self, dataset, batch_size: int, seq_len: int, device: str = "cpu", buffer_size: int = 1000):
        self.dataset, self.batch_size, self.seq_len = dataset, batch_size, seq_len
        self.device, self.buffer_size = device, buffer_size

    def __iter__(self):
        import bisect
        B, T = self.batch_size, self.seq_len
        cap = T + 1
        it = iter(self.dataset)
        buf: list[np.ndarray] = []                    # sorted by len (bisect with key)
        key = len
        rows = np.empty((B, cap), dtype=np.int64)
        while True:
            for r in range(B):
                pos = 0
                while pos < cap:
                    while len(buf) < self.buffer_size:
                        bisect.insort(buf, np.asarray(next(it), dtype=np.int64), key=key)
                    remaining = cap - pos
                    idx = bisect.bisect_right(buf, remaining, key=key) - 1
                    if idx >= 0:
                        d = buf.pop(idx)
                        rows[r, pos: pos + len(d)] = d
                        pos += len(d)
                    else:
                        d = buf.pop(0)
                        rows[r, pos: pos + remaining] = d[:remaining]
                        pos += remaining
            t = torch.from_numpy(rows.copy())
            x, y = t[:, :-1].contiguous(), t[:, 1:].contiguous()
            yield (x.to(self.device), y.to(self.device), {})
