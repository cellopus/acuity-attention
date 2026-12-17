"""Biosequence causal-LM configuration: ``BioConfig``, the ``BIO_PRESETS``
registry and ``bio_config_preset``.

The RNA test vehicle is the text GPT over a **natural per-symbol alphabet**:
``cdna`` (EOS A C G T N, 6 tokens). Trunk, attention and ``softmax_scale`` are identical to the text
side; the only thing that moves is the alphabet. ``kmer`` widens the vocabulary to
fixed-frame k-mers without changing the sequence.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from .data import kmer_layout

# Prepared dataset root (`scripts/bio_prepare.py`), env-overridable.
DATA_DIR = os.path.expanduser(os.environ.get("ACUITY_BIO_DATA_DIR", "~/.cache/acuity/bio"))

KINDS = ("cdna",)


@dataclass
class BioConfig:
    kind: str = "cdna"                # selects the alphabet and the dataset subdir
    # --- sequence / architecture (mirrors GPTConfig) ---
    seq_len: int = 2048
    num_layers: int = 12
    dim_embd: int = 768
    dim_head: int = 128
    num_heads: int = -1               # derived: dim_embd // dim_head
    mlp_ratio: int = 4
    dim_rope: int = -1                # -1 = dim_head
    base_rope: float = 100000.0
    pre_norm: str | None = "RMS"
    post_norm: str | None = None
    # Softmax scale on L2-normed ⟨Q̂, K̂⟩. None → sqrt(dim_head) (RMS-QK baseline).
    softmax_scale: float | None = None
    learnable_scale: str | None = None    # None | "global" | "per_layer" | "per_head"
    logit_softcap: float | None = 15.0
    # Fixed-frame k-mer tokenisation: 1 = the per-symbol contract; k ≥ 2 packs
    # k symbols per token at load time (`data.KmerLayout`).
    kmer: int = 1
    # --- loader filters (recorded here so a checkpoint carries them) ---
    min_length: int = 32
    max_unknown_frac: float = 0.10

    def __post_init__(self):
        assert self.kind in KINDS, f"kind must be one of {KINDS}, got {self.kind!r}"
        assert int(self.kmer) >= 1, f"kmer must be ≥ 1, got {self.kmer}"
        self.kmer = int(self.kmer)
        layout = kmer_layout(self.kind, self.kmer)
        self.vocab_size = layout.vocab_size
        self.eos_id = layout.eos_id
        self.bos_id = self.eos_id          # one delimiter: terminator in shards, row/sequence prefix in rows
        self.mask_id = layout.mask_id      # None at k = 1; reserved (unused) at k ≥ 2
        # Pad the embedding / head rows to a multiple of 8 (DDP-shardable, aligned);
        # the head's logits are sliced back to `vocab_size` in the forward.
        self.embed_vocab_size = ((self.vocab_size + 7) // 8) * 8
        assert self.dim_embd % self.dim_head == 0, "dim_embd must be divisible by dim_head"
        self.num_heads = self.dim_embd // self.dim_head
        self.dim_rope = self.dim_head if self.dim_rope < 0 else min(self.dim_rope, self.dim_head)
        assert self.pre_norm in {"RMS", "L2", None}, f"invalid pre_norm: {self.pre_norm}"
        assert self.post_norm in {"RMS", "L2", None}, f"invalid post_norm: {self.post_norm}"
        if self.softmax_scale is None:
            self.softmax_scale = math.sqrt(self.dim_head)
        assert self.learnable_scale in {None, "global", "per_layer", "per_head"}, (
            f"learnable_scale must be None/global/per_layer/per_head, got {self.learnable_scale!r}"
        )
        assert self.min_length >= 1 and 0.0 <= self.max_unknown_frac <= 1.0

    @classmethod
    def ref_config(cls, aspect_ratio: int = 64, kind: str = "cdna", kmer: int = 1) -> "BioConfig":
        """Depth-12 reference model for the scaling-law math (mirrors ``GPTConfig.ref_config``)."""
        return cls(kind=kind, kmer=kmer, num_layers=12, dim_embd=12 * aspect_ratio, dim_head=128, seq_len=2048)

    def layout(self):
        return kmer_layout(self.kind, self.kmer)


# Depth-parameterised registry, mirroring GPT_PRESETS.
_ASPECT = 64
BIO_PRESETS: dict[str, dict] = {
    f"d{n}": dict(num_layers=n, dim_embd=n * _ASPECT, dim_head=128)
    for n in (8, 12, 20, 26, 30)
}


def bio_config_preset(name: str, **overrides) -> BioConfig:
    if name not in BIO_PRESETS:
        raise ValueError(f"unknown bio preset {name!r}; choices: {sorted(BIO_PRESETS)}")
    return BioConfig(**{**BIO_PRESETS[name], **overrides})
