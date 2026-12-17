"""Text (causal-LM) configuration: ``GPTConfig``, the ``GPT_PRESETS`` registry,
``TokenizerConfig``, and the text data / eval / tokenizer paths.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

# Text data locations (env-overridable). Corpus: ClimbMix-400B parquet shards.
DATA_DIR = os.path.expanduser(os.environ.get("ACUITY_TEXT_DATA_DIR", "~/.cache/acuity/climbmix"))
TOKENIZER_DIR = os.path.expanduser(os.environ.get("ACUITY_TEXT_TOKEN_DIR", "~/.cache/acuity/tokenizer"))
# Default location of the CORE eval bundle (core.yaml, eval_meta_data.csv, eval_data/);
# pass it as ``bundle_dir`` to ``acuity.text.eval.load_core_tasks`` / ``load_core_data``.
EVAL_DIR = os.path.expanduser(os.environ.get("ACUITY_TEXT_EVAL_DIR", "~/.cache/acuity/eval_bundle"))


@dataclass
class TokenizerConfig:
    vocab_size: int = 32768
    special_tokens: list[str] = field(default_factory=lambda: ["<|bos|>"])
    bos_token: str = "<|bos|>"
    split_pattern: str = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
    method: str = "bpe"
    tokenizer_dir: str | None = None

    def __post_init__(self):
        self.vocab_size_no_special = self.vocab_size - len(self.special_tokens)
        assert self.vocab_size_no_special >= 256, f"vocab_size_no_special must be ≥ 256, got {self.vocab_size_no_special}"
        assert self.bos_token in self.special_tokens, "bos_token must be a special token"
        assert self.vocab_size % 1024 == 0, "vocab_size must be divisible by 1024"
        self.vocab_size_kb = self.vocab_size // 1024
        out_dir = self.tokenizer_dir if self.tokenizer_dir is not None else TOKENIZER_DIR
        self.file_path = os.path.join(out_dir, f"tok{self.vocab_size_kb}k_{self.method}.pkl")
        self.bytes_path = os.path.join(out_dir, f"tok{self.vocab_size_kb}k_{self.method}_bytes.pt")


@dataclass
class GPTConfig:
    vocab_size: int = 32768
    seq_len: int = 2048
    num_layers: int = 12
    dim_embd: int = 768
    dim_head: int = 128
    num_heads: int = -1                 # derived: dim_embd // dim_head
    mlp_ratio: int = 4
    dim_rope: int = -1                  # -1 = dim_head
    base_rope: float = 100000.0
    pre_norm: str | None = "RMS"
    post_norm: str | None = None
    # Softmax scale (acuity) applied to L2-normed ⟨Q̂, K̂⟩ ∈ [-1, 1]. None →
    # sqrt(dim_head) (the RMS-QK-equivalent baseline). Pass --softmax-scale to
    # set a fixed constant.
    softmax_scale: float | None = None
    # Optional learnable acuity: None (fixed) | "global" (one scalar) |
    # "per_layer" | "per_head". Initialised at softmax_scale.
    learnable_scale: str | None = None
    # The coordinate the learnable scale is optimised in: "softplus"
    # (s = softplus θ) or "log" (s = exp θ). Ignored for fixed s.
    learnable_scale_param: str = "softplus"
    # Learnable per-channel gains on the L2-normed q and k, one [dim_head] vector
    # each per layer, shared across heads, initialised to 1. False = gain-free.
    qk_gain: bool = False
    logit_softcap: float | None = 15.0

    def __post_init__(self):
        assert self.dim_embd % self.dim_head == 0, "dim_embd must be divisible by dim_head"
        self.num_heads = self.dim_embd // self.dim_head
        self.dim_rope = self.dim_head if self.dim_rope < 0 else min(self.dim_rope, self.dim_head)
        assert self.pre_norm in {"RMS", "L2", None}, f"invalid pre_norm: {self.pre_norm}"
        assert self.post_norm in {"RMS", "L2", None}, f"invalid post_norm: {self.post_norm}"
        if self.softmax_scale is None:
            self.softmax_scale = math.sqrt(self.dim_head)
        assert self.learnable_scale_param in {"softplus", "log"}, (
            f"learnable_scale_param must be softplus/log, got {self.learnable_scale_param!r}")
        assert self.learnable_scale in {None, "global", "per_layer", "per_head"}, (
            f"learnable_scale must be None/global/per_layer/per_head, got {self.learnable_scale!r}"
        )

    @classmethod
    def ref_config(cls, aspect_ratio: int = 64) -> "GPTConfig":
        """Depth-12 reference model for the Chinchilla-style budget sizing (``BudgetConfig``).

        The reference's param count is dim_head-independent (no weight shape
        involves it), so for widths where 128 doesn't divide (reachable only via
        ``--dim-embd``) any valid divisor gives the identical
        ``num_scaling_params``, and gcd returns 128 itself whenever 128 divides the width.
        """
        dim_embd = 12 * aspect_ratio
        return cls(vocab_size=32768, seq_len=2048, num_layers=12,
                   dim_embd=dim_embd, dim_head=math.gcd(128, dim_embd))


# Depth-parameterised registry: dim_embd = depth * 64 (aspect ratio 64), dim_head 128.
_ASPECT = 64
GPT_PRESETS: dict[str, dict] = {
    f"d{n}": dict(num_layers=n, dim_embd=n * _ASPECT, dim_head=128)
    for n in (8, 12, 16, 20, 26, 30)
}


def gpt_config_preset(name: str, **overrides) -> GPTConfig:
    if name not in GPT_PRESETS:
        raise ValueError(f"unknown text preset {name!r}; choices: {sorted(GPT_PRESETS)}")
    return GPTConfig(**{**GPT_PRESETS[name], **overrides})
