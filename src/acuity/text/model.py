"""GPT, the causal-LM test vehicle for Acuity Attention.

Token embedding → N pre-norm transformer blocks (causal, 1D RoPE) → RMSNorm →
linear head with logit softcapping. Compute in bf16; logits cast to fp32 for the
loss. The attention layer is the only variable across runs; everything else is
held constant.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from ..attention import NormFactory, rmsnorm
from ..blocks import ScaleParam, TransformerBlocks
from ..modality import AcuityModel
from ..rope import RoPECache
from .config import GPTConfig


class GPT(AcuityModel):
    config_cls = GPTConfig

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.dim_embd)
        self.blocks = TransformerBlocks(
            config.num_layers, config.dim_embd, config.dim_head,
            mlp_ratio=config.mlp_ratio, qk_gain=config.qk_gain,
        )
        self.lm_head = nn.Linear(config.dim_embd, config.vocab_size, bias=False)
        self.pe_cache = RoPECache(config.dim_rope, config.seq_len * 2, config.base_rope)
        self.norm_factory = NormFactory(pre_norm=config.pre_norm, post_norm=config.post_norm)
        # Optional learnable acuity (a fixed s needs no parameter).
        if config.learnable_scale is not None:
            self.scale_param: ScaleParam | None = ScaleParam(
                config.learnable_scale, config.num_layers, config.num_heads,
                init_value=float(config.softmax_scale), param=config.learnable_scale_param,
            )
        else:
            self.scale_param = None

    @torch.no_grad()
    def init_weights(self):
        nn.init.normal_(self.wte.weight, mean=0.0, std=0.8)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = 3 ** 0.5 * self.config.dim_embd ** -0.5
        nn.init.uniform_(self.blocks.attns.w_qkv, -s, s)
        nn.init.zeros_(self.blocks.attns.w_o)
        nn.init.uniform_(self.blocks.mlps.w_fc, -s * 0.4, s * 0.4)
        nn.init.zeros_(self.blocks.mlps.w_proj)
        self.pe_cache.reset_buffers()
        if self.scale_param is not None:
            self.scale_param.reset_parameters()
        if self.blocks.attns.qk_gain is not None:
            nn.init.ones_(self.blocks.attns.qk_gain)

    def post_load_reset(self) -> None:
        self.pe_cache.reset_buffers()

    # --- scaling-law accounting (used by the budget) ---
    def num_scaling_params(self) -> int:
        matrices = (self.blocks.attns.w_qkv.numel() + self.blocks.attns.w_o.numel()
                    + self.blocks.mlps.w_fc.numel() + self.blocks.mlps.w_proj.numel())
        return matrices + self.lm_head.weight.numel()

    def estimate_flops(self) -> float:
        return 6.0 * self.num_scaling_params()

    # --- optimizer routing ---
    def optim_param_spec(self, gb) -> list[dict]:
        c = gb.cfg
        groups = [
            gb.adamw(self.wte.weight, c.embedding_lr, c.embedding_betas, c.embedding_weight_decay),
            gb.adamw(self.lm_head.weight, c.unembedding_lr, c.unembedding_betas, c.unembedding_weight_decay),
            gb.muon(self.blocks.attns.w_qkv, num_splits=3),
            gb.muon(self.blocks.attns.w_o),
            gb.muon(self.blocks.mlps.w_fc),
            gb.muon(self.blocks.mlps.w_proj),
        ]
        # With the decoupled s optimizer the scale leaves the main optimizer
        # entirely (the trainer owns it on its own clock).
        if self.scale_param is not None and not c.softmax_scale_decoupled:
            groups.append(gb.adamw(
                self.scale_param.theta, c.softmax_scale_lr, c.softmax_scale_betas,
                c.softmax_scale_weight_decay, tag="softmax_scale",
            ))
        if self.blocks.attns.qk_gain is not None:              # the q/k gains: AdamW, no decay
            groups.append(gb.adamw(self.blocks.attns.qk_gain, c.qk_gain_lr, c.qk_gain_betas,
                                   c.qk_gain_weight_decay, tag="qk_gain"))
        return groups

    def forward(self, ids: Tensor) -> Tensor:
        """``ids``: ``[B, T]`` → logits ``[B, T, vocab]`` (fp32, softcapped)."""
        x = self.wte(ids)
        fixed_scale = self.config.softmax_scale
        for i in range(self.config.num_layers):
            scale = self.scale_param(i) if self.scale_param is not None else fixed_scale
            x = self.blocks(
                x, layer_idx=i, norm_factory=self.norm_factory,
                pe_cache=self.pe_cache, is_causal=True, softmax_scale=scale,
            )
        h = rmsnorm(x)
        logits = self.lm_head(h).float()
        softcap = self.config.logit_softcap
        if softcap is not None:
            logits = softcap * torch.tanh(logits / softcap)
        return logits
