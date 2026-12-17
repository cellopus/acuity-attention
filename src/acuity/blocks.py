"""Modality-agnostic transformer trunk.

Every component is parameterised by ``num_layers`` with weights **stacked across
layers** (``[num_layers, ...]``) and indexed per layer at forward time; the
Muon optimiser treats the leading dim as a batch of matrices so each layer is
orthogonalised independently.
"""

import math

import torch
from torch import nn, Tensor

from .attention import NormFactory, acuity_attention


class MLPBlocks(nn.Module):
    """ReLU² (relu then square) feed-forward for all layers, 4× expansion."""

    def __init__(self, num_layers: int, dim_embd: int, mlp_ratio: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.mlp_ratio = mlp_ratio
        dim_hidden = dim_embd * mlp_ratio
        self.w_fc = nn.Parameter(torch.empty(num_layers, dim_embd, dim_hidden))
        self.w_proj = nn.Parameter(torch.empty(num_layers, dim_hidden, dim_embd))

    def forward(self, x: Tensor, layer_idx: int) -> Tensor:
        x = torch.matmul(x, self.w_fc[layer_idx])
        x = torch.relu_(x).square()
        x = torch.matmul(x, self.w_proj[layer_idx])
        return x


def _inv_softplus(s: float) -> float:
    """θ such that ``softplus(θ) == s``, used to initialise a learnable scale
    at a target value ``s``."""
    return math.log(math.expm1(s))


class ScaleParam(nn.Module):
    """Learnable softmax scale (the attention *acuity*).

    The default recipe is a **fixed** ``s``: a plain float, no parameter.
    This module is the optional learnable variant:

      - ``"global"``    — one scalar shared by all layers
      - ``"per_layer"`` — ``[num_layers]``
      - ``"per_head"``  — ``[num_layers, num_heads]``

    ``forward(layer_idx)`` returns the scale for that layer as a 0-dim tensor
    (global / per_layer) or a ``[num_heads]`` tensor (per_head), ready to pass
    straight to :func:`acuity.attention.acuity_attention`.

    ``init_value`` sets the effective scale at start.

    ``param`` picks the coordinate the optimizer moves: ``"softplus"``
    (``s = softplus(θ)``) or ``"log"`` (``s = exp(θ)``, so equal steps are
    equal steps in ``ln s`` and an init above the optimum descends as easily as
    one below climbs).
    """

    _MODES = {"global", "per_layer", "per_head"}
    _PARAMS = {"softplus", "log"}

    def __init__(self, mode: str, num_layers: int, num_heads: int,
                 init_value: float = 16.0, param: str = "softplus"):
        super().__init__()
        assert mode in self._MODES, f"mode must be one of {self._MODES}, got {mode!r}"
        assert param in self._PARAMS, f"param must be one of {self._PARAMS}, got {param!r}"
        self.mode = mode
        self.param = param
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.init_value = init_value
        if mode == "global":
            shape = ()
        elif mode == "per_layer":
            shape = (num_layers,)
        else:
            shape = (num_layers, num_heads)
        self.theta = nn.Parameter(torch.empty(shape))
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self) -> None:
        if self.param == "log":
            self.theta.fill_(math.log(self.init_value))
        else:
            self.theta.fill_(_inv_softplus(self.init_value))

    def value(self) -> Tensor:
        """The effective scale(s) in ``s`` units: the coordinate map applied to ``θ``."""
        if self.param == "log":
            return torch.exp(self.theta)
        return torch.nn.functional.softplus(self.theta)

    def forward(self, layer_idx: int) -> Tensor:
        eff = self.value()
        if self.mode == "global":
            return eff                      # 0-dim, shared
        return eff[layer_idx]               # 0-dim (per_layer) or [H] (per_head)


class AttentionBlocks(nn.Module):
    """Multi-head attention for all layers: fused QKV projection, built-in L2 QK
    norm (inside :func:`acuity_attention`), RoPE, decoupled softmax scale,
    output projection."""

    def __init__(self, num_layers: int, dim_embd: int, dim_head: int, qk_gain: bool = False):
        super().__init__()
        self.num_layers = num_layers
        self.dim_embd = dim_embd
        self.dim_head = dim_head
        self.num_heads = dim_embd // dim_head
        assert self.num_heads > 0, "num_heads must be positive"
        self.w_qkv = nn.Parameter(torch.empty(num_layers, dim_embd, dim_embd * 3))
        self.w_o = nn.Parameter(torch.empty(num_layers, dim_embd, dim_embd))
        # Optional learnable per-channel gains on the normalized q and k,
        # [layer, q|k, D], shared across heads; off (None) by default.
        if qk_gain:
            self.qk_gain = nn.Parameter(torch.ones(num_layers, 2, dim_head))
        else:
            self.register_parameter("qk_gain", None)

    def forward(self, x: Tensor, layer_idx: int,
                pe_cache: nn.Module | None = None,
                is_causal: bool = False,
                softmax_scale: float | Tensor | None = None) -> Tensor:
        w_qkv = self.w_qkv[layer_idx]
        w_o = self.w_o[layer_idx]
        B, T, C = x.size()
        qkv = torch.matmul(x, w_qkv).view(B, T, 3, self.num_heads, self.dim_head)
        q, k, v = qkv.unbind(dim=2)
        if pe_cache is not None:
            q = pe_cache(q)
            k = pe_cache(k)
        gain = self.qk_gain[layer_idx] if self.qk_gain is not None else None
        o = acuity_attention(q, k, v, is_causal=is_causal, softmax_scale=softmax_scale, qk_gain=gain)
        # reshape, not view: SDPA may return strided output when dim_head is
        # not a multiple of 8; for all 8-divisible heads this is the identical
        # no-copy view path.
        o = torch.matmul(o.reshape(B, T, -1), w_o)
        return o


class TransformerBlocks(nn.Module):
    """Stack of ``num_layers`` pre-norm transformer blocks (attention + ReLU²
    MLP, residual)."""

    def __init__(self, num_layers: int, dim_embd: int, dim_head: int,
                 mlp_ratio: int = 4, qk_gain: bool = False):
        super().__init__()
        self.attns = AttentionBlocks(num_layers, dim_embd, dim_head, qk_gain=qk_gain)
        self.mlps = MLPBlocks(num_layers, dim_embd, mlp_ratio=mlp_ratio)

    def forward(self, x: Tensor, layer_idx: int,
                norm_factory: NormFactory = NormFactory(),
                pe_cache: nn.Module | None = None,
                is_causal: bool = False,
                softmax_scale: float | Tensor | None = None) -> Tensor:
        # attention sub-block
        r = norm_factory.pre_norm(x)
        r = self.attns(r, layer_idx, pe_cache, is_causal, softmax_scale)
        x = x + norm_factory.post_norm(r)
        # MLP sub-block
        r = norm_factory.pre_norm(x)
        r = self.mlps(r, layer_idx)
        x = x + norm_factory.post_norm(r)
        return x
