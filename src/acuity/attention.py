"""Acuity Attention: L2-normalized queries and keys with an explicit softmax scale.

Two design choices define it:

1. **L2 prepass on Q and K.** Both are normalised onto the unit hypersphere
   before the inner product, so ⟨Q̂, K̂⟩ ∈ [-1, 1] (cosine attention).
2. **A free scalar softmax scale ``s``.** The *acuity* (sharpness) of the
   softmax, decoupled from ``dim_head``. It replaces the canonical ``1/√D``
   denominator. Larger ``s`` ⇒ wider logit gap between matched and unmatched
   pairs ⇒ more peaked softmax.

Passing ``softmax_scale=sqrt(dim_head)`` on the L2-normed Q, K reproduces
standard RMS-QK (RMSNorm on q and k, no learnable gains) with the
conventional ``1/√D`` scaling: the canonical
baseline every comparison is made against.

The whole helper runs through PyTorch SDPA. ``is_causal=True`` for the
autoregressive models studied here.
"""

import torch
from torch import Tensor
import torch.nn.functional as F

from . import probe as _probe

# The fixed scale the paper recommends. The model configs default to sqrt(dim_head)
# (the baseline); pass --softmax-scale 16 to train at this value.
ACUITY_DEFAULT_SCALE: float = 16.0


def rmsnorm(x: Tensor) -> Tensor:
    return F.rms_norm(x, (x.size(-1),))


def l2norm(x: Tensor) -> Tensor:
    return F.normalize(x, dim=-1)


class NormFactory:
    """Pre/post residual norms only.

    QK is L2-normalised inside the attention path (see ``acuity_attention``),
    so the factory carries no qk/v switch.
    """

    func_map = {
        "RMS": rmsnorm,
        "L2": l2norm,
        None: lambda x: x,
    }

    def __init__(self, pre_norm: str | None = "RMS", post_norm: str | None = None):
        self.pre_norm = self.func_map[pre_norm]
        self.post_norm = self.func_map[post_norm]


def acuity_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    is_causal: bool = False,
    softmax_scale: float | Tensor | None = None,
    qk_gain: Tensor | None = None,
) -> Tensor:
    """Acuity Attention via PyTorch SDPA: built-in L2 QK norm + decoupled scale.

    Inputs are ``[B, T, H, D]`` bf16. The L2 prepass on Q / K is applied in
    PyTorch; SDPA then runs in ``[B, H, T, D]`` layout and the output is
    transposed back.

    ``softmax_scale`` multiplies the cosine ⟨Q̂, K̂⟩ ∈ [-1, 1]: ``sqrt(dim_head)``
    reproduces the conventional scaling, 16 is the recommended fixed value.
    ``None`` falls through to SDPA's default ``1/√D`` (rarely what you want here;
    the model configs resolve ``None`` to ``sqrt(dim_head)`` before the call).

    If ``softmax_scale`` is a tensor (a learnable 0-dim scalar or a per-head
    ``[num_heads]`` vector), we pre-multiply the L2-normed K by it and pass
    ``scale=1.0`` to SDPA. That keeps SDPA on its fast scalar-scale path while
    preserving grad flow back to the learnable parameter (SDPA's own ``scale``
    argument is a Python float, so passing a tensor would error or break the
    fast path).

    Tensor scale shape handling:
      - 0-dim tensor: one scalar for the layer, broadcasts trivially.
      - 1-dim ``[num_heads]`` tensor: per-head scale. Reshaped explicitly to
        ``[1, 1, H, 1]`` so it broadcasts over ``[B, T, H, D]`` on the H axis;
        without the reshape, default right-alignment broadcasting would map
        ``[H]`` onto the D axis (wrong).

    ``qk_gain``: an optional ``[2, D]`` pair of learnable per-channel gains, one
    for the queries and one for the keys, shared across heads, multiplied onto
    the L2-normed vectors before the scale. The logit becomes
    ``s·Σ_c g_q,c g_k,c q̂_c k̂_c``: no longer a cosine, and the gained norms vary
    with the input. ``None`` (the gain-free default) leaves every path
    untouched. The probe records the gained vectors, so its weights and margins
    are those of the actual softmax input.
    """
    q = l2norm(q)
    k = l2norm(k)
    if qk_gain is not None:
        q = q * qk_gain[0].to(q.dtype)                 # [D] broadcasts over [B, T, H, D]
        k = k * qk_gain[1].to(k.dtype)
    # Probe tap: when a probe context is active, recompute the attention
    # weights + cosine geometry explicitly as a side-effect (SDPA below still
    # produces the real output). One ``is None`` check when not probing, so
    # training is untouched.
    sink = _probe.current_sink()
    if sink is not None:
        _probe.record(q, k, softmax_scale, is_causal)
    if isinstance(softmax_scale, Tensor):
        # Cast scale to k's dtype (bf16); grad flows through this cast back to
        # the source parameter.
        scale_bf = softmax_scale.to(k.dtype)
        if scale_bf.dim() == 1:
            # Per-head: [H] → [1, 1, H, 1] for explicit broadcast over [B, T, H, D].
            scale_bf = scale_bf.view(1, 1, -1, 1)
        k = k * scale_bf
        sdpa_scale = 1.0
    else:
        sdpa_scale = softmax_scale
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    o = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, scale=sdpa_scale)
    return o.transpose(1, 2)
