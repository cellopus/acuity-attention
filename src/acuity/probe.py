"""Attention probe: recompute the softmax weights that SDPA never materialises.

``acuity_attention`` runs through PyTorch SDPA, which fuses the softmax and
**never materialises the attention weights**. The margin statistics need those
weights, plus the raw cosine geometry.

This module recomputes ``A = softmax(s · l2norm(q) · l2norm(k)ᵀ)`` (with ``qk_gain``,
the normalised vectors times their per-channel gains) **explicitly, in fp32**, as a side-effect of the normal forward (the real SDPA output still
flows, so the val metric is unaffected). The hook is non-invasive: a *probe
sink* is consulted inside :func:`acuity.attention.acuity_attention` only when a
probe context is active, so no modality forward changes and training is
untouched (the global is ``None`` at compile time → the no-probe branch is
specialised away).

Per ``(layer, head)`` it records, over causal queries:

* ``scale`` — the effective scale ``s`` actually applied.
* ``entropy`` ``H = −Σ wᵢ ln wᵢ`` and ``n_eff = exp(H)`` — the effective number
  of attended keys.
* ``top1_mass`` — the softmax weight of each query's top key.
* ``c_plus`` — the top cosine ``c₊`` of each query.
* ``c_minus`` / ``sigma`` — mean / std of the remaining (competing) cosines.
* ``delta`` ``= c₊ − c₋`` — the gap ``Δ_QK``, and ``delta_over_sigma2 = Δ/σ²``.
* ``soft_delta`` — the dispersion-corrected margin: the top cosine against the
  log-mean-exp of the rest at the head's own scale, so that
  ``s·soft_delta = logit(p_top) + ln(n−1)``. It tends to ``delta`` as ``s → 0``
  and never exceeds it.
* ``delta_perm`` (opt-in, ``geometry_null=True``) — the shuffled-key null: the
  same gap protocol with each query's keys taken from a different sequence of
  the batch, so the query–key pairing is destroyed while positions, the causal
  mask and the marginal cosine distribution are kept.

``entropy``, ``n_eff`` and ``top1_mass`` average queries with at least two
visible keys; the gap statistics (``c_plus`` … ``delta_perm``) average only
queries with at least ``min_distractors`` competitors. The resolution is
``ρ = mean_layers mean_heads(scale · delta) / ln(T − 1)``; ``scripts/eval.py
--probe`` computes it from these channels.

Usage (see ``scripts/eval.py --probe``)::

    from acuity.probe import probe_attention
    with probe_attention(causal=True) as sink:
        for inputs, _ in batches:
            with sink.pass_():
                model(inputs)
    stats = sink.aggregate()   # per-layer dict of head-arrays + head-means
"""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

# Active probe sink, or None. Read on the hot path of ``acuity_attention``; when
# None (always, during training) the branch costs one ``is`` check and is
# constant-folded by torch.compile.
_ACTIVE_SINK: "ProbeSink | None" = None

_EPS = 1e-12
# Cosine-std floor: σ→0 at early causal positions (≤1 distractor) would blow up
# Δ/σ²; the statistic is only defined once σ is estimable.
_SIGMA_FLOOR = 1e-3

#: channels recorded on every probe pass (per layer, one value per head)
KEYS = ("scale", "entropy", "n_eff", "c_plus", "c_minus", "sigma",
        "delta", "delta_over_sigma2", "soft_delta", "top1_mass")
#: channels recorded only with ``geometry_null=True``
NULL_KEYS = ("delta_perm",)


def current_sink() -> "ProbeSink | None":
    return _ACTIVE_SINK


@dataclass
class ProbeSink:
    """Collector for probe statistics across one or more forward passes.

    Each model forward should be wrapped in :meth:`pass_` so per-layer records
    line up across batches (attention calls happen in layer order within a
    forward). :meth:`aggregate` then averages pass-wise per layer.
    """

    causal: bool = False
    #: gap stats only aggregate queries with ≥ this many distractors, so σ is
    #: estimable (trivially met at real sequence lengths).
    min_distractors: int = 8
    #: also record the shuffled-key null ``delta_perm`` (needs batch ≥ 2).
    geometry_null: bool = False
    #: list of passes; each pass is a list of per-layer stat dicts (layer order)
    passes: list[list[dict]] = field(default_factory=list)

    @contextlib.contextmanager
    def pass_(self):
        self.passes.append([])
        yield

    def _record_layer(self, stats: dict) -> None:
        if not self.passes:
            self.passes.append([])
        self.passes[-1].append(stats)

    def aggregate(self, passes: "list | None" = None) -> dict:
        """Average per-layer stats across passes → a serialisable dict.

        Returns ``{"num_layers", "num_heads", "causal", "num_passes", "layers":
        [...]}`` where each layer carries head-arrays (one per channel) and
        head-mean scalars (``*_mean``).
        """
        src = self.passes if passes is None else passes
        if not src or not src[0]:
            return {"num_layers": 0, "num_heads": 0, "causal": self.causal, "layers": []}
        num_layers = len(src[0])
        # Keep only complete passes (a partial forward would misalign layers).
        complete = [p for p in src if len(p) == num_layers]
        keys = KEYS + tuple(k for k in NULL_KEYS if k in complete[0][0])
        layers = []
        for li in range(num_layers):
            agg: dict = {}
            for key in keys:
                # stack [num_passes, num_heads] → mean over passes
                vals = torch.stack([torch.as_tensor(p[li][key]) for p in complete], dim=0)
                head_arr = vals.mean(dim=0)
                agg[key] = [round(float(x), 6) for x in head_arr.tolist()]
                agg[f"{key}_mean"] = round(float(head_arr.mean()), 6)
            layers.append(agg)
        num_heads = len(layers[0]["entropy"]) if layers else 0
        return {
            "num_layers": num_layers,
            "num_heads": num_heads,
            "causal": self.causal,
            "num_passes": len(complete),
            "layers": layers,
        }


@contextlib.contextmanager
def probe_attention(causal: bool = False, min_distractors: int = 8,
                    geometry_null: bool = False):
    """Activate the probe; ``acuity_attention`` records into the yielded sink."""
    global _ACTIVE_SINK
    prev = _ACTIVE_SINK
    sink = ProbeSink(causal=causal, min_distractors=min_distractors,
                     geometry_null=geometry_null)
    _ACTIVE_SINK = sink
    try:
        yield sink
    finally:
        _ACTIVE_SINK = prev


def _resolve_scale(softmax_scale, num_heads: int, dim_head: int) -> Tensor:
    """Effective per-head scale vector ``[num_heads]`` actually applied by SDPA.

    Mirrors ``acuity_attention``'s contract: ``None`` → SDPA default ``1/√D``;
    a float / 0-dim tensor → shared; a ``[num_heads]`` tensor → per-head.
    """
    if softmax_scale is None:
        s = 1.0 / math.sqrt(dim_head)
        return torch.full((num_heads,), s, dtype=torch.float32)
    if isinstance(softmax_scale, Tensor):
        t = softmax_scale.detach().float()
        if t.dim() == 0:
            return t.expand(num_heads).clone()
        return t.reshape(-1)[:num_heads].clone()
    return torch.full((num_heads,), float(softmax_scale), dtype=torch.float32)


@torch.no_grad()
def record(qn: Tensor, kn: Tensor, softmax_scale, is_causal: bool) -> None:
    """Compute + stash per-head probe stats from L2-normed ``q``, ``k``.

    ``qn``/``kn`` are ``[B, T, H, D]`` (already L2-normed, as in
    ``acuity_attention`` right before the SDPA call). The real forward is
    untouched; this only observes.
    """
    sink = _ACTIVE_SINK
    if sink is None:
        return
    B, T, H, D = qn.shape
    scale_vec = _resolve_scale(softmax_scale, H, D)  # [H] fp32, on cpu
    qf = qn.detach().float()
    kf = kn.detach().float()
    device = qf.device

    if is_causal:
        # valid keys j <= i; additive mask for softmax + boolean for stats.
        idx = torch.arange(T, device=device)
        valid = idx[None, :] <= idx[:, None]              # [T,T] (query i, key j)
    else:
        valid = torch.ones(T, T, dtype=torch.bool, device=device)
    neg_inf_mask = torch.where(valid, 0.0, float("-inf")).to(torch.float32)  # [T,T]
    n_valid = valid.sum(dim=-1).clamp(min=1).float()      # [T] keys visible per query
    has_distractor = n_valid >= 2                          # entropy/n_eff: ≥2 keys
    gap_ok = (n_valid - 1.0) >= sink.min_distractors       # gap stats: σ estimable

    ent_h, neff_h, cp_h, cm_h, sg_h, dl_h, dos_h, sd_h, t1_h = ([] for _ in range(9))
    geom_null = sink.geometry_null
    if geom_null:
        assert B >= 2, "geometry_null needs batch >= 2 (the null pairs across sequences)"
        dperm_h = []
    for h in range(H):
        s = float(scale_vec[h])
        q_h = qf[:, :, h, :]                               # [B,T,D]
        k_h = kf[:, :, h, :]
        cos = torch.matmul(q_h, k_h.transpose(-1, -2))     # [B,T,T] cosine ∈ [-1,1]

        # --- weights / entropy (scaled logits) ---
        logits = cos * s + neg_inf_mask                    # broadcast [T,T] over B
        a = torch.softmax(logits, dim=-1)                  # [B,T,T]
        ent = -(a * torch.log(a.clamp_min(_EPS))).sum(dim=-1)   # [B,T] per query
        # average over queries with >=2 visible keys, over batch
        qmask = has_distractor[None, :].expand(B, T)
        denom = qmask.sum().clamp(min=1)
        ent_mean = (ent * qmask).sum() / denom
        ent_h.append(ent_mean)
        neff_h.append(torch.exp(ent_mean))
        # the top key's softmax weight, over the same query population
        t1_h.append((a.amax(dim=-1) * qmask).sum() / denom)

        # --- cosine-gap geometry (unscaled cosine) ---
        cos_masked = cos.masked_fill(~valid[None], 0.0)    # invalid → 0 contribution
        c_max = cos.masked_fill(~valid[None], float("-inf")).amax(dim=-1)   # [B,T]
        sum_all = cos_masked.sum(dim=-1)                   # [B,T]
        sumsq_all = (cos_masked * cos_masked).sum(dim=-1)
        nd = (n_valid - 1.0).clamp(min=1.0)[None, :]       # distractor count [1,T]
        c_minus = (sum_all - c_max) / nd
        var = (sumsq_all - c_max * c_max) / nd - c_minus * c_minus
        sigma = var.clamp_min(0.0).sqrt().clamp_min(_SIGMA_FLOOR)
        delta = c_max - c_minus
        dos = delta / (sigma * sigma)
        # gap stats aggregate only over queries with σ estimable (≥ min_distractors)
        gmask = gap_ok[None, :].expand(B, T)
        gden = gmask.sum().clamp(min=1)

        # --- the dispersion-corrected (soft) margin. `delta` measures the top
        # cosine against the ARITHMETIC mean of the rest; `soft_delta` measures it
        # against the log-mean-exp of the rest at the head's own scale,
        #     Δ_soft(i) = c_max(i) − (1/s)·ln( mean_{j≠top} exp(s·cos_ij) ),
        # so that s·Δ_soft = logit(p_top) + ln(n−1): the top key's log-odds against
        # the whole rest, plus the row's competitor count. Δ_soft → Δ_QK as s → 0
        # and Δ_soft ≤ Δ_QK (Jensen). Same population as `delta`; exact per row.
        lse_all = torch.logsumexp(logits, dim=-1)          # [B,T] ln Σ_valid e^{logit}
        l_top = logits.amax(dim=-1)                        # [B,T] = s·c_max on valid keys
        rest = (torch.exp(lse_all - l_top) - 1.0).clamp_min(_EPS)   # Σ_{j≠top} e^{logit_j − l_top}
        soft_delta = (torch.log(nd) - torch.log(rest)) / s          # [B,T]
        sd_h.append((soft_delta * gmask).sum() / gden)

        # --- the shuffled-key null: identical protocol, keys from a DIFFERENT
        # sequence (batch axis rolled by one). Same positions, same causal mask,
        # same marginal cosine distribution; only the query–key pairing is gone.
        if geom_null:
            cos_p = torch.matmul(q_h, torch.roll(k_h, 1, dims=0).transpose(-1, -2))
            cmax_p = cos_p.masked_fill(~valid[None], float("-inf")).amax(dim=-1)
            sum_p = cos_p.masked_fill(~valid[None], 0.0).sum(dim=-1)
            delta_p = cmax_p - (sum_p - cmax_p) / nd
            dperm_h.append((delta_p * gmask).sum() / gden)

        cp_h.append((c_max * gmask).sum() / gden)
        cm_h.append((c_minus * gmask).sum() / gden)
        sg_h.append((sigma * gmask).sum() / gden)
        dl_h.append((delta * gmask).sum() / gden)
        dos_h.append((dos * gmask).sum() / gden)

    layer_stats = {
        "scale": scale_vec.cpu(),
        "entropy": torch.stack(ent_h).cpu(),
        "n_eff": torch.stack(neff_h).cpu(),
        "c_plus": torch.stack(cp_h).cpu(),
        "c_minus": torch.stack(cm_h).cpu(),
        "sigma": torch.stack(sg_h).cpu(),
        "delta": torch.stack(dl_h).cpu(),
        "delta_over_sigma2": torch.stack(dos_h).cpu(),
        "soft_delta": torch.stack(sd_h).cpu(),
        "top1_mass": torch.stack(t1_h).cpu(),
    }
    if geom_null:
        layer_stats["delta_perm"] = torch.stack(dperm_h).cpu()
    sink._record_layer(layer_stats)
