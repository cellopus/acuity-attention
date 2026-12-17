"""Unified evaluation entry point.

    python -m scripts.eval --modality text --model d8 --model-tag d8-s16 --eval-steps 100

Loads a checkpoint by tag (arch and scale taken from the checkpoint) and runs
the modality's eval suite on held-out data (text: loss, bits per byte,
perplexity; RNA: loss, bits per symbol and per token, perplexity).

``--softmax-scale s`` evaluates a fixed-scale checkpoint at the scale ``s``
instead of the one it was trained at, with the weights frozen. Sweeping it traces
a frozen model's loss against the scale; its minimum sits at the trained scale:

    for s in 8 11.31 16 22.63 32; do
      python -m scripts.eval --modality text --model d8 --model-tag d8-s16 \\
          --softmax-scale $s --probe-out runs/d8-s16-at-$s.json
    done

``--probe`` additionally recomputes the attention weights, which SDPA does not
expose, and records, per
(layer, head), the scale, the gap ``Δ_QK``, the dispersion-corrected margin and
the top-key mass (see ``src/acuity/probe.py``), and the resolution

    ρ = mean_layers mean_heads(s · Δ_QK) / ln(T − 1),

with ``T`` the probed window. ``--probe-out`` writes the JSON record:

    python -m scripts.eval --modality text --model d8 --model-tag d8-s16 \\
        --probe --per-layer --probe-out runs/d8-s16.json
"""

from __future__ import annotations

import argparse
import json
import math
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

from acuity.modality import MODALITIES, get_modality
from acuity.probe import probe_attention
from acuity.runtime import HardwareConfig


def _trunk_summary(probe: dict) -> dict:
    """Mean over layers of each per-layer head-mean: a compact run-level digest."""
    layers = probe.get("layers", [])
    if not layers:
        return {}
    keys = [k for k in layers[0] if k.endswith("_mean")]
    return {k: round(sum(L[k] for L in layers) / len(layers), 6) for k in keys}


def resolution(probe: dict, seq_len: int) -> dict:
    """ρ_ℓ = mean_heads(scale_h · Δ_h) / ln(T − 1) per layer, and ρ = mean_ℓ ρ_ℓ."""
    log_t = math.log(seq_len - 1)
    rho_l = []
    for L in probe["layers"]:
        ph = [sc * d for sc, d in zip(L["scale"], L["delta"])]
        rho_l.append(sum(ph) / len(ph) / log_t)
    rho = sum(rho_l) / len(rho_l)
    cv = (sum((r - rho) ** 2 for r in rho_l) / len(rho_l)) ** 0.5 / rho if rho else 0.0
    # rho_cv: coefficient of variation of the per-layer rho
    return {"rho": round(rho, 6), "rho_cv": round(cv, 6),
            "rho_layers": [round(r, 6) for r in rho_l], "seq_len": seq_len}


def set_eval_scale(model, scale: float) -> None:
    """Evaluate a fixed-scale model at ``scale``; the weights, the trained geometry, are untouched.

    The forward reads ``config.softmax_scale`` on every call, so the attention and
    the probe both see the new value. A model that learned its scale has no single
    value to replace and is refused.
    """
    if getattr(model, "scale_param", None) is not None:
        raise SystemExit("--softmax-scale at evaluation needs a fixed-scale checkpoint; "
                         "this one learned its scale")
    model.config.softmax_scale = float(scale)


def run_probe(args, model, make_val_loader) -> dict:
    """Run the attention probe over a few validation batches → serialisable stats dict."""
    val_iter = make_val_loader()
    with probe_attention(causal=True, min_distractors=args.min_distractors,
                         geometry_null=args.geometry_null) as sink:
        with torch.no_grad():
            for _ in range(args.probe_batches):
                try:
                    inputs, _targets, _state = next(val_iter)
                except StopIteration:
                    break
                with sink.pass_():
                    model(inputs)
    probe = sink.aggregate()
    out = {**resolution(probe, model.config.seq_len),
           "trunk": _trunk_summary(probe),
           "num_layers": probe["num_layers"], "num_heads": probe["num_heads"],
           "causal": probe["causal"], "num_passes": probe.get("num_passes", 0)}
    if args.per_layer:
        out["layers"] = probe["layers"]
    return out


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--modality", required=True, choices=MODALITIES)
    known, _ = pre.parse_known_args()
    modality = get_modality(known.modality)

    p = argparse.ArgumentParser(description="Evaluate an Acuity Attention checkpoint")
    p.add_argument("--modality", required=True, choices=MODALITIES)
    p.add_argument("--model", required=True, help="arch preset, for the modality's config builder (the evaluated "
                   "architecture is read from the checkpoint)")
    p.add_argument("--model-tag", required=True, help="checkpoint subdir to load")
    p.add_argument("--step", type=int, default=-1, help="checkpoint step (-1 = latest)")
    p.add_argument("--device-batch-size", type=int, default=16)
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--probe", action="store_true",
                   help="record per-(layer, head) margin statistics and the resolution ρ")
    p.add_argument("--per-layer", action="store_true",
                   help="emit full per-layer/head probe arrays (else ρ and the trunk summary only)")
    p.add_argument("--probe-batches", type=int, default=4, help="val batches to probe over")
    p.add_argument("--min-distractors", type=int, default=8,
                   help="min competitors per query for the gap stats (σ estimable)")
    p.add_argument("--geometry-null", action="store_true",
                   help="also record the shuffled-key null (delta_perm): the same gap with each "
                        "query's keys taken from another sequence of the batch; needs batch >= 2")
    p.add_argument("--probe-seq-len", type=int, default=None,
                   help="override the val-loader window (must be ≤ the trained seq_len; RoPE "
                        "slices down safely); ρ then uses this window's T")
    p.add_argument("--probe-out", default=None, help="also write the JSON result to this path")
    p.add_argument("--no-eval", action="store_true",
                   help="skip the modality eval suite (probe stats only)")
    # The modality flags (tokenizer size, --synthetic, --min-doc-tokens, …) select
    # the held-out data. The architecture and the scale come from the checkpoint;
    # the modality's --softmax-scale, if given, sets the evaluated scale instead
    # (see set_eval_scale).
    modality.add_cli_args(p)
    args = p.parse_args()

    hw = HardwareConfig.init()
    # Sets modality state (tokenizer / token_bytes for text); budget gives batch size.
    _, _, budget = modality.build_configs(args, hw)
    step = args.step if args.step >= 0 else None
    model, _, meta = modality.model_cls.load(args.model_tag, step, hw.device)
    model.eval()
    trained_scale = model.config.softmax_scale
    given = getattr(args, "softmax_scale", None)
    if given is not None:
        set_eval_scale(model, given)
    if args.probe_seq_len is not None:
        assert args.probe_seq_len <= model.config.seq_len, \
            "probe window must not exceed the trained seq_len (RoPE only slices down)"
        model.config.seq_len = args.probe_seq_len
    _, make_val_loader = modality.build_dataloaders(model.config, budget, hw)

    result = {"model_tag": args.model_tag, "modality": args.modality,
              "step": meta.get("step"), "softmax_scale": model.config.softmax_scale,
              "softmax_scale_trained": trained_scale,
              "learnable_scale": getattr(model.config, "learnable_scale", None)}
    sp = getattr(model, "scale_param", None)             # the learned value(s), not the init
    result["softmax_scale_learned"] = (sp.value().detach().float().flatten().tolist() if sp is not None else None)
    if not args.no_eval:
        result["metrics"] = modality.evaluate(model, hw, make_val_loader, args.eval_steps)
    if args.probe:
        result["probe"] = run_probe(args, model, make_val_loader)

    payload = json.dumps(result, indent=2)
    hw.print0(payload)
    if args.probe_out and hw.is_master:
        os.makedirs(os.path.dirname(os.path.abspath(args.probe_out)), exist_ok=True)
        with open(args.probe_out, "w", encoding="utf-8") as f:
            f.write(payload)
    hw.cleanup()


if __name__ == "__main__":
    main()
