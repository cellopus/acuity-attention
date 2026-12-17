"""Unified pretraining entry point.

    python -m scripts.train --modality text --model d8 --run dummy --dim-head 128 --softmax-scale 16
    python -m scripts.train --modality bio  --model d12 --kmer 5 --run dummy --softmax-scale 16
    OMP_NUM_THREADS=1 torchrun --nproc-per-node=2 -m scripts.train --modality text --model d20 --run d20

``--modality`` selects the plugin; everything modality-specific (arch preset
``--model``, head dim, corpus, …) is registered by that modality's
``add_cli_args``. The shared training loop lives in ``acuity.trainer``.
"""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from acuity.modality import MODALITIES, get_modality
from acuity.runtime import HardwareConfig
from acuity.trainer import train


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pretrain an Acuity Attention model")
    p.add_argument("--modality", required=True, choices=MODALITIES)
    p.add_argument("--model", required=True, help="arch preset (text: d8/d12/d16/d20/d26/d30; RNA: d8/d12/d20/d26/d30)")
    p.add_argument("--run", default="dummy", help="run name ('dummy' disables wandb)")
    p.add_argument("--model-tag", default=None, help="checkpoint subdir (default: run name)")
    p.add_argument("--wandb-project", default="acuity-attention")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device-batch-size", type=int, default=16,
                   help="sequences per device per fwd/bwd; tokens per step are fixed by the "
                        "budget, so this only sets the gradient-accumulation count")
    p.add_argument("--eval-every", type=int, default=200, help="eval every N steps (<=0 = only last)")
    p.add_argument("--eval-steps", type=int, default=20, help="eval iterations")
    p.add_argument("--save-every", type=int, default=-1, help="checkpoint every N steps (-1 = only last)")
    # learnable-scale s-LR schedule on the main-optimizer route (no-op unless --learnable-scale is set)
    p.add_argument("--s-lr-peak", type=float, default=1.0,
                   help="multiplier on the learnable scale's rate (1 = off)")
    p.add_argument("--s-lr-frontload-frac", type=float, default=0.5,
                   help="fraction of the run by which the multiplier has decayed linearly back to 1")
    p.add_argument("--s-lr-hold-steps", type=int, default=-1,
                   help="steps at the peak multiplier before it decays (-1 = the whole run)")
    # the recipe knobs
    p.add_argument("--lr-mult", type=float, default=1.0,
                   help="multiply the embedding, head and matrix rates (on top of the budget's lr_scale; "
                        "not the learnable scale's rate). 1 = the recipe")
    p.add_argument("--adamw-decay-mult", type=float, default=0.0,
                   help="multiple of the recipe's nominal embedding/head weight decay that acts. 0 = the "
                        "recipe as trained in the paper (the nominal decay rounds away in bf16); 1 = nominal")
    p.add_argument("--param-dtype", default="bf16", choices=("bf16", "fp32"),
                   help="bf16 = the recipe (parameters cast to bf16); fp32 = fp32 master weights, "
                        "forward and eval under bf16 autocast")
    # The decoupled learnable-s optimizer (its own Adam, its own clock: hold the
    # rate for s-front-frac of the run, decay linearly to zero over
    # s-decay-frac, then frozen). No-op unless --s-optim decoupled.
    p.add_argument("--s-optim", type=str, default="group", choices=("group", "decoupled"),
                   help="group = the scale rides in the main optimizer; "
                        "decoupled = its own Adam on its own clock")
    p.add_argument("--s-lr", type=float, default=0.01, help="decoupled s rate (per step, in the θ coordinate)")
    p.add_argument("--s-front-frac", type=float, default=0.2, help="decoupled: hold the rate for this fraction of steps")
    p.add_argument("--s-decay-frac", type=float, default=0.2, help="decoupled: then decay to zero over this fraction; frozen after")
    p.add_argument("--s-theta-fp32", action="store_true",
                   help="keep the learnable scale's θ in fp32 on the group route too "
                        "(in bf16 a 0.003 step near θ ≈ 8–32 rounds away)")
    return p


def main():
    # Two-phase parse: resolve --modality first so it can register its own flags.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--modality", required=True, choices=MODALITIES)
    known, _ = pre.parse_known_args()
    modality = get_modality(known.modality)

    parser = build_parser()
    modality.add_cli_args(parser)
    args = parser.parse_args()

    hw = HardwareConfig.init()
    train(modality, args, hw)


if __name__ == "__main__":
    main()
