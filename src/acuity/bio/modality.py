"""BioModality: plugs the RNA (cDNA) causal-LM into the shared trainer.

Data: the prepared index-addressed dataset (``scripts/bio_prepare.py``;
``--synthetic`` for a corpus-free smoke test). Rows are BOS-aligned like text
(delimiter at position 0, best-fit packing). Eval: bits per symbol on ``val``,
plus ``val_species`` (the held-out species) reported alongside. ``--kmer``
tokenises the same symbols as fixed-frame k-mers; the loss is then reported per
symbol (``bpb``) as well as per token.
"""

from __future__ import annotations

from typing import Callable, Iterator

import torch
import torch.nn.functional as F

from ..config import BudgetConfig, OptimizerConfig, recipe_knobs
from ..modality import Modality
from .config import DATA_DIR, KINDS, BioConfig, bio_config_preset
from .data import BioIndexDataset, BioPackingLoader, SyntheticBioDataset
from .eval import evaluate_bio_loss_metrics
from .model import BioLM


def bio_opt_config(budget, head_lr_scale: float = 1.0, **knobs) -> OptimizerConfig:
    """The shared optimizer recipe, with the two head groups (input embedding,
    output head) scaled by ``head_lr_scale`` before the budget's own lr_scale.
    A 6-row embedding gets a clean gradient on every row every step, and at the
    text recipe's 0.2 it can spike at depth 12; a large k-mer head at the same
    depth did not. ``knobs`` = ``recipe_knobs(args)``."""
    f = OptimizerConfig.__dataclass_fields__
    return OptimizerConfig(lr_scale=budget.lr_scale, wd_scale=budget.wd_scale,
                           embedding_lr=f["embedding_lr"].default * head_lr_scale,
                           unembedding_lr=f["unembedding_lr"].default * head_lr_scale, **knobs)


class BioModality(Modality):
    name = "bio"
    model_cls = BioLM
    primary_metric = ("bpb", "min")       # bits per symbol (= bits per token at kmer 1)

    def add_cli_args(self, parser) -> None:
        g = parser.add_argument_group("bio modality")
        g.add_argument("--kind", type=str, default="cdna", choices=KINDS,
                       help="cdna: RNA transcripts over EOS A C G T N")
        g.add_argument("--data-dir", type=str, default=DATA_DIR, help="prepared dataset root")
        g.add_argument("--dim-head", type=int, default=128, help="head dimension D")
        g.add_argument("--seq-len", type=int, default=2048, help="symbols per window")
        g.add_argument("--base-rope", type=float, default=100000.0, help="RoPE base frequency")
        g.add_argument("--softmax-scale", type=float, default=None,
                       help="fixed scale s; None → sqrt(dim_head) (RMS-QK-equivalent baseline). "
                            "In scripts.eval: evaluate a fixed-scale checkpoint at s, weights frozen")
        g.add_argument("--learnable-scale", type=str, default=None,
                       choices=("global", "per_layer", "per_head"),
                       help="learn the scale (initialised at --softmax-scale); default: fixed")
        g.add_argument("--kmer", type=int, default=1,
                       help="fixed-frame k-mer tokens (1 = per-symbol; e.g. 3 or 5)")
        g.add_argument("--min-length", type=int, default=32, help="drop sequences shorter than this (symbols)")
        g.add_argument("--max-unknown-frac", type=float, default=0.10,
                       help="drop sequences with more unknown symbols than this fraction")
        g.add_argument("--head-lr-scale", type=float, default=1.0,
                       help="multiplies the embedding and unembedding AdamW learning rates (e.g. 0.25 "
                            "for the 6-token head at depth 12); the trunk's Muon rate is untouched")
        g.add_argument("--target-param-data-ratio", type=float, default=12.0,
                       help="Chinchilla tokens-per-param ratio")
        g.add_argument("--num-iterations", type=int, default=-1,
                       help="explicit optimizer-step count (overrides Chinchilla horizon)")
        g.add_argument("--synthetic", action="store_true",
                       help="train/eval on random symbols (no dataset needed; smoke test only)")

    def build_configs(self, args, hw):
        overrides = dict(
            kind=args.kind, dim_head=args.dim_head, seq_len=args.seq_len, base_rope=args.base_rope,
            min_length=args.min_length, max_unknown_frac=args.max_unknown_frac, kmer=args.kmer,
        )
        if args.softmax_scale is not None:
            overrides["softmax_scale"] = args.softmax_scale
        if args.learnable_scale is not None:
            overrides["learnable_scale"] = args.learnable_scale
        model_config = bio_config_preset(args.model, **overrides)
        hw.print0(f"[bio] kind {model_config.kind} | {model_config.layout().describe()} "
                  f"(padded {model_config.embed_vocab_size}) | window {model_config.seq_len} tokens")
        with torch.device("meta"):
            n_scaling = BioLM(model_config).num_scaling_params()
            aspect = model_config.dim_embd // model_config.num_layers
            n_ref = BioLM(BioConfig.ref_config(aspect, kind=model_config.kind, kmer=model_config.kmer)).num_scaling_params()
        budget = BudgetConfig(
            device_batch_size=args.device_batch_size, device_world_size=hw.world_size,
            num_ref_params=n_ref, num_scaling_params=n_scaling,
            target_param_data_ratio=args.target_param_data_ratio,
            target_seq_len=model_config.seq_len,
        )
        if args.num_iterations > 0:
            budget.target_steps = args.num_iterations
            budget.target_tokens = budget.target_steps * budget.num_scaling_tokens_per_step
            budget.num_iters = budget.num_iters_per_step * budget.target_steps
        opt_config = bio_opt_config(budget, float(getattr(args, "head_lr_scale", 1.0)), **recipe_knobs(args))
        if opt_config.embedding_lr != OptimizerConfig(lr_scale=budget.lr_scale, **recipe_knobs(args)).embedding_lr:
            hw.print0(f"[bio] head lr scale {args.head_lr_scale:g}: embedding lr {opt_config.embedding_lr:.4g}, "
                      f"unembedding lr {opt_config.unembedding_lr:.4g} (matrix lr {opt_config.matrix_lr:.4g} unchanged)")
        self._synthetic = bool(getattr(args, "synthetic", False))
        self._data_dir = getattr(args, "data_dir", DATA_DIR)
        self._seed = int(getattr(args, "seed", 0))
        return model_config, opt_config, budget

    def build_model(self, model_config) -> BioLM:
        return BioLM(model_config)

    def _dataset(self, model_config, split: str, hw, shuffle: bool, seed_offset: int):
        if self._synthetic:
            return SyntheticBioDataset(model_config.vocab_size, seed=hw.rank + seed_offset,
                                       max_doc_len=model_config.seq_len + 1)
        return BioIndexDataset(
            model_config.kind, split, data_dir=self._data_dir,
            min_length=model_config.min_length, max_unknown_frac=model_config.max_unknown_frac,
            rank=hw.rank, world_size=hw.world_size, shuffle=shuffle, seed=self._seed + seed_offset,
            max_doc_len=model_config.seq_len + 1,      # chunk long transcripts to one row
            kmer=model_config.kmer,
        )

    def build_dataloaders(self, model_config, budget, hw) -> tuple[Iterator, Callable]:
        def make_loader(split, shuffle, seed_offset):
            return iter(BioPackingLoader(
                self._dataset(model_config, split, hw, shuffle, seed_offset),
                batch_size=budget.device_batch_size, seq_len=model_config.seq_len, device=str(hw.device),
            ))

        train_ds = self._dataset(model_config, "train", hw, True, 0)
        if not self._synthetic:
            hw.print0(f"[bio] train: {train_ds.n_kept:,}/{train_ds.n_total:,} sequences after filters, "
                      f"{train_ds.num_symbols()/1e9:.3f} G symbols on this rank")
        train_loader = iter(BioPackingLoader(
            train_ds, batch_size=budget.device_batch_size, seq_len=model_config.seq_len, device=str(hw.device),
        ))
        self._make_species_loader = (lambda: make_loader("val_species", False, 20_000)) if not self._synthetic else None

        def make_val_loader():
            return make_loader("val", False, 10_000)

        return train_loader, make_val_loader

    def loss(self, logits, targets):
        return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)

    def evaluate(self, model, hw, make_val_loader, eval_steps) -> dict[str, float]:
        m = model
        while not hasattr(m, "config"):                 # torch.compile / DDP wrappers
            m = getattr(m, "_orig_mod", None) or getattr(m, "module")
        tb = m.config.layout().token_bases
        out = evaluate_bio_loss_metrics(model, make_val_loader(), eval_steps, token_bases=tb)
        species = getattr(self, "_make_species_loader", None)
        if species is not None:
            try:
                sp = evaluate_bio_loss_metrics(model, species(), eval_steps, token_bases=tb)
                out["bpt_species"] = sp["bpt"]
                out["bpb_species"] = sp["bpb"]
            except (FileNotFoundError, ValueError):
                pass
        return out
