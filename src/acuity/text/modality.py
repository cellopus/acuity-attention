"""TextModality: plugs the causal-LM (GPT) test vehicle into the shared trainer.

Data: ClimbMix-400B parquet, tokenized on the fly and BOS-aligned best-fit
packed (or, with ``--min-doc-tokens``, one long document per row).
Eval: tokenizer-independent bits-per-byte + perplexity.
"""

from __future__ import annotations

from typing import Callable, Iterator

import torch
import torch.nn.functional as F

from ..config import BudgetConfig, OptimizerConfig, recipe_knobs
from ..modality import Modality
from .config import GPTConfig, TokenizerConfig, gpt_config_preset
from .data import BestFitPackingLoader, ClimbMixDataset
from .eval import evaluate_loss_metrics
from .model import GPT
from .tokenizer import RustBPETokenizer


class TextModality(Modality):
    name = "text"
    model_cls = GPT
    primary_metric = ("bpb", "min")

    def add_cli_args(self, parser) -> None:
        g = parser.add_argument_group("text modality")
        g.add_argument("--dim-head", type=int, default=128, help="head dimension D")
        g.add_argument("--dim-embd", type=int, default=-1,
                       help="override the preset's width (-1 = keep the preset; must be "
                            "divisible by --dim-head)")
        g.add_argument("--num-layers", type=int, default=-1,
                       help="override the preset's depth (-1 = the preset's num_layers)")
        g.add_argument("--ref-aspect", type=int, default=-1,
                       help="aspect ratio (dim_embd / num_layers) of the scaling-law reference model; "
                            "-1 = the model's own. Pin it (e.g. 64) so every model of a width-versus-depth "
                            "sweep at a fixed parameter count trains under one regime (tokens per step, "
                            "learning rate, weight decay)")
        g.add_argument("--seq-len", type=int, default=2048, help="context length T")
        g.add_argument("--vocab-size-kb", type=int, default=32, help="vocab_size = N * 1024")
        g.add_argument("--base-rope", type=float, default=100000.0, help="RoPE base frequency")
        g.add_argument("--softmax-scale", type=float, default=None,
                       help="fixed scale s; None → sqrt(dim_head) (RMS-QK-equivalent baseline). "
                            "In scripts.eval: evaluate a fixed-scale checkpoint at s, weights frozen")
        g.add_argument("--learnable-scale", type=str, default=None,
                       choices=("global", "per_layer", "per_head"),
                       help="optional learnable scale, initialised at --softmax-scale (default: fixed s)")
        g.add_argument("--learnable-scale-param", type=str, default="softplus",
                       choices=("softplus", "log"),
                       help="the coordinate the learnable scale is optimised in "
                            "(log = s = exp θ; equal steps in ln s)")
        g.add_argument("--min-doc-tokens", type=int, default=0,
                       help="single-long-document rows: keep only ClimbMix documents of at least N tokens "
                            "and fill each row with one document's first T+1 tokens, no packing (N must "
                            "be ≥ seq_len + 1). 0 = the default best-fit packed stream")
        g.add_argument("--qk-gain", action="store_true",
                       help="learnable per-channel gains on the L2-normed q and k, one [dim_head] vector "
                            "each per layer, shared across heads, init 1, AdamW without weight decay "
                            "(off = the gain-free trunk)")
        g.add_argument("--target-param-data-ratio", type=float, default=12.0,
                       help="Chinchilla tokens-per-param ratio")
        g.add_argument("--num-iterations", type=int, default=-1,
                       help="explicit optimizer-step count (overrides Chinchilla horizon)")

    def build_configs(self, args, hw):
        tok_config = TokenizerConfig(vocab_size=args.vocab_size_kb * 1024)
        self.tok_config = tok_config
        self.tokenizer = RustBPETokenizer.from_directory(tok_config)
        self.token_bytes = RustBPETokenizer.load_token_bytes(tok_config, device=hw.device)
        vocab_size = self.tokenizer.get_vocab_size()
        hw.print0(f"[text] tokenizer: {tok_config.file_path} | vocab {vocab_size:,}")

        overrides = dict(vocab_size=vocab_size, dim_head=args.dim_head,
                         seq_len=args.seq_len, base_rope=args.base_rope)
        if getattr(args, "dim_embd", -1) and getattr(args, "dim_embd", -1) > 0:
            overrides["dim_embd"] = args.dim_embd
        if getattr(args, "num_layers", -1) and getattr(args, "num_layers", -1) > 0:
            overrides["num_layers"] = args.num_layers
        self.min_doc_tokens = int(getattr(args, "min_doc_tokens", 0) or 0)
        if self.min_doc_tokens > 0:
            assert self.min_doc_tokens >= args.seq_len + 1, \
                "--min-doc-tokens must be ≥ seq_len + 1 (one document per row)"
        if args.softmax_scale is not None:
            overrides["softmax_scale"] = args.softmax_scale
        if getattr(args, "qk_gain", False):
            overrides["qk_gain"] = True
        if args.learnable_scale is not None:
            overrides["learnable_scale"] = args.learnable_scale
            overrides["learnable_scale_param"] = getattr(args, "learnable_scale_param", "softplus")
        model_config = gpt_config_preset(args.model, **overrides)

        # Scaling-law sizing from meta-built param counts (no real allocation).
        with torch.device("meta"):
            n_scaling = GPT(model_config).num_scaling_params()
            aspect = model_config.dim_embd // model_config.num_layers
            if getattr(args, "ref_aspect", -1) and getattr(args, "ref_aspect", -1) > 0:
                aspect = args.ref_aspect                       # one reference model for the whole sweep
            n_ref = GPT(GPTConfig.ref_config(aspect)).num_scaling_params()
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
        opt_config = OptimizerConfig(lr_scale=budget.lr_scale, wd_scale=budget.wd_scale, **recipe_knobs(args),
                                     softmax_scale_decoupled=(getattr(args, "s_optim", "group") == "decoupled"))
        return model_config, opt_config, budget

    def build_model(self, model_config) -> GPT:
        return GPT(model_config)

    def build_dataloaders(self, model_config, budget, hw) -> tuple[Iterator, Callable]:
        def make_loader(split):
            mdt = getattr(self, "min_doc_tokens", 0)
            if mdt > 0:
                # Single-long-document rows: every document is longer than a row, so a
                # one-document buffer makes the packer crop each row from a single
                # document's start, in stream order.
                ds = ClimbMixDataset(self.tokenizer, split, start=hw.rank, step=hw.world_size,
                                     min_doc_tokens=mdt, tokenizer_threads=32)
                return iter(BestFitPackingLoader(
                    ds, batch_size=budget.device_batch_size,
                    seq_len=model_config.seq_len, device=str(hw.device), buffer_size=1,
                ))
            ds = ClimbMixDataset(self.tokenizer, split, start=hw.rank, step=hw.world_size)
            return iter(BestFitPackingLoader(
                ds, batch_size=budget.device_batch_size,
                seq_len=model_config.seq_len, device=str(hw.device),
            ))

        return make_loader("train"), (lambda: make_loader("val"))

    def loss(self, logits, targets):
        return F.cross_entropy(
            logits.view(-1, logits.size(-1)), targets.view(-1),
            ignore_index=-1, reduction="mean",
        )

    def evaluate(self, model, hw, make_val_loader, eval_steps) -> dict[str, float]:
        return evaluate_loss_metrics(model, make_val_loader(), eval_steps, self.token_bytes)
