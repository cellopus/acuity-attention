"""Modality-agnostic configuration: the optimizer hyperparameters, the training
budget (throughput + horizon), and the shared on-disk model root.

Per-modality architecture configs (``GPTConfig``, ``BioConfig``) and data
locations live in the modality subpackages (``acuity.text.config`` /
``acuity.bio.config``).
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

# Shared checkpoint root. Per-modality data dirs live in the modality configs.
MODEL_DIR = os.path.expanduser(os.environ.get("ACUITY_MODEL_DIR", "~/.cache/acuity/models"))


@dataclass
class OptimizerConfig:
    """Hybrid Muon + AdamW hyperparameters. ``lr_scale`` / ``wd_scale`` are the
    batch- and model-size rescalings computed by ``BudgetConfig``, applied at
    construction; ``softmax_scale_*`` govern the optional
    learnable-acuity parameter (tagged ``"softmax_scale"`` so the s-LR schedule
    can find it).

    ``lr_mult`` multiplies the embedding, head and matrix rates on top of
    ``lr_scale`` (not the learnable scale's rate); 1 = the recipe.
    ``adamw_decay_mult`` multiplies the embedding and head weight decay below,
    which are the nominal values inherited with the recipe. Its default, 0,
    reproduces the paper's runs: with bf16 parameters a decay applied as a
    separate op rounds away, so the nominal decay had no effect.
    ``adamw_step_fused`` folds the decay into the update so that it acts;
    1 = the nominal decay, acting. The Muon matrix decay is folded into the
    Muon update and is unaffected."""

    lr_scale: float = 1.0
    wd_scale: float = 1.0
    lr_mult: float = 1.0
    adamw_decay_mult: float = 0.0
    warmup_steps: int = 40
    muon_momentum_warmup_steps: int = 400
    warmdown_ratio: float = 0.65
    final_lr_frac: float = 0.05
    # AdamW group: input embeddings
    embedding_lr: float = 0.2
    embedding_betas: tuple[float, float] = (0.8, 0.995)
    embedding_weight_decay: float = 0.001
    # AdamW group: output head
    unembedding_lr: float = 0.004
    unembedding_betas: tuple[float, float] = (0.8, 0.96)
    unembedding_weight_decay: float = 0.01
    adamw_eps: float = 1e-10
    # Muon matrix group: shared across w_qkv, w_o, w_fc, w_proj.
    matrix_lr: float = 0.02
    matrix_momentum: float = 0.9
    matrix_beta2: float = 0.95
    matrix_weight_decay: float = 0.0
    muon_ns_steps: int = 5
    # AdamW group: optional learnable softmax scale (acuity). Bypasses lr_scale
    # so an absolute-units LR scan on s stays interpretable.
    softmax_scale_lr: float = 0.003
    softmax_scale_betas: tuple[float, float] = (0.9, 0.999)
    softmax_scale_weight_decay: float = 0.0
    # True routes the learnable scale OUT of this optimizer; the trainer then
    # runs it on its own Adam with its own hold → decay → freeze clock
    # (``--s-optim decoupled``), independent of the trunk's warmup and decay.
    softmax_scale_decoupled: bool = False
    # AdamW group: optional learnable per-channel q/k gains. Absolute units like
    # the learnable scale (bypasses lr_scale), no weight decay, so a gain is
    # pulled toward nothing but the loss.
    qk_gain_lr: float = 0.003
    qk_gain_betas: tuple[float, float] = (0.9, 0.999)
    qk_gain_weight_decay: float = 0.0

    def __post_init__(self):
        rate = self.lr_scale * self.lr_mult
        self.embedding_lr = self.embedding_lr * rate
        self.unembedding_lr = self.unembedding_lr * rate
        self.matrix_lr = self.matrix_lr * rate
        self.matrix_weight_decay = self.matrix_weight_decay * self.wd_scale
        self.embedding_weight_decay = self.embedding_weight_decay * self.wd_scale * self.adamw_decay_mult
        self.unembedding_weight_decay = self.unembedding_weight_decay * self.wd_scale * self.adamw_decay_mult


def recipe_knobs(args) -> dict:
    """The recipe overrides every modality passes to ``OptimizerConfig``
    (``--lr-mult``, ``--adamw-decay-mult``); absent flags give the recipe as trained in the paper."""
    return dict(lr_mult=float(getattr(args, "lr_mult", 1.0)),
                adamw_decay_mult=float(getattr(args, "adamw_decay_mult", 0.0)))


@dataclass
class BudgetConfig:
    """Per-run training throughput + horizon, orthogonal to the architecture.

    Compute-optimal sizing: given a reference model and a tokens-per-parameter
    ratio (Chinchilla-style), it derives the token horizon, the tokens per step
    (growing as the 0.383 power of the training tokens), the step count, and the
    learning-rate and weight-decay rescalings.
    """

    num_ref_params: int = -1
    num_ref_tokens_per_step: int = 2 ** 19
    num_scaling_params: int = -1
    num_scaling_tokens_per_step: int = -1
    target_param_data_ratio: float = 12.0
    target_seq_len: int = 2048
    target_flops: float = -1.0
    target_tokens: int = -1
    target_steps: int = -1
    device_batch_size: int = 32
    device_world_size: int = 1
    num_iters_per_step: int = -1
    num_iters: int = -1
    lr_scale: float = 1.0
    wd_scale: float = 1.0

    def __post_init__(self):
        assert self.device_batch_size > 0, f"device_batch_size must be positive, got {self.device_batch_size}"
        assert self.device_world_size > 0, f"device_world_size must be positive, got {self.device_world_size}"
        assert self.num_scaling_params > 0, f"num_scaling_params must be positive, got {self.num_scaling_params}"
        if self.target_param_data_ratio > 0:
            self.target_tokens = int(self.target_param_data_ratio * self.num_scaling_params)
        else:
            assert self.target_tokens > 0, f"target_tokens must be positive, got {self.target_tokens}"
        if self.num_ref_params > 0:
            r_scale = self.num_scaling_params / self.num_ref_params
            scaling_tokens_per_step = self.num_ref_tokens_per_step * r_scale ** 0.383
            self.num_scaling_tokens_per_step = 2 ** round(math.log2(scaling_tokens_per_step))
            self.target_flops = self.target_tokens * self.num_scaling_params * 6.0
            self.target_steps = self.target_tokens // self.num_scaling_tokens_per_step
            self.num_iters_per_step = self.num_scaling_tokens_per_step // (
                self.target_seq_len * self.device_batch_size * self.device_world_size
            )
            self.num_iters_per_step = max(self.num_iters_per_step, 1)
            self.num_iters = self.num_iters_per_step * self.target_steps
            r_batch = self.num_scaling_tokens_per_step / self.num_ref_tokens_per_step
            self.lr_scale = r_batch ** 0.5
            self.wd_scale = self.lr_scale / r_scale
