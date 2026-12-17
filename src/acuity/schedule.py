"""Per-step hyperparameter schedules, shared across modalities.

Three-stage LR (linear warmup → constant → linear warmdown), Muon momentum
warmup→warmdown, weight-decay cosine-to-zero, and the learning-rate multiplier of
a learnable scale (default: held for the whole run; optionally decayed linearly
back to 1).
``decoupled_s_mult`` is the separate clock of the decoupled learnable-scale
optimizer.
"""

from __future__ import annotations

import math

from .config import OptimizerConfig


def decoupled_s_mult(step: int, num_steps: int, front_frac: float, decay_frac: float) -> float:
    """The decoupled learnable-s clock. 1.0 for the first ``front_frac`` of the
    run, a linear decay to 0.0 over the next ``decay_frac``, then 0.0: the
    scale is frozen and the trunk finishes training at the value it chose."""
    front = int(front_frac * num_steps)
    decay = max(1, int(decay_frac * num_steps))
    if step < front:
        return 1.0
    if step >= front + decay:
        return 0.0
    return 1.0 - (step - front) / decay


class Schedule:
    """Builds the per-step multipliers from an :class:`OptimizerConfig` and the
    total step count, and applies them to optimizer param groups."""

    def __init__(self, cfg: OptimizerConfig, num_steps: int,
                 s_lr_peak: float = 1.0, s_lr_frontload_frac: float = 0.5,
                 s_lr_hold_steps: int = -1):
        self.cfg = cfg
        self.num_steps = max(1, num_steps)
        self.warmup_steps = max(1, cfg.warmup_steps)
        self.final_lr_frac = cfg.final_lr_frac
        self.warmdown_steps = max(1, round(cfg.warmdown_ratio * self.num_steps))
        self.warmdown_start = self.num_steps - self.warmdown_steps
        # Clamp the momentum warmup so short (e.g. dummy) runs don't trip the
        # mom_warmup < warmdown_start invariant.
        self.mom_warmup = min(cfg.muon_momentum_warmup_steps, max(1, self.warmdown_start - 1))
        self.s_lr_peak = s_lr_peak
        self.s_lr_frontload_frac = s_lr_frontload_frac
        self.s_lr_hold_steps = s_lr_hold_steps

    def lr_mult(self, step: int) -> float:
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        if step <= self.warmdown_start:
            return 1.0
        progress = (self.num_steps - step) / self.warmdown_steps
        return progress * 1.0 + (1 - progress) * self.final_lr_frac

    def muon_momentum(self, step: int) -> float:
        if step < self.mom_warmup:
            f = step / self.mom_warmup
            return (1 - f) * 0.85 + f * 0.97
        if step >= self.warmdown_start:
            progress = (step - self.warmdown_start) / self.warmdown_steps
            return 0.97 * (1 - progress) + 0.90 * progress
        return 0.97

    def wd_mult(self, step: int) -> float:
        return 0.5 * (1 + math.cos(math.pi * step / self.num_steps))

    def s_lr_mult(self, step: int) -> float:
        """Learning-rate multiplier for the learnable-scale parameter group.

        Default ``s_lr_hold_steps = -1`` holds the peak for the entire run.
        Otherwise hold the peak for N steps, then decay linearly to 1.0 by the
        fraction ``s_lr_frontload_frac`` of the run.
        """
        peak = self.s_lr_peak
        if peak <= 1.0:
            return 1.0
        hold = self.s_lr_hold_steps if self.s_lr_hold_steps >= 0 else self.num_steps
        if step < hold:
            return peak
        decay_window = max(1, int(self.s_lr_frontload_frac * self.num_steps) - hold)
        frac = min(1.0, (step - hold) / decay_window)
        return peak - (peak - 1.0) * frac

    def apply(self, optimizer, step: int) -> float:
        """Set lr / momentum / weight_decay / s-LR on all groups. Returns the
        global LR multiplier (for logging)."""
        lrm = self.lr_mult(step)
        mom = self.muon_momentum(step)
        wdm = self.wd_mult(step)
        s_mult = self.s_lr_mult(step)
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] * lrm
            if group.get("kind") == "muon":
                group["momentum"] = mom
                group["weight_decay"] = wdm * self.cfg.matrix_weight_decay
            if group.get("tag") == "softmax_scale" and s_mult != 1.0:
                group["lr"] = group["lr"] * s_mult
        return lrm
