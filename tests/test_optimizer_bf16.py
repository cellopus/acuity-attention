"""The AdamW kernel's weight decay on bf16 parameters, and the recipe knobs.

The trainer casts the model's parameters to bf16, and on Python 3.14 the fused
AdamW step runs eager. Applied as its own op, ``p.mul_(1 - lr * wd)`` rounds
back to the same bf16 value whenever ``lr * wd < 2**-9``, so applied that way
the recipe's nominal embedding and head decay has no effect.
``adamw_step_fused`` folds the decay into the update in fp32 and rounds once.
These checks pin:

- a decay applied as its own op is a no-op on bf16;
- the folded decay acts on bf16, close to fp32 AdamW's shrink;
- at ``wd = 0`` the two agree bit for bit on fp32 (CPU), and on bf16 on CUDA,
  where the paper's models were trained (skipped on a CPU-only host, where bf16
  ``add_`` rounds differently);
- ``OptimizerConfig``'s defaults are the recipe as trained (decay 0), and
  ``lr_mult`` / ``adamw_decay_mult`` scale what they say.

Run:
    uv run python tests/test_optimizer_bf16.py
"""
from __future__ import annotations

import sys

import torch

from acuity.config import OptimizerConfig, recipe_knobs
from acuity.optimizer import adamw_step_fused

T = lambda x: torch.tensor(float(x), dtype=torch.float32)   # 0-D CPU hyperparameter tensors


def _separate_decay(p, grad, ea, es, step_t, lr_t, b1, b2, eps, wd):
    """Reference AdamW step with the decay applied as its own op."""
    p.mul_(1 - lr_t * wd)
    ea.lerp_(grad, 1 - b1)
    es.lerp_(grad.square(), 1 - b2)
    bias1, bias2 = 1 - b1 ** step_t, 1 - b2 ** step_t
    denom = (es / bias2).sqrt() + eps
    p.add_(ea / denom, alpha=-(lr_t / bias1))


def _run(kernel, dtype, wd, device="cpu", steps=120, lr=0.2, shape=(512, 64)):
    gen = torch.Generator(device=device).manual_seed(7)
    p = (torch.randn(shape, device=device, generator=gen) * 0.8).to(dtype)
    ea, es = torch.zeros_like(p), torch.zeros_like(p)
    for t in range(1, steps + 1):
        grad = (torch.randn(shape, device=device, generator=gen) * 1e-3).to(dtype)
        kernel(p, grad, ea, es, T(t), T(lr), T(0.8), T(0.995), T(1e-10), T(wd))
    return p


def _rms(x):
    return x.float().pow(2).mean().sqrt().item()


def test_separate_decay_decay_rounds_away_in_bf16():
    a = _run(_separate_decay, torch.bfloat16, 1e-3)            # lr * wd = 2e-4 < 2**-9
    b = _run(_separate_decay, torch.bfloat16, 0.0)
    assert torch.equal(a, b), "separate-op decay should be a no-op in bf16"


def test_folded_decay_acts_in_bf16():
    ref = _rms(_run(adamw_step_fused, torch.float32, 0.0))
    fp32 = 1 - _rms(_run(adamw_step_fused, torch.float32, 1e-3)) / ref
    bf16 = 1 - _rms(_run(adamw_step_fused, torch.bfloat16, 1e-3)) / _rms(_run(adamw_step_fused, torch.bfloat16, 0.0))
    assert fp32 > 0.01, f"fp32 shrink {fp32:.4f} too small for the test to mean anything"
    assert 0.4 * fp32 < bf16 < 1.6 * fp32, f"bf16 shrink {bf16:.4f} vs fp32 {fp32:.4f}"


def test_wd0_bit_identical_fp32():
    a = _run(_separate_decay, torch.float32, 0.0)
    b = _run(adamw_step_fused, torch.float32, 0.0)
    assert torch.equal(a, b), "at wd=0 the fused step must equal the reference on fp32"


def test_wd0_bit_identical_bf16_cuda():
    if not torch.cuda.is_available():
        print("    (skip: no CUDA; the bf16 bit-identity is a CUDA property)")
        return
    for wd_ref in (0.0, 1e-3):          # at the recipe's decay the separate op rounds away
        a = _run(_separate_decay, torch.bfloat16, wd_ref, device="cuda")
        b = _run(adamw_step_fused, torch.bfloat16, 0.0, device="cuda")
        assert torch.equal(a, b), f"CUDA bf16: reference (wd={wd_ref}) != fused step (wd=0)"


def test_config_defaults_are_as_run():
    c = OptimizerConfig(lr_scale=0.5, wd_scale=2.0)
    assert c.embedding_weight_decay == 0.0 and c.unembedding_weight_decay == 0.0
    assert c.matrix_lr == 0.02 * 0.5 and c.embedding_lr == 0.2 * 0.5 and c.unembedding_lr == 0.004 * 0.5


def test_config_knobs():
    c = OptimizerConfig(lr_scale=0.5, wd_scale=2.0, lr_mult=2.0, adamw_decay_mult=1.0)
    assert abs(c.matrix_lr - 0.02) < 1e-12 and abs(c.embedding_lr - 0.2) < 1e-12
    assert abs(c.unembedding_lr - 0.004) < 1e-12
    assert abs(c.embedding_weight_decay - 0.002) < 1e-12 and abs(c.unembedding_weight_decay - 0.02) < 1e-12
    assert c.softmax_scale_lr == OptimizerConfig().softmax_scale_lr, "lr_mult must not touch the scale's rate"
    assert c.matrix_weight_decay == 0.0

    class A:                              # recipe_knobs on a namespace without the flags = the recipe
        pass
    assert recipe_knobs(A()) == {"lr_mult": 1.0, "adamw_decay_mult": 0.0}
    a = A(); a.lr_mult, a.adamw_decay_mult = 1.4142, 1.0
    assert recipe_knobs(a) == {"lr_mult": 1.4142, "adamw_decay_mult": 1.0}


def main() -> int:
    tests = [test_separate_decay_decay_rounds_away_in_bf16, test_folded_decay_acts_in_bf16,
             test_wd0_bit_identical_fp32, test_wd0_bit_identical_bf16_cuda,
             test_config_defaults_are_as_run, test_config_knobs]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except (AssertionError, SystemExit) as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} optimizer bf16 checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
