"""CPU checks for the learnable-scale machinery: the log coordinate of
``ScaleParam``, the routing
of the scale OUT of the main optimizer under ``softmax_scale_decoupled``, the
hold → decay → freeze clock, and that a plain Adam on θ moves the scale from a
real gradient and holds it once the clock reaches zero.

Run:
    uv run python tests/test_learnable_s_decoupled.py
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict

import torch

from acuity.blocks import ScaleParam
from acuity.config import OptimizerConfig
from acuity.optimizer import GroupBuilder
from acuity.schedule import decoupled_s_mult
from acuity.text.config import GPTConfig
from acuity.text.model import GPT


def _gpt(**kw) -> GPTConfig:
    return GPTConfig(vocab_size=1024, seq_len=32, num_layers=2, dim_embd=64, dim_head=16, **kw)


def test_log_param_init_and_value():
    for init in (8.0, 16.0, 32.0):
        sp = ScaleParam("global", 2, 4, init_value=init, param="log")
        assert abs(sp.theta.item() - math.log(init)) < 1e-6, (init, sp.theta.item())
        assert abs(sp.value().item() - init) < 1e-4
        assert abs(sp(0).item() - init) < 1e-4
    sp = ScaleParam("global", 2, 4, init_value=16.0)          # the default coordinate is softplus
    assert sp.param == "softplus" and abs(sp.value().item() - 16.0) < 1e-4
    sp = ScaleParam("per_layer", 3, 4, init_value=8.0, param="log")
    assert sp(2).item() > 0 and abs(sp(2).item() - 8.0) < 1e-4


def test_log_param_symmetric_steps():
    # equal steps in θ are equal RATIOS in s, above and below the init
    sp = ScaleParam("global", 2, 4, init_value=16.0, param="log")
    with torch.no_grad():
        sp.theta += 0.5
        up = sp.value().item()
        sp.theta -= 1.0
        down = sp.value().item()
    assert abs(up / 16.0 - 16.0 / down) < 1e-4, (up, down)


def test_config_round_trip_and_model_param():
    cfg = _gpt(learnable_scale="global", learnable_scale_param="log", softmax_scale=8.0)
    rebuilt = GPTConfig(**asdict(cfg))
    assert rebuilt.learnable_scale_param == "log"
    m = GPT(cfg)
    m.init_weights()
    assert m.scale_param is not None and m.scale_param.param == "log"
    assert abs(m.scale_param.value().item() - 8.0) < 1e-4
    try:
        _gpt(learnable_scale="global", learnable_scale_param="exp")
        raise SystemExit("bad learnable_scale_param accepted")
    except AssertionError:
        pass


def test_decoupled_routing():
    cfg = _gpt(learnable_scale="global", learnable_scale_param="log")
    m = GPT(cfg)
    m.init_weights()
    groups_in = m.optim_param_spec(GroupBuilder(OptimizerConfig()))
    groups_out = m.optim_param_spec(GroupBuilder(OptimizerConfig(softmax_scale_decoupled=True)))
    assert any(g.get("tag") == "softmax_scale" for g in groups_in), "main-optimizer route lost the scale group"
    assert not any(g.get("tag") == "softmax_scale" for g in groups_out), "decoupled route still carries the scale"
    assert not any(p is m.scale_param.theta for g in groups_out for p in g["params"])
    assert len(groups_out) == len(groups_in) - 1


def test_clock():
    n = 1000
    assert decoupled_s_mult(0, n, 0.2, 0.2) == 1.0
    assert decoupled_s_mult(199, n, 0.2, 0.2) == 1.0
    assert abs(decoupled_s_mult(300, n, 0.2, 0.2) - 0.5) < 1e-9
    assert decoupled_s_mult(400, n, 0.2, 0.2) == 0.0
    assert decoupled_s_mult(999, n, 0.2, 0.2) == 0.0
    vals = [decoupled_s_mult(s, n, 0.2, 0.2) for s in range(n)]
    assert all(a >= b for a, b in zip(vals, vals[1:])), "clock is not monotone"
    assert decoupled_s_mult(5, 10, 0.0, 0.0) == 0.0          # degenerate: frozen from the start


def test_adam_moves_theta_then_holds():
    torch.manual_seed(0)
    cfg = _gpt(learnable_scale="global", learnable_scale_param="log", softmax_scale=8.0)
    m = GPT(cfg)
    m.init_weights()
    # init_weights zeroes the attention output projection, so at step 0 no
    # gradient reaches q/k or θ; give it a small random value as one trunk
    # step would.
    torch.nn.init.normal_(m.blocks.attns.w_o, std=0.02)
    theta = m.scale_param.theta
    opt = torch.optim.Adam([theta], lr=0.05, betas=(0.9, 0.95), eps=1e-10)
    ids = torch.randint(0, 1024, (2, 33))
    x, y = ids[:, :-1], ids[:, 1:]

    def loss_fn():
        logits = m(x)
        return torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))

    loss_fn().backward()
    assert theta.grad is not None and theta.grad.abs().item() > 0, "no gradient reached θ"
    before = theta.item()
    opt.step()
    after = theta.item()
    assert abs(after - before) > 1e-4, "Adam did not move θ"
    assert abs(after - before) < 0.2, "a single Adam step moved θ by more than a few multiples of lr"
    opt.zero_grad(set_to_none=True)
    for g in opt.param_groups:                                  # the frozen phase: lr 0 → no move
        g["lr"] = 0.0
    loss_fn().backward()
    opt.step()
    assert theta.item() == after, "θ moved while frozen"


def main() -> int:
    tests = [test_log_param_init_and_value, test_log_param_symmetric_steps,
             test_config_round_trip_and_model_param, test_decoupled_routing,
             test_clock, test_adam_moves_theta_then_holds]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except (AssertionError, SystemExit) as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} learnable-s decoupled CPU checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
