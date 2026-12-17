"""CPU validation for the learnable per-channel q/k gains (``--qk-gain``).

Standalone (no pytest), CPU-only. Covers:

  1. off by default: the gain-free trunk carries no gain parameter, and its state-dict
     keys are unchanged;
  2. gains of 1 reproduce the gain-free model exactly;
  3. a uniform gain c on q and on k is the scale s·c² (the logit identity);
  4. gradients reach the gains, and the optimizer routes them to their own AdamW
     group, without weight decay;
  5. the probe sees the gained vectors (its margin moves with the gains);
  6. the flag survives the config's `asdict` round trip, so a checkpoint restores it.

Run::

    uv run python tests/test_qk_gain.py
"""
from __future__ import annotations

import sys
from dataclasses import asdict

import torch

from acuity.config import OptimizerConfig
from acuity.optimizer import GroupBuilder
from acuity.probe import probe_attention
from acuity.text.config import GPTConfig
from acuity.text.model import GPT


def _cfg(**kw):
    kw.setdefault("softmax_scale", 16.0)
    return GPTConfig(vocab_size=1024, seq_len=32, num_layers=2, dim_embd=64, dim_head=16, **kw)


def _pair(s_free=16.0):
    torch.manual_seed(0)
    free = GPT(_cfg(softmax_scale=s_free)).float()
    free.init_weights()
    torch.nn.init.normal_(free.blocks.attns.w_o, std=0.05)      # w_o starts at 0: make attention matter
    torch.nn.init.normal_(free.blocks.mlps.w_proj, std=0.05)
    torch.nn.init.normal_(free.lm_head.weight, std=0.05)
    gained = GPT(_cfg(qk_gain=True)).float()
    gained.init_weights()
    sd = {k: v for k, v in free.state_dict().items()}
    missing, unexpected = gained.load_state_dict(sd, strict=False)
    assert missing == ["blocks.attns.qk_gain"] and not unexpected, (missing, unexpected)
    return free, gained


def _ids():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 1024, (2, 32), generator=g)


def test_off_by_default():
    m = GPT(_cfg())
    assert m.blocks.attns.qk_gain is None
    assert not any("qk_gain" in k for k in m.state_dict()), "gain-free trunk grew a gain key"
    assert GPTConfig().qk_gain is False


def test_ones_reproduce_gain_free():
    free, gained = _pair()
    with torch.no_grad():
        a, b = free(_ids()), gained(_ids())
    assert torch.equal(a, b), (a - b).abs().max()


def test_uniform_gain_is_a_scale():
    c = 1.3
    free, gained = _pair(s_free=16.0 * c * c)
    with torch.no_grad():
        gained.blocks.attns.qk_gain.fill_(c)
        a, b = free(_ids()), gained(_ids())
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()


def test_grad_and_routing():
    _, gained = _pair()
    ids = _ids()
    loss = torch.nn.functional.cross_entropy(gained(ids)[:, :-1].reshape(-1, 1024), ids[:, 1:].reshape(-1))
    loss.backward()
    g = gained.blocks.attns.qk_gain.grad
    assert g is not None and g.abs().sum() > 0, "no gradient reached the gains"
    oc = OptimizerConfig()
    groups = gained.optim_param_spec(GroupBuilder(oc))
    mine = [x for x in groups if x.get("tag") == "qk_gain"]
    assert len(mine) == 1 and mine[0]["kind"] == "adamw", mine
    assert mine[0]["weight_decay"] == 0.0 and mine[0]["lr"] == oc.qk_gain_lr
    assert mine[0]["params"][0] is gained.blocks.attns.qk_gain
    n_free = len(GPT(_cfg()).optim_param_spec(GroupBuilder(oc)))
    assert len(groups) == n_free + 1, "the gains must add exactly one group"


def test_probe_sees_gains():
    _, gained = _pair()
    deltas = []
    for c in (1.0, 1.5):
        with torch.no_grad():
            gained.blocks.attns.qk_gain.fill_(1.0)
            gained.blocks.attns.qk_gain[:, 1].fill_(c)               # key gain only
            with probe_attention(causal=True) as sink:
                with sink.pass_():
                    gained(_ids())
            p = sink.aggregate()
        deltas.append(p["layers"][0]["delta_mean"])
    assert abs(deltas[1] / deltas[0] - 1.5) < 1e-3, deltas      # the gained gap scales with the key gain


def test_bf16_gain_cannot_move():
    """Why the trainer holds the gains in fp32: one AdamW-sized step of 0.003 on a bf16 gain of 1 is
    rounded away, on an fp32 gain it lands."""
    one = torch.ones(4)
    assert torch.equal((one.bfloat16() + 0.003).float(), one.float()), "bf16 took the step"
    assert torch.all((one.float() + 0.003) > 1.0)


def test_config_round_trip():
    c = _cfg(qk_gain=True)
    assert GPTConfig(**asdict(c)).qk_gain is True


def main() -> int:
    tests = [test_off_by_default, test_ones_reproduce_gain_free, test_uniform_gain_is_a_scale,
             test_grad_and_routing, test_probe_sees_gains, test_bf16_gain_cannot_move, test_config_round_trip]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"  FAIL {t.__name__}: {type(e).__name__}: {e}")
    print("PASS" if not failed else f"FAIL ({failed})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
