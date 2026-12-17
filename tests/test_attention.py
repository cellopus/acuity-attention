"""CPU checks for the attention operator and the trunk around it.

  1. ``s = √D`` on L2-normed q, k equals RMS-normed q, k at SDPA's default
     ``1/√D`` scale (the baseline is the special case s = √D);
  2. the operator is invariant to the norms of q and k (only directions enter);
  3. a tensor scale (0-dim or per-head) equals the float path at the same value,
     and a per-head vector acts head by head;
  4. causality: changing a later token never moves an earlier logit;
  5. learnable scales (global / per-layer / per-head) start at the configured
     ``s``, receive gradients, and route to the ``softmax_scale`` optimizer group;
  6. checkpoint save → load round-trips config and weights (in a temporary
     directory, by pointing ``acuity.checkpoint.MODEL_DIR`` at it); with two
     ranks, rank 0 alone writes the weights and every rank its own optimizer
     state; the older single-file form still loads.

Run::

    uv run python tests/test_attention.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

from acuity.attention import acuity_attention
from acuity.config import OptimizerConfig
from acuity.optimizer import GroupBuilder
from acuity.text.config import GPTConfig
from acuity.text.model import GPT


def _qkv(B=2, T=16, H=4, D=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(B, T, H, D, generator=g) for _ in range(3)]


def _cfg(**kw):
    kw.setdefault("softmax_scale", 16.0)
    return GPTConfig(vocab_size=512, seq_len=32, num_layers=2, dim_embd=64, dim_head=16, **kw)


def test_sqrt_d_is_rms_qk():
    q, k, v = _qkv()
    D = q.shape[-1]
    out = acuity_attention(q, k, v, is_causal=True, softmax_scale=math.sqrt(D))
    qr, kr = F.rms_norm(q, (D,)), F.rms_norm(k, (D,))
    ref = F.scaled_dot_product_attention(qr.transpose(1, 2), kr.transpose(1, 2), v.transpose(1, 2),
                                         is_causal=True).transpose(1, 2)
    assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), (out - ref).abs().max()


def test_norm_invariance():
    q, k, v = _qkv()
    a = acuity_attention(q, k, v, is_causal=True, softmax_scale=16.0)
    b = acuity_attention(3.7 * q, 0.2 * k, v, is_causal=True, softmax_scale=16.0)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_tensor_scale_paths():
    q, k, v = _qkv()
    f = acuity_attention(q, k, v, is_causal=True, softmax_scale=12.0)
    t0 = acuity_attention(q, k, v, is_causal=True, softmax_scale=torch.tensor(12.0))
    th = acuity_attention(q, k, v, is_causal=True, softmax_scale=torch.full((4,), 12.0))
    assert torch.allclose(f, t0, atol=1e-5) and torch.allclose(f, th, atol=1e-5)
    s_vec = torch.tensor([4.0, 8.0, 16.0, 32.0])
    mixed = acuity_attention(q, k, v, is_causal=True, softmax_scale=s_vec)
    for h, s in enumerate(s_vec.tolist()):
        one = acuity_attention(q, k, v, is_causal=True, softmax_scale=s)
        assert torch.allclose(mixed[:, :, h], one[:, :, h], atol=1e-5), h


def test_causal():
    torch.manual_seed(0)
    m = GPT(_cfg())
    m.init_weights()
    torch.nn.init.normal_(m.blocks.attns.w_o, std=0.05)
    ids = torch.randint(0, 512, (1, 32))
    ids2 = ids.clone()
    ids2[0, 20] = (ids2[0, 20] + 1) % 512
    with torch.no_grad():
        a, b = m(ids), m(ids2)
    assert torch.equal(a[:, :20], b[:, :20]), "a later token moved an earlier logit"
    assert not torch.equal(a[:, 20:], b[:, 20:])


def test_learnable_scales():
    for mode, shape in (("global", ()), ("per_layer", (2,)), ("per_head", (2, 4))):
        torch.manual_seed(0)
        m = GPT(_cfg(learnable_scale=mode, softmax_scale=8.0))
        m.init_weights()
        torch.nn.init.normal_(m.blocks.attns.w_o, std=0.05)
        sp = m.scale_param
        assert tuple(sp.theta.shape) == shape, (mode, sp.theta.shape)
        assert torch.allclose(sp.value(), torch.full(shape, 8.0), atol=1e-4), (mode, sp.value())
        ids = torch.randint(0, 512, (2, 32))
        loss = F.cross_entropy(m(ids)[:, :-1].reshape(-1, 512), ids[:, 1:].reshape(-1))
        loss.backward()
        assert sp.theta.grad is not None and sp.theta.grad.abs().sum() > 0, mode
        groups = m.optim_param_spec(GroupBuilder(OptimizerConfig()))
        tagged = [g for g in groups if g.get("tag") == "softmax_scale"]
        assert len(tagged) == 1 and tagged[0]["params"][0] is sp.theta, mode


def test_checkpoint_round_trip():
    import acuity.checkpoint as ckpt
    with tempfile.TemporaryDirectory() as d:
        old = ckpt.MODEL_DIR
        ckpt.MODEL_DIR = d
        try:
            torch.manual_seed(0)
            m = GPT(_cfg(learnable_scale="per_head", qk_gain=True))
            m.init_weights()
            m.to(torch.bfloat16)                       # as the trainer holds it: bf16, θ and gains in fp32
            with torch.no_grad():
                theta = m.scale_param.theta.float()
                m.scale_param.theta.data = theta + 0.01 * torch.randn_like(theta)   # moves bf16 would round away
                m.blocks.attns.qk_gain.data = m.blocks.attns.qk_gain.float() + 0.001
            cdir = os.path.join(d, "base_checkpoints", "tiny")
            m.save("tiny", 3, optimizer_state={"rank": 1}, meta={"step": 3}, rank=1)
            assert sorted(os.listdir(cdir)) == ["optim_000003_rank1.pt"], os.listdir(cdir)
            m.save("tiny", 3, optimizer_state={"rank": 0}, meta={"step": 3}, rank=0)
            assert sorted(os.listdir(cdir)) == ["optim_000003_rank0.pt", "optim_000003_rank1.pt",
                                                "step_000003.json", "step_000003.pt"], os.listdir(cdir)
            assert GPT.latest_step("tiny") == 3
            r, opt, meta = GPT.load("tiny", None, "cpu")
            assert meta["step"] == 3 and r.config.learnable_scale == "per_head" and r.config.qk_gain
            assert opt == {"rank": 0} and GPT.load("tiny", 3, "cpu", rank=1)[1] == {"rank": 1}
            for (ka, va), (kb, vb) in zip(m.state_dict().items(), r.state_dict().items()):
                assert ka == kb and va.dtype == vb.dtype and torch.equal(va, vb), ka
            assert r.scale_param.theta.dtype == torch.float32      # the learned scale is not rounded to bf16
            assert torch.equal(r.scale_param.value(), m.scale_param.value())
            # the older single-file form: {"model", "optimizer"} in step_N.pt
            os.replace(os.path.join(cdir, "step_000003.json"), os.path.join(cdir, "step_000005.json"))
            torch.save({"model": m.state_dict(), "optimizer": {"single": True}}, os.path.join(cdir, "step_000005.pt"))
            assert GPT.load("tiny", None, "cpu")[1] == {"single": True}
        finally:
            ckpt.MODEL_DIR = old


def main() -> int:
    tests = [test_sqrt_d_is_rms_qk, test_norm_invariance, test_tensor_scale_paths, test_causal,
             test_learnable_scales, test_checkpoint_round_trip]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} attention CPU checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
