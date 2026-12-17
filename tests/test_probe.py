"""CPU validation for the attention probe (``src/acuity/probe.py``) and the
resolution ``ρ`` that ``scripts/eval.py --probe`` computes from it.

Standalone + dependency-light (no pytest): runs on CPU with a tiny GPT, needs no
GPU and no checkpoint. Checks:

  1. faithful weights: sharper ``s`` ⇒ lower attention entropy (monotone);
  2. statistic sanity: entropy/n_eff bounds, ``c₊ ≥ c₋`` (Δ ≥ 0), a bounded
     ``Δ/σ²``, the top-key mass in (0, 1], and ``soft_delta ≤ delta``;
  3. the soft margin: ``s·soft_delta = logit(p_top) + ln(n−1)`` on a hand-built
     row, and ``soft_delta → delta`` as ``s → 0``;
  4. aggregation: per-(layer, head) shapes line up across passes, the scale is
     recorded, and a per-head scale vector is resolved head by head;
  5. the shuffled-key null: off by default, leaves every other channel
     bit-identical, tracks ``delta`` on unstructured queries and is beaten by a
     planted match;
  6. ``ρ = mean_layers mean_heads(s·Δ) / ln(T−1)`` as eval computes it;
  7. training path untouched: outside a probe context the sink is ``None``;
  8. eval's ``--softmax-scale`` override: a model trained at one scale and
     evaluated at another gives the logits of the same weights built at that
     scale, the probe records the new scale, and a learned scale is refused.

Run::

    uv run python tests/test_probe.py
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

import torch

import acuity.probe as probe
from acuity.probe import probe_attention
from acuity.text.config import GPTConfig
from acuity.text.model import GPT

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tiny_model(s: float, num_layers: int = 3) -> GPT:
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=1024, seq_len=64, num_layers=num_layers,
                    dim_embd=64, dim_head=16, softmax_scale=s)
    m = GPT(cfg)
    m.init_weights()
    m.eval()
    return m


def _probe_once(model: GPT, ids: torch.Tensor, passes: int = 2, **kw) -> dict:
    with probe_attention(causal=True, min_distractors=8, **kw) as sink:
        for _ in range(passes):
            with sink.pass_():
                with torch.no_grad():
                    model(ids)
    return sink.aggregate()


def test_faithful_weights_monotone(ids):
    """Higher s ⇒ sharper softmax ⇒ lower entropy, at fixed (seeded) weights."""
    ents = []
    for s in (2.0, 8.0, 32.0):
        st = _probe_once(_tiny_model(s), ids)
        ents.append(st["layers"][0]["entropy_mean"])
    assert ents[0] > ents[1] > ents[2], f"entropy must fall as s rises, got {ents}"


def test_statistic_sanity(ids):
    st = _probe_once(_tiny_model(8.0), ids)
    assert st["num_layers"] == 3 and st["num_heads"] == 4, st
    ln_t = math.log(ids.shape[1])
    for li, L in enumerate(st["layers"]):
        assert 0.0 <= L["entropy_mean"] <= ln_t + 1e-3, (li, L["entropy_mean"])
        assert 1.0 <= L["n_eff_mean"] <= ids.shape[1] + 1e-3, (li, L["n_eff_mean"])
        assert L["delta_mean"] >= -1e-6, ("c+ < c-", li, L["delta_mean"])
        assert L["sigma_mean"] >= 0.0
        assert 0.0 < L["delta_over_sigma2_mean"] < 1e4, ("gap stat unbounded", li,
                                                         L["delta_over_sigma2_mean"])
        assert 0.0 < L["top1_mass_mean"] <= 1.0 + 1e-6, (li, L["top1_mass_mean"])
        for h, (sd, d) in enumerate(zip(L["soft_delta"], L["delta"])):
            assert sd <= d + 1e-5, (li, h, "soft margin exceeds the gap (Jensen)", sd, d)


def test_soft_margin_identity():
    """On one causal row with known cosines: s·Δ_soft = logit(p_top) + ln(n−1),
    and Δ_soft → Δ_QK as s → 0."""
    torch.manual_seed(2)
    T, D = 24, 8
    q = torch.nn.functional.normalize(torch.randn(2, T, 1, D), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(2, T, 1, D), dim=-1)

    def agg(s):
        with probe_attention(causal=True, min_distractors=8) as sink:
            with sink.pass_():
                probe.record(q, k, s, is_causal=True)
        return sink.aggregate()["layers"][0]

    s = 6.0
    L = agg(s)
    # the same quantity row by row, from the definition
    cos = torch.einsum("bid,bjd->bij", q[:, :, 0].double(), k[:, :, 0].double())
    vals = []
    for b in range(2):
        for i in range(T):
            n = i + 1
            if n - 1 < 8:
                continue
            row = cos[b, i, :n]
            p = torch.softmax(s * row, dim=0)
            p_top = p.max()
            vals.append((math.log(p_top / (1 - p_top)) + math.log(n - 1)) / s)
    want = sum(vals) / len(vals)
    assert abs(L["soft_delta_mean"] - want) < 1e-4, (L["soft_delta_mean"], want)
    small = agg(1e-2)
    assert abs(small["soft_delta_mean"] - small["delta_mean"]) < 2e-3, small


def test_aggregation_shapes(ids):
    st = _probe_once(_tiny_model(8.0), ids, passes=3)
    assert st["num_passes"] == 3
    for L in st["layers"]:
        for key in probe.KEYS:
            assert len(L[key]) == st["num_heads"], (key, len(L[key]))
            assert f"{key}_mean" in L, key
        assert abs(L["scale_mean"] - 8.0) < 1e-4, L["scale_mean"]  # scale recorded
    # a per-head scale vector is resolved head by head
    torch.manual_seed(3)
    qn = torch.nn.functional.normalize(torch.randn(2, 32, 4, 16), dim=-1)
    kn = torch.nn.functional.normalize(torch.randn(2, 32, 4, 16), dim=-1)
    s_vec = torch.tensor([4.0, 8.0, 16.0, 32.0])
    with probe_attention(causal=True, min_distractors=8) as sink:
        with sink.pass_():
            probe.record(qn, kn, s_vec, is_causal=True)
    L = sink.aggregate()["layers"][0]
    assert L["scale"] == [4.0, 8.0, 16.0, 32.0], L["scale"]


def test_geometry_null_is_off_by_default(ids):
    st = _probe_once(_tiny_model(8.0), ids)
    assert "delta_perm" not in st["layers"][0], "delta_perm must not appear with the flag off"


def test_geometry_null_leaves_every_existing_channel_bit_identical(ids):
    base = _probe_once(_tiny_model(8.0), ids)
    with_null = _probe_once(_tiny_model(8.0), ids, geometry_null=True)
    for li, (a, b) in enumerate(zip(base["layers"], with_null["layers"])):
        for k, v in a.items():
            assert k in b, f"layer {li}: {k} vanished"
            va, vb = torch.as_tensor(v), torch.as_tensor(b[k])
            assert torch.equal(va, vb), f"layer {li}: {k} moved {va} -> {vb}"
        assert b["delta_perm_mean"] > 0, "the null gap is a max-minus-mean, so positive"


def test_null_tracks_delta_on_unstructured_queries(ids):
    """With no genuine query-key pairing the measured gap is close to its own
    shuffled-key null: `delta` is then order statistics alone."""
    m = _tiny_model(8.0)
    with torch.no_grad():                       # destroy any learned QK structure
        m.blocks.attns.w_qkv.normal_(0.0, 0.02)
    st = _probe_once(m, ids, geometry_null=True)
    for li, L in enumerate(st["layers"]):
        d, dp = L["delta_mean"], L["delta_perm_mean"]
        assert abs(d - dp) / max(d, 1e-9) < 0.35, (
            f"layer {li}: unstructured delta {d:.4f} vs null {dp:.4f}")


def test_null_is_beaten_by_a_planted_match():
    """Positive control: when one key genuinely matches, delta must exceed the null."""
    torch.manual_seed(3)
    B, T, H, D = 2, 32, 2, 8
    q = torch.randn(B, T, H, D)
    k = q.clone()                               # plant an exact match on the diagonal
    q = q / q.norm(dim=-1, keepdim=True)
    k = k / k.norm(dim=-1, keepdim=True)
    with probe_attention(causal=True, min_distractors=8, geometry_null=True) as sink:
        with sink.pass_():
            probe.record(q, k, torch.full((H,), 4.0), is_causal=True)
    L = sink.aggregate()["layers"][0]
    assert L["delta_mean"] > L["delta_perm_mean"] + 0.2, (L["delta_mean"], L["delta_perm_mean"])


def test_resolution_as_eval_computes_it(ids):
    spec = importlib.util.spec_from_file_location("eval_script", os.path.join(REPO, "scripts", "eval.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    st = _probe_once(_tiny_model(16.0), ids)
    r = ev.resolution(st, seq_len=ids.shape[1])
    want_l = [sum(s * d for s, d in zip(L["scale"], L["delta"])) / len(L["delta"]) / math.log(ids.shape[1] - 1)
              for L in st["layers"]]
    assert len(r["rho_layers"]) == 3
    assert all(abs(a - b) < 1e-5 for a, b in zip(r["rho_layers"], want_l)), (r, want_l)
    assert abs(r["rho"] - sum(want_l) / 3) < 1e-5, r


def test_eval_scale_override(ids):
    """set_eval_scale: same weights, new scale; the probe sees it; a learned scale is refused."""
    spec = importlib.util.spec_from_file_location("eval_script", os.path.join(REPO, "scripts", "eval.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    trained, built = _tiny_model(16.0), _tiny_model(8.0)
    torch.manual_seed(2)                     # at init the output projection is zero: perturb it
    with torch.no_grad():
        for prm in trained.parameters():
            prm.add_(0.05 * torch.randn_like(prm))
    built.load_state_dict(trained.state_dict())
    with torch.no_grad():
        before = trained(ids)
        ev.set_eval_scale(trained, 8.0)
        after, want = trained(ids), built(ids)
    assert torch.equal(after, want), "override must equal the same weights built at the new scale"
    assert not torch.equal(before, after), "the override must change the forward"
    st = _probe_once(trained, ids, passes=1)
    assert all(sc == 8.0 for L in st["layers"] for sc in L["scale"]), st["layers"][0]["scale"]
    torch.manual_seed(0)
    learned = GPT(GPTConfig(vocab_size=1024, seq_len=64, num_layers=3, dim_embd=64, dim_head=16,
                            softmax_scale=16.0, learnable_scale="global"))
    try:
        ev.set_eval_scale(learned, 8.0)
    except SystemExit:
        pass
    else:
        raise AssertionError("a learned scale must be refused")


def test_training_path_untouched(ids):
    """Outside a probe context: sink is None, forward deterministic + finite."""
    m = _tiny_model(8.0)
    assert probe.current_sink() is None
    with torch.no_grad():
        out1 = m(ids)
        out2 = m(ids)
    assert probe.current_sink() is None, "sink must stay None outside the context"
    assert torch.equal(out1, out2) and torch.isfinite(out1).all()
    # and the context manager always restores the global, even on error
    try:
        with probe_attention(causal=True):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert probe.current_sink() is None, "context must restore the global on exception"


def main() -> int:
    torch.manual_seed(1)
    ids = torch.randint(0, 1024, (2, 64))
    tests = [
        (test_faithful_weights_monotone, True),
        (test_statistic_sanity, True),
        (test_soft_margin_identity, False),
        (test_aggregation_shapes, True),
        (test_geometry_null_is_off_by_default, True),
        (test_geometry_null_leaves_every_existing_channel_bit_identical, True),
        (test_null_tracks_delta_on_unstructured_queries, True),
        (test_null_is_beaten_by_a_planted_match, False),
        (test_resolution_as_eval_computes_it, True),
        (test_eval_scale_override, True),
        (test_training_path_untouched, True),
    ]
    failed = 0
    for t, needs_ids in tests:
        try:
            t(ids) if needs_ids else t()
            print(f"  PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} probe CPU checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
