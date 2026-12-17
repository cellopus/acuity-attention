"""Numerical checks of the results proved in ``formal/``.

Self-contained NumPy (no torch, no acuity import): each proved result gets a
numerical check printing OK. Exits non-zero on any failure; prints QED when all
pass.

    uv run python -m scripts.verify_focus_theory

Covers, by Lean file:
  BaselineEquiv  RMS-QK at 1/√D equals the acuity logit at s = √D;
  IsotropicNull  an isotropic unit direction has E[cos] = 0, Var(cos) = 1/D;
  Thermometer    n_eff = exp(H), the effective number of attended keys, is
                 strictly decreasing in s, dH/ds = −s·Var_p(c), the
                 endpoints n_eff(0) = T and n_eff(∞) → 1, the second-order
                 expansion at s = 0;
  Focus          1 ≤ n_eff ≤ T;
  Rayleigh       p₊(s_ε) = 1 − ε and the half-mass threshold s_½ = ln B / Δ;
  MatchedFilter  the proxy risk's minimiser Δ/σ² does not depend on T, and the
                 depth of the minimum below s = 0 grows as ln T;
  Compromise     the curvature-weighted mean is the shared optimum, the freedom
                 gain, zero-curvature units drop out.
PoincareBorel (√D·cos tends to a standard normal) is a limit theorem with no
finite numerical check here.
"""

from __future__ import annotations

import sys

import numpy as np

rng = np.random.default_rng(0)
FAILURES = []


def check(name, cond, detail=""):
    tag = "OK  " if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  — {detail}" if detail else ""))
    if not cond:
        FAILURES.append(name)


def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def n_eff(c, s):
    return float(np.exp(entropy(softmax(s * c))))


# ---------------------------------------------------------------- BaselineEquiv
def baseline_equiv():
    for D in (32, 128, 256):
        q = rng.standard_normal(D)
        k = rng.standard_normal(D)
        rmsn = lambda x: x / np.sqrt(np.mean(x * x))
        lhs = float(rmsn(q) @ rmsn(k) / np.sqrt(D))
        rhs = float(np.sqrt(D) * (q / np.linalg.norm(q)) @ (k / np.linalg.norm(k)))
        check(f"BaselineEquiv  RMS-QK@1/√D ≡ s=√D (D={D})", abs(lhs - rhs) < 1e-9,
              f"|Δ|={abs(lhs-rhs):.1e}")


# ---------------------------------------------------------------- IsotropicNull
def isotropic_null():
    N = 400_000
    for D in (8, 32, 128, 512):
        x = rng.standard_normal((N, D))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        cos = x[:, 0]  # cos against fixed e1 — same law as random k̂
        check(f"IsotropicNull  E[cos]=0, Var(cos)=1/D (D={D})",
              abs(cos.mean()) < 5e-3 and abs(cos.var() * D - 1.0) < 2e-2,
              f"mean={cos.mean():+.4f}, D·Var={D*cos.var():.4f}")


# ---------------------------------------------------------------- Thermometer + Focus
def thermometer():
    T = 512
    c = np.clip(rng.normal(0.1, 0.12, T), -1, 1)
    grid = np.linspace(0.0, 200.0, 4001)
    ne = np.array([n_eff(c, s) for s in grid])
    check("Thermometer  n_eff strictly decreasing on s>0", bool(np.all(np.diff(ne) < 0)),
          f"max diff={np.diff(ne).max():.2e}")
    # dH/ds = −s·Var_p(c) against central finite differences
    s0, h = 12.0, 1e-5
    dH = (entropy(softmax((s0 + h) * c)) - entropy(softmax((s0 - h) * c))) / (2 * h)
    p = softmax(s0 * c)
    var = float((p * c**2).sum() - (p * c).sum() ** 2)
    check("Thermometer  dH/ds = −s·Var_p(c)", abs(dH + s0 * var) < 1e-6,
          f"fd={dH:+.6f} vs −sVar={-s0*var:+.6f}")
    # the s→∞ limit needs s ≫ 1/(top-2 cosine gap); evaluate far out directly
    ne_inf = n_eff(c, 5e4)
    check("Thermometer  endpoints: n_eff(0)=T, n_eff(∞)→1 (one top key)",
          abs(ne[0] - T) < 1e-9 and ne_inf < 1.01,
          f"n_eff(0)={ne[0]:.1f}, n_eff(5e4)={ne_inf:.4f}")
    # H = ln T − ½s²Var_u + O(s³), Var_u the variance of c under uniform weights:
    # halving s shrinks the error ~8×
    Vu = float(c.var())
    err = lambda s: abs(entropy(softmax(s * c)) - (np.log(T) - 0.5 * s**2 * Vu))
    r = err(0.2) / err(0.1)
    check("Thermometer  expansion at s=0 is 2nd order (error ~ s³)", 6.0 < r < 10.0,
          f"err(0.2)/err(0.1)={r:.2f} (cubic ⇒ ~8)")
    check("Focus  1 ≤ n_eff ≤ T for a random row over the s grid",
          bool(np.all(ne >= 1.0 - 1e-12) and np.all(ne <= T + 1e-9)))


# ---------------------------------------------------------------- Rayleigh
def rayleigh():
    # Δ = 0.486: the top-key cosine gap of the trained text model (D = 128), read at
    # s = 16, so s_½ ≈ 16 restates that optimum rather than predicting it
    T, delta = 2048, 0.486
    c = np.zeros(T)
    c[0] = delta  # relevant key gap Δ over deterministic distractors
    for eps in (0.5, 0.1, 0.01):
        s_eps = (np.log(T - 1) + np.log((1 - eps) / eps)) / delta
        p_plus = softmax(s_eps * c)[0]
        check(f"Rayleigh  p₊(s_ε)=1−ε (ε={eps})", abs(p_plus - (1 - eps)) < 1e-9,
              f"s_ε={s_eps:.2f}, p₊={p_plus:.6f}")
    s_half = np.log(T - 1) / delta
    print(f"       half-mass threshold: T=2048, Δ=0.486 ⇒ s_½ = ln(T−1)/Δ = {s_half:.1f}")


# ---------------------------------------------------------------- MatchedFilter
def matched_filter():
    # ln T depth law requires the resolved regime (T−1)·e^{−Δ²/2σ²} ≪ 1
    delta, sigma = 0.5, 0.10
    s_star = delta / sigma**2
    grid = np.linspace(0.5, 90, 20000)

    def Rbar(s, T):
        return np.log1p((T - 1) * np.exp(-s * delta + 0.5 * s**2 * sigma**2))

    argmins = {T: grid[np.argmin(Rbar(grid, T))] for T in (256, 1024, 4096)}
    check("MatchedFilter  argmin = Δ/σ², T-free",
          all(abs(a - s_star) < 0.05 for a in argmins.values()),
          f"Δ/σ²={s_star:.2f}, argmins={ {T: round(a,2) for T,a in argmins.items()} }")
    depth = {T: Rbar(0, T) - Rbar(s_star, T) for T in (256, 1024, 4096)}
    g1 = depth[1024] - depth[256]
    g2 = depth[4096] - depth[1024]
    check("MatchedFilter  depth of the minimum grows ≈ ln T (+ln 4 per 4× T)",
          abs(g1 - np.log(4)) < 0.05 and abs(g2 - np.log(4)) < 0.05,
          f"Δdepth={g1:.3f},{g2:.3f} vs ln4={np.log(4):.3f}")


# ---------------------------------------------------------------- Compromise
def compromise():
    U = 12
    w = rng.uniform(0.1, 3.0, U)
    s_loc = rng.uniform(3, 18, U)
    L = lambda s: 0.5 * np.sum(w * (s - s_loc) ** 2)
    grid = np.linspace(0, 30, 300001)
    s_glob = grid[np.argmin([L(s) for s in grid])]
    s_pred = float(np.sum(w * s_loc) / np.sum(w))
    check("Compromise  global argmin = curvature-weighted mean",
          abs(s_glob - s_pred) < 1e-3, f"num={s_glob:.4f} vs Σws*/Σw={s_pred:.4f}")
    gain = L(s_pred) - 0.0
    var_w = float(np.sum(w * (s_loc - s_pred) ** 2) / np.sum(w))
    check("Compromise  freedom gain = ½(Σw)·Var_w(s*_u)",
          abs(gain - 0.5 * np.sum(w) * var_w) < 1e-9)
    # a zero-curvature unit (w=0) cannot move the optimum
    w0 = w.copy()
    w0[0] = 0.0
    for shift in (-100.0, +100.0):
        s_shift = s_loc.copy()
        s_shift[0] += shift
        moved = float(np.sum(w0 * s_shift) / np.sum(w0))
        base = float(np.sum(w0 * s_loc) / np.sum(w0))
        check(f"Compromise  zero-curvature unit can't move s*_glob (shift {shift:+.0f})",
              abs(moved - base) < 1e-12)
    # units at zero curvature drop out; if every curved unit sits at one value,
    # the shared optimum is that value however many flat units are mixed in
    s_common = 16.0
    w_curved = rng.uniform(0.3, 3.0, 5)
    c_curved = np.full(5, s_common)
    for n_flat in (1, 10, 100):
        w = np.concatenate([w_curved, np.zeros(n_flat)])
        c = np.concatenate([c_curved, rng.uniform(2, 30, n_flat)])  # any flat-unit optima
        s_glob = float(np.sum(w * c) / np.sum(w))
        check(f"Compromise  flat units drop out: ŝ = {s_common:g} with {n_flat} flat unit(s)",
              abs(s_glob - s_common) < 1e-12, f"ŝ={s_glob:.6f}")


if __name__ == "__main__":
    baseline_equiv()
    isotropic_null()
    thermometer()
    rayleigh()
    matched_filter()
    compromise()
    print()
    if FAILURES:
        print(f"FAILED: {len(FAILURES)} check(s): {FAILURES}")
        sys.exit(1)
    print("QED — all numerical checks pass.")
