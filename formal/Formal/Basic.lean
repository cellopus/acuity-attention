/-!
# Acuity Attention — formal verification (Lean 4 + Mathlib)

Machine-checked proofs of the analytic results behind the method. Root
aggregator is `Formal.lean`; each result lives in its own file:

  * `BaselineEquiv.lean` — RMS-QK at the canonical `1/√D` scaling is exactly
    acuity attention at `s = √D`.
  * `Rayleigh.lean`      — the resolution criterion
    `p₊ ≥ 1−ε ↔ s ≥ [ln B + ln((1−ε)/ε)]/Δ`, and the half-mass threshold
    `s_½ = ln B / Δ`.
  * `Compromise.lean`    — a shared scale against per-unit quadratic losses:
    the loss decomposes as `L(s) = L(ŝ) + ½(Σw)(s−ŝ)²` about the
    curvature-weighted mean `ŝ`; the freedom-gain identity; zero-curvature
    units cannot move the optimum; the mis-set penalty.
  * `Focus.lean`         — `1 ≤ n_eff ≤ card` for any attention row, where the
    *focus* `n_eff = exp(H)` is the effective number of attended keys.
  * `MatchedFilter.lean` — the proxy-risk argmin is exactly `Δ/σ²` (independent
    of the context length); at `s = 0` the proxy risk is `ln(1+B)`, and once
    the gap resolves the distractors the depth of the loss well (the loss as a function of `s` around its minimum)
    is at least `ln(1+B) − ln(1+η)`.
  * `Thermometer.lean`   — `dH/ds = −s·Var_p(c)` and `d⟨c⟩/ds = Var_p(c)` via
    genuine `HasDerivAt`; `Var_p(c) > 0` for non-degenerate ensembles; entropy
    and focus strictly decreasing on `[0, ∞)` with `n_eff(0) = T` and
    `n_eff(s) → m` (the max multiplicity) as `s → ∞`; surjectivity by the IVT,
    packaged as `existsUnique_focus_eq` — the full bijection `[0,∞) → (m, T]`;
    the Taylor coefficients `H′(0) = 0`, `H″(0) = −Var_u(c)`; plus `entropy_eq`
    (`H = Σ negMulLog pᵢ`, tying the cumulant form to `Focus.lean`).
  * `IsotropicNull.lean` — any coordinate-exchangeable, sign-symmetric law on the
    sphere has `E[xᵢ] = 0`, `E[xᵢ²] = 1/D`; the concrete witness `sphereInit`
    (the L2-normalized Gaussian init) has `Var(c) = 1/D` exactly.
  * `PoincareBorel.lean` — on the infinite Gaussian coupling
    `⊗_ℕ gaussianReal 0 1`, the standardized cosine `ω 0/√(D⁻¹Σ_{j<D}ω j²)`
    converges a.s. to the exactly `N(0,1)`-distributed coordinate `ω 0`, so
    `√D·c → N(0,1)`.

One topic per file, **no `sorry`, no `axiom`** — check with
`#print axioms <declaration>` (every result depends only on `propext` / `Classical.choice` /
`Quot.sound`). Numerical checks of the same results live in
`scripts/verify_focus_theory.py`.
-/
