/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**The matched-filter optimum.** The proxy risk over `B` Gaussian-gap distractors is `R̄(s) = ln(1 + B·exp(φ(s)))` with
`φ(s) = −sΔ + ½s²σ²`. Then:

  (i)  `R̄` is minimized exactly (and uniquely) at `s̄* = Δ/σ²` (`argmin_le`,
       `argmin_unique`) — the minimizer does not mention `B`: **the argmin is T-free**
       (and D-free): the location of the optimum does not move with the context length;
  (ii) at `s = 0` (uniform attention) the proxy risk is `R̄(0) = ln(1 + B)` = `ln T`
       for `B = T−1` (`wall_at_zero`); the depth of the loss well (the loss as a function of `s` around its minimum),
       `R̄(0) − R̄(s̄*)`, is exactly
       `ln(1+B) − ln(1 + B·e^{−Δ²/2σ²})` (`depth_eq`), and in the resolved regime
       (`B·e^{−Δ²/2σ²} ≤ η`) the depth is at least `ln(1+B) − ln(1+η)`
       (`depth_ge_resolved`): the depth does grow, as `ln T`.

No calculus is needed: `φ` is a quadratic minimized by completing the square
(`phi_sub_argmin`), and `x ↦ ln(1 + B·eˣ)` is (strictly) increasing. These are theorems
OF THE PROXY MODEL; the point estimate `Δ/σ²` is not claimed to equal a trained model's
optimum. Numerical check: `scripts/verify_focus_theory.py`.
-/
import Mathlib

namespace Acuity.MatchedFilter

open Real

/-- Exponent of the proxy risk: `φ(s) = −sΔ + ½s²σ²` (log of the expected distractor
mass ratio, from the Gaussian MGF). -/
noncomputable def phi (Δ σ s : ℝ) : ℝ := -(s * Δ) + s ^ 2 * σ ^ 2 / 2

/-- Proxy risk `R̄(s) = ln(1 + B·exp(φ(s)))`, `B = T−1` distractors (motivated as a
bound on the retrieval loss of `Rayleigh.lean` with Gaussian distractor gaps, by Jensen and the
Gaussian moment-generating function; that step is not formalized here). -/
noncomputable def proxyRisk (B Δ σ s : ℝ) : ℝ := log (1 + B * exp (phi Δ σ s))

/-- Completing the square: `φ(s) − φ(Δ/σ²) = ½σ²(s − Δ/σ²)²`. -/
lemma phi_sub_argmin {σ : ℝ} (hσ : σ ≠ 0) (Δ s : ℝ) :
    phi Δ σ s - phi Δ σ (Δ / σ ^ 2) = σ ^ 2 * (s - Δ / σ ^ 2) ^ 2 / 2 := by
  unfold phi
  field_simp
  ring

/-- The minimum exponent: `φ(Δ/σ²) = −Δ²/(2σ²)`, minus half the square of the signal-to-noise ratio `Δ/σ`. -/
lemma phi_argmin_eq {σ : ℝ} (hσ : σ ≠ 0) (Δ : ℝ) :
    phi Δ σ (Δ / σ ^ 2) = -(Δ ^ 2 / (2 * σ ^ 2)) := by
  unfold phi
  field_simp
  ring

/-- The proxy risk is monotone in the exponent. -/
lemma proxyRisk_le_of_phi_le {B Δ σ : ℝ} (hB : 0 < B) {s₁ s₂ : ℝ}
    (h : phi Δ σ s₁ ≤ phi Δ σ s₂) :
    proxyRisk B Δ σ s₁ ≤ proxyRisk B Δ σ s₂ := by
  have he := exp_le_exp.mpr h
  have h' : 1 + B * exp (phi Δ σ s₁) ≤ 1 + B * exp (phi Δ σ s₂) := by nlinarith
  exact log_le_log (by positivity) h'

/-- **(i) T-free argmin.** `s̄* = Δ/σ²` minimizes the proxy risk. The
minimizer does not mention `B = T−1` (nor `D`): the argmin is context-length-free while
the depth of the loss well (below) is not. -/
theorem argmin_le {B Δ σ : ℝ} (hB : 0 < B) (hσ : σ ≠ 0) (s : ℝ) :
    proxyRisk B Δ σ (Δ / σ ^ 2) ≤ proxyRisk B Δ σ s := by
  apply proxyRisk_le_of_phi_le hB
  have hq : 0 ≤ σ ^ 2 * (s - Δ / σ ^ 2) ^ 2 / 2 := by positivity
  have := phi_sub_argmin hσ Δ s
  linarith

/-- **(i) Uniqueness.** Away from `Δ/σ²` the proxy risk is strictly larger:
the argmin is exact. -/
theorem argmin_unique {B Δ σ : ℝ} (hB : 0 < B) (hσ : σ ≠ 0) {s : ℝ}
    (hs : s ≠ Δ / σ ^ 2) :
    proxyRisk B Δ σ (Δ / σ ^ 2) < proxyRisk B Δ σ s := by
  have hq : 0 < σ ^ 2 * (s - Δ / σ ^ 2) ^ 2 / 2 := by
    have h2 : s - Δ / σ ^ 2 ≠ 0 := sub_ne_zero.mpr hs
    positivity
  have hphi : phi Δ σ (Δ / σ ^ 2) < phi Δ σ s := by
    have := phi_sub_argmin hσ Δ s
    linarith
  have he := exp_lt_exp.mpr hphi
  have h' : 1 + B * exp (phi Δ σ (Δ / σ ^ 2)) < 1 + B * exp (phi Δ σ s) := by nlinarith
  exact log_lt_log (by positivity) h'

/-- **(ii) The loss at `s = 0`.** At `s = 0` (uniform attention, no retrieval) the proxy risk is
`ln(1 + B)` — with `B = T−1` distractors, exactly `ln T`. -/
theorem wall_at_zero (B Δ σ : ℝ) : proxyRisk B Δ σ 0 = log (1 + B) := by
  simp [proxyRisk, phi]

/-- **(ii) Exact depth of the loss well.**
`R̄(0) − R̄(s̄*) = ln(1+B) − ln(1 + B·e^{−Δ²/2σ²})`. -/
theorem depth_eq {σ : ℝ} (hσ : σ ≠ 0) (B Δ : ℝ) :
    proxyRisk B Δ σ 0 - proxyRisk B Δ σ (Δ / σ ^ 2)
      = log (1 + B) - log (1 + B * exp (-(Δ ^ 2 / (2 * σ ^ 2)))) := by
  rw [wall_at_zero, proxyRisk, phi_argmin_eq hσ]

/-- **(ii) Resolved regime.** If the residual distractor mass at the optimum
is `≤ η` (`B·e^{−Δ²/2σ²} ≤ η` — "the gap resolves the distractors"), the depth `R̄(0) − R̄(s̄*)` is at least
`ln(1+B) − ln(1+η)`: with `B = T−1` and `η` fixed, the loss at `s = 0` above the minimum
grows as `ln T` while the argmin (above) does not move. -/
theorem depth_ge_resolved {B Δ σ η : ℝ} (hB : 0 < B) (hσ : σ ≠ 0)
    (hres : B * exp (-(Δ ^ 2 / (2 * σ ^ 2))) ≤ η) :
    log (1 + B) - log (1 + η) ≤ proxyRisk B Δ σ 0 - proxyRisk B Δ σ (Δ / σ ^ 2) := by
  rw [depth_eq hσ]
  have h0 : (0 : ℝ) < 1 + B * exp (-(Δ ^ 2 / (2 * σ ^ 2))) := by positivity
  have hlog : log (1 + B * exp (-(Δ ^ 2 / (2 * σ ^ 2)))) ≤ log (1 + η) :=
    log_le_log h0 (by linarith)
  linarith

end Acuity.MatchedFilter
