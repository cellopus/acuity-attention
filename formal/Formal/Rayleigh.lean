/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**The Rayleigh (resolution) criterion.** In the retrieval ensemble (one relevant key at
cosine gap `Δ > 0` over `B` deterministic distractors), the retrieval weight is
`p₊(s) = 1/(1 + B·exp(−sΔ))` and

    p₊(s) ≥ 1 − ε  ⟺  s ≥ s_ε := [ln B + ln((1−ε)/ε)] / Δ.

The half-mass **resolution threshold** is `s_½ = ln B / Δ`. For the last query of a causal
window of `T` tokens (`B = T − 1`) the half-mass condition reads `ρ = sΔ / ln(T−1) ≥ 1`,
with `ρ` the resolution. Numerical check: `scripts/verify_focus_theory.py`.
-/
import Mathlib

namespace Acuity.Rayleigh

open Real

/-- Retrieval weight: the softmax mass on the relevant key at gap `Δ`, against `B`
deterministic distractors — `p₊(s) = 1 / (1 + B·exp(−sΔ))`. -/
noncomputable def retrievalWeight (B Δ s : ℝ) : ℝ := 1 / (1 + B * exp (-(s * Δ)))

/-- **Rayleigh criterion.** The relevant key holds mass `≥ 1−ε` iff the
acuity clears the resolution threshold `s_ε = [ln B + ln((1−ε)/ε)]/Δ`. -/
theorem retrieval_iff_acuity {B Δ ε : ℝ} (s : ℝ) (hB : 0 < B) (hΔ : 0 < Δ)
    (hε0 : 0 < ε) (hε1 : ε < 1) :
    1 - ε ≤ retrievalWeight B Δ s ↔ (log B + log ((1 - ε) / ε)) / Δ ≤ s := by
  have h1ε : (0 : ℝ) < 1 - ε := by linarith
  have hEx : (0 : ℝ) < exp (-(s * Δ)) := exp_pos _
  have hden : (0 : ℝ) < 1 + B * exp (-(s * Δ)) := by positivity
  have hq : (0 : ℝ) < ε / ((1 - ε) * B) := by positivity
  have hlogeq : log (ε / ((1 - ε) * B)) = -(log B + log ((1 - ε) / ε)) := by
    rw [log_div (ne_of_gt hε0) (by positivity), log_mul (ne_of_gt h1ε) (ne_of_gt hB),
        log_div (ne_of_gt h1ε) (ne_of_gt hε0)]
    ring
  constructor
  · intro h
    rw [retrievalWeight, le_div_iff₀ hden] at h
    have hbe : exp (-(s * Δ)) ≤ ε / ((1 - ε) * B) := by
      rw [le_div_iff₀ (by positivity : (0:ℝ) < (1 - ε) * B)]
      nlinarith
    have hlog : -(s * Δ) ≤ log (ε / ((1 - ε) * B)) := (le_log_iff_exp_le hq).mpr hbe
    rw [hlogeq] at hlog
    rw [div_le_iff₀ hΔ]
    linarith
  · intro h
    rw [div_le_iff₀ hΔ] at h
    have hlog : -(s * Δ) ≤ log (ε / ((1 - ε) * B)) := by rw [hlogeq]; linarith
    have hbe : exp (-(s * Δ)) ≤ ε / ((1 - ε) * B) := (le_log_iff_exp_le hq).mp hlog
    rw [le_div_iff₀ (by positivity : (0:ℝ) < (1 - ε) * B)] at hbe
    rw [retrievalWeight, le_div_iff₀ hden]
    nlinarith

/-- **Half-mass (resolution) threshold.** At `ε = ½` the criterion
collapses to `s_½ = ln B / Δ`: the acuity at which the relevant key first wins half the
attention mass. (With `B = T − 1` this is `ρ = sΔ / ln(T−1) ≥ 1`.) -/
theorem half_mass_threshold {B Δ : ℝ} (s : ℝ) (hB : 0 < B) (hΔ : 0 < Δ) :
    1 / 2 ≤ retrievalWeight B Δ s ↔ log B / Δ ≤ s := by
  have h := retrieval_iff_acuity (B := B) (Δ := Δ) (ε := 1 / 2) s hB hΔ
    (by norm_num) (by norm_num)
  norm_num at h
  exact h

end Acuity.Rayleigh
