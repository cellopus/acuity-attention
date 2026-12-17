/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**Baseline equivalence** — the RMS-QK baseline is a special case of the method. With
`rmsnorm(x) = x / √(meanᵢ xᵢ²) = √D · x̂`, the RMS-QK logit at the canonical `1/√D`
scaling equals the acuity logit at `s = √D`, exactly, for every input:

    ⟪rmsnorm q, rmsnorm k⟫ / √D = √D · ⟪q̂, k̂⟫.

So in any sweep over `s`, the RMS-QK baseline (RMSNorm on queries and keys, no gains,
scale `1/√D`) IS the point `s = √D`: "beats RMS-QK" and "the optimum is not at √D" are
the same statement, and every QK-normalized recipe without gains uses this one scale. Numerical check:
`scripts/verify_focus_theory.py`.
-/
import Mathlib

namespace Acuity.BaselineEquiv

open scoped RealInnerProductSpace

variable {D : ℕ}

/-- Root-mean-square of the coordinates, `rms x = √((Σᵢ xᵢ²)/D)`. -/
noncomputable def rms (x : EuclideanSpace ℝ (Fin D)) : ℝ :=
  Real.sqrt ((∑ i, x i ^ 2) / D)

/-- RMSNorm: divide each coordinate by the RMS. -/
noncomputable def rmsnorm (x : EuclideanSpace ℝ (Fin D)) : EuclideanSpace ℝ (Fin D) :=
  (rms x)⁻¹ • x

/-- The L2 unit vector `x̂ = x / ‖x‖` (the acuity prepass, `acuity.attention.l2norm`). -/
noncomputable def l2norm (x : EuclideanSpace ℝ (Fin D)) : EuclideanSpace ℝ (Fin D) :=
  ‖x‖⁻¹ • x

/-- `rms x = ‖x‖ / √D`: the RMS is the L2 norm re-measured per coordinate. -/
lemma rms_eq_norm_div_sqrt (x : EuclideanSpace ℝ (Fin D)) :
    rms x = ‖x‖ / Real.sqrt D := by
  have hsq : (∑ i, x i ^ 2) = ‖x‖ ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    exact Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
  rw [rms, hsq, Real.sqrt_div (sq_nonneg _) _, Real.sqrt_sq (norm_nonneg x)]

/-- **Baseline equivalence.** RMS-QK at the canonical `1/√D` scaling is exactly
acuity attention at `s = √D`: the two logits agree for every query/key pair. The baseline is
the single point `s = √D` of a sweep over the scale. -/
theorem rmsqk_eq_acuity_at_sqrtD (hD : 0 < D) (q k : EuclideanSpace ℝ (Fin D))
    (hq : q ≠ 0) (hk : k ≠ 0) :
    ⟪rmsnorm q, rmsnorm k⟫ / Real.sqrt D = Real.sqrt D * ⟪l2norm q, l2norm k⟫ := by
  have hsD : (0 : ℝ) < Real.sqrt D := Real.sqrt_pos.mpr (by exact_mod_cast hD)
  have hqn : ‖q‖ ≠ 0 := norm_ne_zero_iff.mpr hq
  have hkn : ‖k‖ ≠ 0 := norm_ne_zero_iff.mpr hk
  unfold rmsnorm l2norm
  rw [real_inner_smul_left, real_inner_smul_right, real_inner_smul_left, real_inner_smul_right,
      rms_eq_norm_div_sqrt, rms_eq_norm_div_sqrt]
  field_simp

end Acuity.BaselineEquiv
