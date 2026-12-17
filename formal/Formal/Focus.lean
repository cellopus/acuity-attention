/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**Focus bounds.** For any attention row `p` over `T` keys, the focus
`n_eff = exp(H(p))` (the effective number of attended keys) satisfies `1 ≤ n_eff ≤ T` — for ANY scores, any acuity, and
independently of how the row was produced.

The upper half is the standard max-entropy (Gibbs) bound; the statement is
model-independent. The lower half (`H ≥ 0`, hence `n_eff ≥ 1`): each `negMulLog pᵢ ≥ 0`
since `0 ≤ pᵢ ≤ 1`.
-/
import Mathlib

namespace Acuity.Focus

/-- **Focus bounds, upper half (max-entropy bound).** A
probability row over a finite index set has entropy `∑ negMulLog (p i) ≤ log card`.
Proof: Gibbs, via `Real.negMulLog_le_one_sub_self` at `card · pᵢ` — no Jensen, robust to
zeros. -/
theorem entropy_le_log_card {ι : Type*} [Fintype ι] [Nonempty ι]
    (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    ∑ i, Real.negMulLog (p i) ≤ Real.log (Fintype.card ι) := by
  have hcard : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have key : ∑ i, Real.negMulLog ((Fintype.card ι : ℝ) * p i)
      ≤ ∑ i, (1 - (Fintype.card ι : ℝ) * p i) :=
    Finset.sum_le_sum fun i _ => Real.negMulLog_le_one_sub_self (mul_nonneg (by positivity) (hp i))
  have hL : ∑ i, Real.negMulLog ((Fintype.card ι : ℝ) * p i)
      = Real.negMulLog (Fintype.card ι) + (Fintype.card ι : ℝ) * ∑ i, Real.negMulLog (p i) := by
    rw [Finset.sum_congr rfl fun i _ => Real.negMulLog_mul (Fintype.card ι : ℝ) (p i),
        Finset.sum_add_distrib, ← Finset.sum_mul, hsum, one_mul, ← Finset.mul_sum]
  have hR : ∑ i, (1 - (Fintype.card ι : ℝ) * p i) = 0 := by
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hsum, mul_one, Finset.sum_const,
        Finset.card_univ, nsmul_eq_mul, mul_one, sub_self]
  rw [hL, hR] at key
  have hlog : Real.negMulLog (Fintype.card ι : ℝ)
      = -((Fintype.card ι : ℝ) * Real.log (Fintype.card ι)) := by
    simp only [Real.negMulLog_eq_neg]
  rw [hlog] at key
  have h2 : (Fintype.card ι : ℝ) * ∑ i, Real.negMulLog (p i)
      ≤ (Fintype.card ι : ℝ) * Real.log (Fintype.card ι) := by linarith
  exact le_of_mul_le_mul_left h2 hcard

/-- **Focus bounds, lower half.** A probability row has nonnegative entropy: every `pᵢ ∈ [0,1]`,
so every `negMulLog pᵢ ≥ 0`. -/
theorem entropy_nonneg {ι : Type*} [Fintype ι]
    (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    0 ≤ ∑ i, Real.negMulLog (p i) := by
  refine Finset.sum_nonneg fun i _ => Real.negMulLog_nonneg (hp i) ?_
  calc p i ≤ ∑ j, p j := Finset.single_le_sum (fun j _ => hp j) (Finset.mem_univ i)
    _ = 1 := hsum

/-- **Focus bounds.** For any attention row over `T = card ι` keys, the focus
`n_eff = exp(entropy)` satisfies `1 ≤ n_eff ≤ T` — for any scores, any scale `s`, and any number of
keys `T`. -/
theorem focus_bounds {ι : Type*} [Fintype ι] [Nonempty ι]
    (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (hsum : ∑ i, p i = 1) :
    1 ≤ Real.exp (∑ i, Real.negMulLog (p i)) ∧
      Real.exp (∑ i, Real.negMulLog (p i)) ≤ Fintype.card ι := by
  have hcard : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  constructor
  · calc (1 : ℝ) = Real.exp 0 := Real.exp_zero.symm
      _ ≤ Real.exp (∑ i, Real.negMulLog (p i)) :=
          Real.exp_le_exp.mpr (entropy_nonneg p hp hsum)
  · calc Real.exp (∑ i, Real.negMulLog (p i))
        ≤ Real.exp (Real.log (Fintype.card ι)) :=
          Real.exp_le_exp.mpr (entropy_le_log_card p hp hsum)
      _ = Fintype.card ι := Real.exp_log hcard

end Acuity.Focus
