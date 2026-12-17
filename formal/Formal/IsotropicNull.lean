/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**The isotropic null ("√D is the right answer to the wrong prior").** For an
isotropically distributed unit query direction, the cosine against any fixed key has `E[c] = 0` and `Var(c) = E[c²] = 1/D` exactly — so any rule
targeting a fixed distributional functional of the logit row selects `s ∝ √D` under
this prior.

Formalized in two layers:

  * **The symmetry core** (`mean_zero_of_symmetric`, `sq_moment_of_symmetric`): for ANY
    probability law on `ℝ^D` that (a) lives on the unit sphere a.e. (`Σ xⱼ² = 1`),
    (b) is invariant under coordinate permutations, and (c) is invariant under global
    negation, every coordinate has mean `0` and second moment `1/D`. This is the
    argument "condition on `k̂`, rotate so `k̂ = e₁`; exchangeable coordinates summing
    to 1" — the cosine against a fixed key IS a coordinate in the
    rotated frame, and the uniform sphere measure satisfies (a)–(c) a fortiori (it is
    invariant under all of `O(D)`).
  * **A concrete witness** (`sphereInit`): the L2-normalized standard-Gaussian vector —
    literally the acuity prepass `q̂ = q/‖q‖` applied to a Gaussian-initialized query.
    We prove the pushforward of `⊗_D gaussianReal 0 1` under normalization satisfies
    (a)–(c), hence `sphereInit_mean_zero` / `sphereInit_sq_moment` /
    `sphereInit_variance` (`Var = 1/D`, the paper's headline form). This is the
    reading that matters for training: **at random init, `E[cos²] = 1/D` exactly**;
    trained models need not stay there.

The CLT refinement `√D·c → N(0,1)` (Poincaré–Borel) is formalized in
`PoincareBorel.lean` (a.s.-coupling form); numerical check:
`scripts/verify_focus_theory.py` (Monte-Carlo). No `sorry`, no `axiom`.
-/
import Mathlib

namespace Acuity.IsotropicNull

open MeasureTheory ProbabilityTheory

variable {D : ℕ}

/-! ### The symmetry core -/

/-- **Mean (symmetry core).** A negation-symmetric probability law on the
unit sphere has mean-zero coordinates. -/
theorem mean_zero_of_symmetric (μ : Measure (Fin D → ℝ)) [IsProbabilityMeasure μ]
    (hsphere : ∀ᵐ x ∂μ, ∑ j, x j ^ 2 = 1)
    (hneg : μ.map (fun x => -x) = μ) (i : Fin D) :
    ∫ x, x i ∂μ = 0 := by
  have meas : Measurable fun x : Fin D → ℝ => x i := measurable_pi_apply i
  have hbd : ∀ᵐ x ∂μ, ‖x i‖ ≤ 1 := by
    filter_upwards [hsphere] with x hx
    have h1 : x i ^ 2 ≤ ∑ k, x k ^ 2 :=
      Finset.single_le_sum (f := fun k => x k ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
    rw [hx] at h1
    rw [Real.norm_eq_abs]
    exact (sq_le_one_iff_abs_le_one _).mp h1
  have hint : Integrable (fun x => x i) μ :=
    Integrable.mono' (integrable_const 1) meas.aestronglyMeasurable hbd
  have hnegm : Measurable fun x : Fin D → ℝ => -x :=
    measurable_pi_lambda _ fun a => (measurable_pi_apply a).neg
  have h1 : ∫ x, x i ∂(μ.map fun x => -x) = ∫ x, (-x) i ∂μ :=
    integral_map hnegm.aemeasurable meas.aestronglyMeasurable
  rw [hneg] at h1
  have h2 : ∫ x, (-x) i ∂μ = -∫ x, x i ∂μ := by
    simp_rw [Pi.neg_apply]
    exact integral_neg _
  rw [h2] at h1
  linarith

/-- **Second moment (symmetry core).** A coordinate-exchangeable probability
law on the unit sphere has `E[xᵢ²] = 1/D`: the `D` equal second moments must sum to the
sphere constraint `Σ xⱼ² = 1`. -/
theorem sq_moment_of_symmetric (μ : Measure (Fin D → ℝ)) [IsProbabilityMeasure μ]
    (hsphere : ∀ᵐ x ∂μ, ∑ j, x j ^ 2 = 1)
    (hperm : ∀ σ : Equiv.Perm (Fin D), μ.map (fun x => x ∘ σ) = μ) (i : Fin D) :
    ∫ x, x i ^ 2 ∂μ = 1 / D := by
  have meas : ∀ j : Fin D, Measurable fun x : Fin D → ℝ => x j ^ 2 := fun j =>
    (measurable_pi_apply j).pow_const 2
  have hbd : ∀ j : Fin D, ∀ᵐ x ∂μ, ‖x j ^ 2‖ ≤ 1 := by
    intro j
    filter_upwards [hsphere] with x hx
    have h1 : x j ^ 2 ≤ ∑ k, x k ^ 2 :=
      Finset.single_le_sum (f := fun k => x k ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ j)
    rw [hx] at h1
    rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
    exact h1
  have hint : ∀ j : Fin D, Integrable (fun x => x j ^ 2) μ := fun j =>
    Integrable.mono' (integrable_const 1) (meas j).aestronglyMeasurable (hbd j)
  -- exchangeability: every coordinate has the same second moment
  have hswap : ∀ j : Fin D, ∫ x, x j ^ 2 ∂μ = ∫ x, x i ^ 2 ∂μ := by
    intro j
    have hτ : Measurable fun x : Fin D → ℝ => x ∘ Equiv.swap i j :=
      measurable_pi_lambda _ fun a => measurable_pi_apply _
    have h1 : ∫ x, x i ^ 2 ∂(μ.map fun x => x ∘ Equiv.swap i j)
        = ∫ x, ((x ∘ Equiv.swap i j) i) ^ 2 ∂μ :=
      integral_map hτ.aemeasurable (meas i).aestronglyMeasurable
    rw [hperm] at h1
    simpa [Equiv.swap_apply_left] using h1.symm
  -- the D equal moments sum to the sphere constraint
  have hsum : ∑ j : Fin D, ∫ x, x j ^ 2 ∂μ = 1 := by
    rw [← integral_finsetSum Finset.univ fun j _ => hint j]
    have hcongr : ∫ x, ∑ j, x j ^ 2 ∂μ = ∫ _x, (1 : ℝ) ∂μ :=
      integral_congr_ae (hsphere.mono fun x hx => hx)
    rw [hcongr]
    simp
  have hD : (D : ℝ) * ∫ x, x i ^ 2 ∂μ = 1 := by
    calc (D : ℝ) * ∫ x, x i ^ 2 ∂μ
        = ∑ _j : Fin D, ∫ x, x i ^ 2 ∂μ := by
          simp [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      _ = ∑ j : Fin D, ∫ x, x j ^ 2 ∂μ := Finset.sum_congr rfl fun j _ => (hswap j).symm
      _ = 1 := hsum
  rw [mul_comm] at hD
  exact eq_one_div_of_mul_eq_one_left hD

/-! ### The concrete witness: L2-normalized Gaussian init -/

/-- The random init: `D` i.i.d. standard Gaussians. -/
noncomputable def stdGaussian (D : ℕ) : Measure (Fin D → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure (stdGaussian D) := by
  unfold stdGaussian; infer_instance

/-- The acuity prepass at init: L2-normalize the Gaussian vector onto the sphere. -/
noncomputable def sphProj (x : Fin D → ℝ) : Fin D → ℝ :=
  fun j => (Real.sqrt (∑ k, x k ^ 2))⁻¹ * x j

lemma measurable_sqsum : Measurable fun x : Fin D → ℝ => ∑ k, x k ^ 2 :=
  Finset.measurable_sum _ fun k _ => (measurable_pi_apply k).pow_const 2

lemma measurable_sphProj : Measurable (sphProj (D := D)) :=
  measurable_pi_lambda _ fun j =>
    ((Real.continuous_sqrt.measurable.comp measurable_sqsum).inv).mul (measurable_pi_apply j)

/-- The uniform direction measure at init: pushforward of Gaussian init under the
L2 prepass. (Mathematically this IS the uniform measure on `S^{D−1}`; only its
symmetries are needed below.) -/
noncomputable def sphereInit (D : ℕ) : Measure (Fin D → ℝ) :=
  (stdGaussian D).map sphProj

instance : IsProbabilityMeasure (sphereInit D) :=
  Measure.isProbabilityMeasure_map measurable_sphProj.aemeasurable

/-- Away from the origin, the normalized vector lies exactly on the unit sphere. -/
lemma sum_sq_sphProj {x : Fin D → ℝ} {i : Fin D} (hxi : x i ≠ 0) :
    ∑ j, sphProj x j ^ 2 = 1 := by
  have hS : 0 < ∑ k, x k ^ 2 := by
    have h1 : 0 < x i ^ 2 := by positivity
    have h2 : x i ^ 2 ≤ ∑ k, x k ^ 2 :=
      Finset.single_le_sum (f := fun k => x k ^ 2) (fun k _ => sq_nonneg _) (Finset.mem_univ i)
    linarith
  unfold sphProj
  simp_rw [mul_pow, inv_pow, Real.sq_sqrt hS.le]
  rw [← Finset.mul_sum, inv_mul_cancel₀ (ne_of_gt hS)]

/-- (a) `sphereInit` lives on the unit sphere a.e. (the Gaussian misses the origin). -/
lemma sphereInit_ae_sphere (i : Fin D) :
    ∀ᵐ x ∂(sphereInit D), ∑ j, x j ^ 2 = 1 := by
  have hset : MeasurableSet {x : Fin D → ℝ | ¬ ∑ j, x j ^ 2 = 1} :=
    (measurable_sqsum (measurableSet_singleton 1)).compl
  rw [ae_iff, sphereInit, Measure.map_apply measurable_sphProj hset]
  have hnull : stdGaussian D {g : Fin D → ℝ | g i = 0} = 0 := by
    have hev : MeasurePreserving (Function.eval i) (stdGaussian D) (gaussianReal 0 1) := by
      unfold stdGaussian
      exact measurePreserving_eval _ i
    haveI : NoAtoms (gaussianReal 0 1) := noAtoms_gaussianReal one_ne_zero
    have hpre : {g : Fin D → ℝ | g i = 0} = Function.eval i ⁻¹' {0} := rfl
    rw [hpre, hev.measure_preimage (measurableSet_singleton 0).nullMeasurableSet]
    exact measure_singleton 0
  refine measure_mono_null (fun g hg => ?_) hnull
  simp only [Set.mem_preimage, Set.mem_setOf_eq] at hg ⊢
  by_contra hgi
  exact hg (sum_sq_sphProj hgi)

/-- The Gaussian init is exchangeable: coordinate permutations preserve it. -/
lemma stdGaussian_map_perm (σ : Equiv.Perm (Fin D)) :
    (stdGaussian D).map (fun x => x ∘ σ) = stdGaussian D := by
  have hm : Measurable fun x : Fin D → ℝ => x ∘ σ :=
    measurable_pi_lambda _ fun a => measurable_pi_apply _
  unfold stdGaussian
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply hm (MeasurableSet.univ_pi fun i => hs i)]
  have hpre : (fun x : Fin D → ℝ => x ∘ σ) ⁻¹' Set.univ.pi s
      = Set.univ.pi fun j => s (σ.symm j) := by
    ext x
    simp only [Set.mem_preimage, Set.mem_univ_pi, Function.comp_apply]
    constructor
    · intro h j
      simpa using h (σ.symm j)
    · intro h k
      simpa using h (σ k)
  rw [hpre, Measure.pi_pi]
  exact Equiv.prod_comp σ.symm fun j => gaussianReal 0 1 (s j)

/-- The Gaussian init is sign-symmetric: global negation preserves it. -/
lemma stdGaussian_map_neg :
    (stdGaussian D).map (fun x => -x) = stdGaussian D := by
  have hm : Measurable fun x : Fin D → ℝ => -x :=
    measurable_pi_lambda _ fun a => (measurable_pi_apply a).neg
  unfold stdGaussian
  refine (Measure.pi_eq fun s hs => ?_).symm
  rw [Measure.map_apply hm (MeasurableSet.univ_pi fun i => hs i)]
  have hpre : (fun x : Fin D → ℝ => -x) ⁻¹' Set.univ.pi s
      = Set.univ.pi fun j => (fun r : ℝ => -r) ⁻¹' s j := by
    ext x
    simp
  rw [hpre, Measure.pi_pi]
  refine Finset.prod_congr rfl fun j _ => ?_
  have hneg1 := gaussianReal_map_neg (μ := 0) (v := 1)
  rw [neg_zero] at hneg1
  calc gaussianReal 0 1 ((fun r : ℝ => -r) ⁻¹' s j)
      = ((gaussianReal 0 1).map fun r => -r) (s j) :=
        (Measure.map_apply measurable_neg (hs j)).symm
    _ = gaussianReal 0 1 (s j) := by rw [hneg1]

/-- Normalization commutes with permutation (the sum of squares is symmetric). -/
lemma sphProj_comp_perm (σ : Equiv.Perm (Fin D)) (x : Fin D → ℝ) :
    sphProj (x ∘ σ) = sphProj x ∘ σ := by
  funext j
  unfold sphProj
  simp only [Function.comp_apply]
  rw [Equiv.sum_comp σ fun k => x k ^ 2]

/-- Normalization commutes with negation. -/
lemma sphProj_neg (x : Fin D → ℝ) : sphProj (-x) = -(sphProj x) := by
  funext j
  unfold sphProj
  simp only [Pi.neg_apply, neg_sq]
  ring

/-- (b) `sphereInit` is exchangeable. -/
lemma sphereInit_map_perm (σ : Equiv.Perm (Fin D)) :
    (sphereInit D).map (fun x => x ∘ σ) = sphereInit D := by
  have hm : Measurable fun x : Fin D → ℝ => x ∘ σ :=
    measurable_pi_lambda _ fun a => measurable_pi_apply _
  unfold sphereInit
  rw [Measure.map_map hm measurable_sphProj]
  have hcomm : ((fun x : Fin D → ℝ => x ∘ σ) ∘ sphProj) = sphProj ∘ fun x => x ∘ σ := by
    funext x
    exact (sphProj_comp_perm σ x).symm
  rw [hcomm, ← Measure.map_map measurable_sphProj hm, stdGaussian_map_perm]

/-- (c) `sphereInit` is sign-symmetric. -/
lemma sphereInit_map_neg :
    (sphereInit D).map (fun x => -x) = sphereInit D := by
  have hm : Measurable fun x : Fin D → ℝ => -x :=
    measurable_pi_lambda _ fun a => (measurable_pi_apply a).neg
  unfold sphereInit
  rw [Measure.map_map hm measurable_sphProj]
  have hcomm : ((fun x : Fin D → ℝ => -x) ∘ sphProj) = sphProj ∘ fun x => -x := by
    funext x
    exact (sphProj_neg x).symm
  rw [hcomm, ← Measure.map_map measurable_sphProj hm, stdGaussian_map_neg]

/-! ### The concrete form -/

/-- **Mean.** The L2-normalized Gaussian init direction has mean-zero
coordinates: `E[c] = 0` for the cosine against any fixed basis key. -/
theorem sphereInit_mean_zero (i : Fin D) : ∫ x, x i ∂(sphereInit D) = 0 :=
  mean_zero_of_symmetric _ (sphereInit_ae_sphere i) sphereInit_map_neg i

/-- **Second moment.** `E[c²] = 1/D` exactly, at any width `D`. -/
theorem sphereInit_sq_moment (i : Fin D) : ∫ x, x i ^ 2 ∂(sphereInit D) = 1 / D :=
  sq_moment_of_symmetric _ (sphereInit_ae_sphere i) sphereInit_map_perm i

/-- **Headline form.** `Var(c) = 1/D` exactly: the isotropic prior's cosine
scale shrinks as `1/√D`, so any rule that fixes the entropy of the attention row, or the
mass on a retrieved key, must set `s ∝ √D` under this prior — `√D` is the right answer for
an untrained, isotropic model, and trained models need not stay there. -/
theorem sphereInit_variance (i : Fin D) :
    ∫ x, x i ^ 2 ∂(sphereInit D) - (∫ x, x i ∂(sphereInit D)) ^ 2 = 1 / D := by
  rw [sphereInit_mean_zero, sphereInit_sq_moment]
  ring

end Acuity.IsotropicNull
