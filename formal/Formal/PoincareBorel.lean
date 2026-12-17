/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**CLT refinement of the isotropic null (Poincaré–Borel).** The standardized
cosine `√D·c` converges to a standard Gaussian as `D → ∞`; hence any rule that targets a fixed
distribution of the logits fixes `s/√D` (the standardized cosine's law does not depend on `D`).

Formalized in the **almost-sure coupling form**, which is *stronger* than convergence in
distribution: on the canonical Gaussian coupling `P = ⊗_ℕ gaussianReal 0 1` (the infinite
product; every width-`D` init lives inside it), the standardized cosine of the width-`D`
prefix satisfies

    ω 0 / √(D⁻¹ Σ_{j<D} ω j²)  →  ω 0   for P-a.e. ω     (`standardized_cosine_tendsto_ae`)

by the strong law of large numbers applied to the i.i.d. squares (`Σ_{j<D} ω j²/D → 1`
a.s.), and the limit `ω 0` is exactly standard Gaussian (`law_limit : P.map (·0) =
gaussianReal 0 1`). Almost-sure convergence to a `N(0,1)`-distributed limit implies
`√D·c → N(0,1)` in distribution — Poincaré–Borel. `standardized_eq` identifies the
standardized variable with `√D` times the cosine of the L2-normalized prefix (the
`IsotropicNull.sphProj` coordinate).

Chain: coordinate marginals and pairwise independence of `Measure.infinitePi`
(`map_eval`, `indepFun_eval` — cylinder computations), the Gaussian second moment
`E[x²] = 1` (`integral_sq_gaussian`, via `variance_fun_id_gaussianReal`), Etemadi's
strong law (`ProbabilityTheory.strong_law_ae`), and continuity of `√·` and division.
No `sorry`, no `axiom`.
-/
import Mathlib

namespace Acuity.PoincareBorel

open MeasureTheory ProbabilityTheory Filter Topology Real

/-- The canonical Gaussian coupling: infinitely many i.i.d. standard Gaussians. Every
width-`D` Gaussian init is the length-`D` prefix of a sample. -/
noncomputable def P : Measure (ℕ → ℝ) := Measure.infinitePi fun _ => gaussianReal 0 1

instance : IsProbabilityMeasure P := by unfold P; infer_instance

/-- Coordinate marginals of the coupling are standard Gaussian. -/
lemma map_eval (i : ℕ) : P.map (fun ω => ω i) = gaussianReal 0 1 := by
  have h1 : (fun ω : ℕ → ℝ => ω i)
      = (fun g : ∀ _ : ({i} : Finset ℕ), ℝ => g ⟨i, Finset.mem_singleton_self i⟩)
        ∘ ({i} : Finset ℕ).restrict := rfl
  have hg : Measurable fun g : ∀ _ : ({i} : Finset ℕ), ℝ =>
      g ⟨i, Finset.mem_singleton_self i⟩ := measurable_pi_apply _
  have hf : Measurable (({i} : Finset ℕ).restrict : (ℕ → ℝ) → ∀ _ : ({i} : Finset ℕ), ℝ) :=
    Finset.measurable_restrict _
  rw [P, h1, ← Measure.map_map hg hf, Measure.infinitePi_map_restrict]
  exact (measurePreserving_eval _ _).map_eq

/-- Distinct coordinates of the coupling are independent (cylinder computation). -/
lemma indepFun_eval {i j : ℕ} (hij : i ≠ j) :
    IndepFun (fun ω : ℕ → ℝ => ω i) (fun ω => ω j) P := by
  classical
  rw [indepFun_iff_measure_inter_preimage_eq_mul]
  intro A B hA hB
  set t : ℕ → Set ℝ := fun k => if k = i then A else if k = j then B else Set.univ with ht
  have hti : t i = A := by simp [ht]
  have htj : t j = B := by simp [ht, hij.symm]
  have h1 : (fun ω : ℕ → ℝ => ω i) ⁻¹' A ∩ (fun ω => ω j) ⁻¹' B
      = Set.pi ↑({i, j} : Finset ℕ) t := by
    ext ω
    simp only [Set.mem_inter_iff, Set.mem_preimage, Set.mem_pi, Finset.coe_insert,
      Finset.coe_singleton, Set.mem_insert_iff, Set.mem_singleton_iff]
    constructor
    · rintro ⟨hAi, hBj⟩ k hk
      rcases hk with rfl | rfl
      · rwa [hti]
      · rwa [htj]
    · intro h
      exact ⟨by rw [← hti]; exact h i (Or.inl rfl), by rw [← htj]; exact h j (Or.inr rfl)⟩
  have hmt : ∀ k ∈ ({i, j} : Finset ℕ), MeasurableSet (t k) := by
    intro k _
    simp only [ht]
    split_ifs <;> first | exact hA | exact hB | exact MeasurableSet.univ
  have h2 : P (Set.pi ↑({i, j} : Finset ℕ) t)
      = ∏ k ∈ ({i, j} : Finset ℕ), gaussianReal 0 1 (t k) := by
    unfold P
    exact Measure.infinitePi_pi _ hmt
  have hprod : ∏ k ∈ ({i, j} : Finset ℕ), gaussianReal 0 1 (t k)
      = gaussianReal 0 1 A * gaussianReal 0 1 B := by
    rw [Finset.prod_insert (by simpa using hij), Finset.prod_singleton, hti, htj]
  have hi' : P ((fun ω : ℕ → ℝ => ω i) ⁻¹' A) = gaussianReal 0 1 A := by
    rw [← Measure.map_apply (measurable_pi_apply i) hA, map_eval]
  have hj' : P ((fun ω : ℕ → ℝ => ω j) ⁻¹' B) = gaussianReal 0 1 B := by
    rw [← Measure.map_apply (measurable_pi_apply j) hB, map_eval]
  rw [h1, h2, hprod, hi', hj']

/-- The Gaussian second moment: `E[x²] = 1` for `gaussianReal 0 1`. -/
lemma integral_sq_gaussian : ∫ x, x ^ 2 ∂(gaussianReal 0 1) = 1 := by
  have hL2 : MemLp (fun x : ℝ => x) 2 (gaussianReal 0 1) :=
    IsGaussian.memLp_two_id (μ := gaussianReal 0 1)
  have h1 : variance (fun x : ℝ => x) (gaussianReal 0 1) = 1 := by simp
  have h2 := variance_eq_sub (μ := gaussianReal 0 1) hL2
  rw [h1] at h2
  have h3 : ∫ x, x ∂(gaussianReal 0 1) = 0 := by simp
  simp only [Pi.pow_apply] at h2
  rw [h3] at h2
  linarith

/-- The squared coordinates: the i.i.d. sequence the strong law runs on. -/
noncomputable def sqCoord (n : ℕ) : (ℕ → ℝ) → ℝ := fun ω => ω n ^ 2

lemma measurable_sqCoord (n : ℕ) : Measurable (sqCoord n) :=
  (measurable_pi_apply n).pow_const 2

lemma map_sqCoord (n : ℕ) :
    P.map (sqCoord n) = (gaussianReal 0 1).map (fun x => x ^ 2) := by
  have hev : Measurable fun ω : ℕ → ℝ => ω n := measurable_pi_apply n
  rw [show sqCoord n = (fun x : ℝ => x ^ 2) ∘ (fun ω : ℕ → ℝ => ω n) from rfl,
    ← Measure.map_map (measurable_id'.pow_const 2) hev, map_eval]

lemma integrable_sqCoord (n : ℕ) : Integrable (sqCoord n) P := by
  have h1 : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 1) := by
    simpa using (IsGaussian.memLp_two_id (μ := gaussianReal 0 1)).integrable_sq
  have h2 : Integrable (fun x : ℝ => x ^ 2) (P.map fun ω : ℕ → ℝ => ω n) := by
    rwa [map_eval]
  exact h2.comp_measurable (measurable_pi_apply n : Measurable fun ω : ℕ → ℝ => ω n)

lemma identDistrib_sqCoord (n : ℕ) : IdentDistrib (sqCoord n) (sqCoord 0) P P :=
  ⟨(measurable_sqCoord n).aemeasurable, (measurable_sqCoord 0).aemeasurable, by
    rw [map_sqCoord, map_sqCoord]⟩

lemma mean_sqCoord : P[sqCoord 0] = 1 := by
  have h : ∫ ω, sqCoord 0 ω ∂P = ∫ x, x ^ 2 ∂(gaussianReal 0 1) := by
    rw [← map_eval 0]
    exact (integral_map
      (measurable_pi_apply 0 : Measurable fun ω : ℕ → ℝ => ω 0).aemeasurable
      ((measurable_id'.pow_const 2)).aestronglyMeasurable).symm
  rw [show P[sqCoord 0] = ∫ ω, sqCoord 0 ω ∂P from rfl, h, integral_sq_gaussian]

/-- **The strong law on the coupling:** the running mean of the squared coordinates
converges to `1` almost surely — `D⁻¹ Σ_{j<D} ω j² → 1`. -/
lemma slln : ∀ᵐ ω ∂P,
    Tendsto (fun D : ℕ => (D : ℝ)⁻¹ * ∑ j ∈ Finset.range D, ω j ^ 2) atTop (𝓝 1) := by
  have hindep : Pairwise fun i j => IndepFun (sqCoord i) (sqCoord j) P := fun i j hij =>
    (indepFun_eval hij).comp (measurable_id'.pow_const 2) (measurable_id'.pow_const 2)
  have h := strong_law_ae sqCoord (integrable_sqCoord 0) hindep identDistrib_sqCoord
  rw [mean_sqCoord] at h
  filter_upwards [h] with ω hω
  simpa [sqCoord, smul_eq_mul] using hω

/-- **CLT refinement (Poincaré–Borel, a.s.-coupling form).** On the Gaussian
coupling, the standardized cosine of the width-`D` prefix converges almost surely to the
standard-Gaussian coordinate `ω 0` — in particular `√D·c → N(0,1)` in distribution
(`law_limit` gives the limit's law). -/
theorem standardized_cosine_tendsto_ae : ∀ᵐ ω ∂P,
    Tendsto (fun D : ℕ => ω 0 / Real.sqrt ((D : ℝ)⁻¹ * ∑ j ∈ Finset.range D, ω j ^ 2))
      atTop (𝓝 (ω 0)) := by
  filter_upwards [slln] with ω hω
  have h1 : Tendsto (fun D : ℕ => Real.sqrt ((D : ℝ)⁻¹ * ∑ j ∈ Finset.range D, ω j ^ 2))
      atTop (𝓝 1) := by
    have h := (Real.continuous_sqrt.tendsto 1).comp hω
    rw [Real.sqrt_one] at h
    exact h
  have h2 := (tendsto_const_nhds (x := ω 0) (f := atTop)).div h1 one_ne_zero
  simpa using h2

/-- The a.s. limit is exactly standard Gaussian: `ω 0 ~ N(0,1)`. Together with
`standardized_cosine_tendsto_ae` this is `√D·c → N(0,1)` in distribution. -/
lemma law_limit : P.map (fun ω => ω 0) = gaussianReal 0 1 := map_eval 0

/-- The standardized variable IS `√D` times the cosine against `e₀` of the L2-normalized
prefix (the `sphProj` coordinate of `IsotropicNull`): `√D·(ω 0/√(Σ_{j<D} ω j²)) =
ω 0/√(D⁻¹ Σ_{j<D} ω j²)`. -/
lemma standardized_eq {D : ℕ} (hD : 0 < D) (ω : ℕ → ℝ) :
    Real.sqrt D * (ω 0 / Real.sqrt (∑ j ∈ Finset.range D, ω j ^ 2))
      = ω 0 / Real.sqrt ((D : ℝ)⁻¹ * ∑ j ∈ Finset.range D, ω j ^ 2) := by
  have hDpos : (0 : ℝ) < Real.sqrt D := Real.sqrt_pos.mpr (by exact_mod_cast hD)
  rw [Real.sqrt_mul (by positivity) _, Real.sqrt_inv]
  rcases eq_or_ne (Real.sqrt (∑ j ∈ Finset.range D, ω j ^ 2)) 0 with hS | hS
  · simp [hS]
  · field_simp

end Acuity.PoincareBorel
