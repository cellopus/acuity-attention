/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**Scale and entropy correspond one to one.** (The file's name: the entropy reads off the
scale `s` the way a thermometer reads an inverse temperature.) For a cosine ensemble `c : ι → ℝ` the Gibbs row at acuity `s` has partition function
`Z(s) = Σ exp(s·cᵢ)`, attended-cosine mean `⟨c⟩ = M₁/Z`, and entropy in cumulant form
`H(s) = ln Z − s·⟨c⟩` — proved equal to the Shannon entropy `Σ negMulLog pᵢ` of the
softmax row (`entropy_eq`, tying this file to `Focus.lean`). Machine-checked here:

  (i)   `dH/ds = −s·Var_p(c)` (`hasDerivAt_entropy`) and `d⟨c⟩/ds = Var_p(c)`
        (`hasDerivAt_gibbsMean`) — the exponential-family cumulant identities, via
        Mathlib's `HasDerivAt` (no derivative facts assumed);
  (ii)  `Var_p(c) > 0` for a non-degenerate ensemble (`gibbsVar_pos`), via the
        single-sum identity `M₂Z − M₁² = Z·Σ eᵢ(cᵢ − ⟨c⟩)²` (`var_eq_sum_sq`);
  (iii) hence the entropy — and the focus `n_eff = e^H`, the effective number of
        attended keys — is **strictly decreasing**
        on `s ∈ [0, ∞)` (`entropy_strictAntiOn`, `focus_strictAntiOn`), with the
        `s = 0` endpoint `n_eff(0) = T` (`focus_at_zero`).

Together with the surjectivity half (`exists_entropy_eq`/`exists_focus_eq` by the
intermediate value theorem, `existsUnique_focus_eq` for the packaged statement): a
target focus `n_eff* ∈ (m, T]` determines the scale **uniquely** — `n_eff` is a
bijection from `[0,∞)` onto `(m, T]`, machine-checked: choosing `s` and choosing a target
`n_eff` are equivalent. The asymptotic completions are also proved here: **the Taylor
coefficients at `s = 0`** (`deriv_entropy_at_zero`: `H′(0) = 0`;
`hasDerivAt_deriv_entropy_at_zero` + `gibbsVar_zero`: `H″(0) = −Var_u(c)`, so near
`s = 0` rows of equal entropy satisfy `s²Var_u ≈ const`) and **the `s → ∞` endpoint**
(`entropy_tendsto_log_maxMult`, `focus_tendsto_maxMult`: `n_eff(s) → m`, the
multiplicity of the maximal cosine, via max-shifted sums `entropy_eq_shifted` and
exponential-decay limits).
The Peano-remainder form of the expansion is checked numerically only
(`scripts/verify_focus_theory.py`).
-/
import Mathlib

namespace Acuity.Thermometer

open Real Finset Filter Topology

variable {ι : Type*} [Fintype ι] [Nonempty ι]

/-- Partition function `Z(s) = Σᵢ exp(s·cᵢ)`. -/
noncomputable def Z (c : ι → ℝ) (s : ℝ) : ℝ := ∑ i, exp (s * c i)

/-- Unnormalized first moment `M₁(s) = Σᵢ cᵢ·exp(s·cᵢ)`. -/
noncomputable def M1 (c : ι → ℝ) (s : ℝ) : ℝ := ∑ i, c i * exp (s * c i)

/-- Unnormalized second moment `M₂(s) = Σᵢ cᵢ²·exp(s·cᵢ)`. -/
noncomputable def M2 (c : ι → ℝ) (s : ℝ) : ℝ := ∑ i, c i ^ 2 * exp (s * c i)

/-- Attended-cosine mean `⟨c⟩_p = M₁/Z`. -/
noncomputable def gibbsMean (c : ι → ℝ) (s : ℝ) : ℝ := M1 c s / Z c s

/-- Gibbs variance `Var_p(c) = (M₂Z − M₁²)/Z²`. -/
noncomputable def gibbsVar (c : ι → ℝ) (s : ℝ) : ℝ :=
  (M2 c s * Z c s - M1 c s ^ 2) / Z c s ^ 2

/-- Row entropy in cumulant form, `H(s) = ln Z − s·⟨c⟩` (see `entropy_eq`). -/
noncomputable def H (c : ι → ℝ) (s : ℝ) : ℝ := log (Z c s) - s * gibbsMean c s

/-- The focus `n_eff(s) = exp (H s)`. -/
noncomputable def focus (c : ι → ℝ) (s : ℝ) : ℝ := exp (H c s)

lemma Z_pos (c : ι → ℝ) (s : ℝ) : 0 < Z c s :=
  Finset.sum_pos (fun _ _ => exp_pos _) univ_nonempty

/-- `H` really is the Shannon entropy of the softmax row `pᵢ = exp(s·cᵢ)/Z`:
`Σ negMulLog pᵢ = ln Z − s·⟨c⟩` (the exponential-family identity; ties this file's
`H` to `Focus.lean`'s `Σ negMulLog`). -/
theorem entropy_eq (c : ι → ℝ) (s : ℝ) :
    ∑ i, Real.negMulLog (exp (s * c i) / Z c s) = H c s := by
  have hZ : Z c s ≠ 0 := ne_of_gt (Z_pos c s)
  have step : ∀ i, Real.negMulLog (exp (s * c i) / Z c s)
      = -(s / Z c s) * (c i * exp (s * c i))
        + (log (Z c s) / Z c s) * exp (s * c i) := by
    intro i
    rw [Real.negMulLog, Real.log_div (exp_ne_zero _) hZ, Real.log_exp]
    field_simp
    ring
  simp_rw [step]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      show ∑ i, c i * exp (s * c i) = M1 c s from rfl,
      show ∑ i, exp (s * c i) = Z c s from rfl]
  unfold H gibbsMean
  field_simp
  ring

omit [Nonempty ι] in
lemma hasDerivAt_Z (c : ι → ℝ) (s : ℝ) : HasDerivAt (Z c) (M1 c s) s := by
  unfold Z M1
  refine HasDerivAt.fun_sum fun i _ => ?_
  have h1 : HasDerivAt (fun t : ℝ => t * c i) (1 * c i) s := (hasDerivAt_id s).mul_const _
  simpa [mul_comm] using h1.exp

omit [Nonempty ι] in
lemma hasDerivAt_M1 (c : ι → ℝ) (s : ℝ) : HasDerivAt (M1 c) (M2 c s) s := by
  unfold M1 M2
  refine HasDerivAt.fun_sum fun i _ => ?_
  have h1 : HasDerivAt (fun t : ℝ => t * c i) (1 * c i) s := (hasDerivAt_id s).mul_const _
  have h2 := h1.exp.const_mul (c i)
  convert h2 using 1
  ring

/-- **(i) Mean identity.** The attended cosine has derivative the Gibbs variance:
`d⟨c⟩/ds = Var_p(c) ≥ 0` — sharper attention attends higher cosine. -/
theorem hasDerivAt_gibbsMean (c : ι → ℝ) (s : ℝ) :
    HasDerivAt (gibbsMean c) (gibbsVar c s) s := by
  have h := (hasDerivAt_M1 c s).fun_div (hasDerivAt_Z c s) (ne_of_gt (Z_pos c s))
  have : gibbsVar c s = (M2 c s * Z c s - M1 c s * M1 c s) / Z c s ^ 2 := by
    unfold gibbsVar; ring_nf
  rw [this]
  exact h

/-- **(i) Entropy identity.** `dH/ds = −s·Var_p(c)`: the entropy's
derivative in the acuity is minus `s` times the Gibbs variance — the cumulant identity,
machine-checked with genuine derivatives. -/
theorem hasDerivAt_entropy (c : ι → ℝ) (s : ℝ) :
    HasDerivAt (H c) (-(s * gibbsVar c s)) s := by
  have hZ := Z_pos c s
  have hlog : HasDerivAt (fun t => log (Z c t)) (M1 c s / Z c s) s :=
    (hasDerivAt_Z c s).log (ne_of_gt hZ)
  have hsm : HasDerivAt (fun t => t * gibbsMean c t)
      (1 * gibbsMean c s + s * gibbsVar c s) s :=
    (hasDerivAt_id s).mul (hasDerivAt_gibbsMean c s)
  have h := hlog.sub hsm
  convert h using 1
  unfold gibbsMean
  ring

/-- The variance identity `M₂Z − M₁² = Z·Σᵢ eᵢ(cᵢ − ⟨c⟩)²` — the numerator of the Gibbs
variance is `Z²` times the expected squared deviation. -/
lemma var_eq_sum_sq (c : ι → ℝ) (s : ℝ) :
    M2 c s * Z c s - M1 c s ^ 2
      = Z c s * ∑ i, exp (s * c i) * (c i - gibbsMean c s) ^ 2 := by
  have hZ : Z c s ≠ 0 := ne_of_gt (Z_pos c s)
  have expand : ∀ i, exp (s * c i) * (c i - gibbsMean c s) ^ 2
      = c i ^ 2 * exp (s * c i) - 2 * gibbsMean c s * (c i * exp (s * c i))
        + gibbsMean c s ^ 2 * exp (s * c i) := fun i => by ring
  simp_rw [expand]
  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
      show ∑ i, c i ^ 2 * exp (s * c i) = M2 c s from rfl,
      show ∑ i, c i * exp (s * c i) = M1 c s from rfl,
      show ∑ i, exp (s * c i) = Z c s from rfl]
  unfold gibbsMean
  field_simp
  ring

lemma gibbsVar_nonneg (c : ι → ℝ) (s : ℝ) : 0 ≤ gibbsVar c s := by
  have hZ := Z_pos c s
  have hsum : 0 ≤ ∑ i, exp (s * c i) * (c i - gibbsMean c s) ^ 2 :=
    Finset.sum_nonneg fun i _ => by positivity
  have hnum : 0 ≤ M2 c s * Z c s - M1 c s ^ 2 := by
    rw [var_eq_sum_sq]; positivity
  unfold gibbsVar
  positivity

/-- **Non-degeneracy.** If the ensemble takes two distinct values, the Gibbs
variance is strictly positive at every acuity. -/
theorem gibbsVar_pos (c : ι → ℝ) (s : ℝ) {a b : ι} (hab : c a ≠ c b) :
    0 < gibbsVar c s := by
  have hZ := Z_pos c s
  have hsum : 0 < ∑ i, exp (s * c i) * (c i - gibbsMean c s) ^ 2 := by
    refine Finset.sum_pos' (fun i _ => by positivity) ?_
    rcases ne_or_eq (c a) (gibbsMean c s) with h | h
    · exact ⟨a, Finset.mem_univ a, by
        have : c a - gibbsMean c s ≠ 0 := sub_ne_zero.mpr h
        positivity⟩
    · refine ⟨b, Finset.mem_univ b, ?_⟩
      have hb : c b - gibbsMean c s ≠ 0 := sub_ne_zero.mpr fun heq => hab (h.trans heq.symm)
      positivity
  have hnum : 0 < M2 c s * Z c s - M1 c s ^ 2 := by
    rw [var_eq_sum_sq]; positivity
  unfold gibbsVar
  positivity

/-- **(iii) Strict monotonicity** (from (i) and (ii)). For a non-degenerate cosine ensemble
the entropy is strictly decreasing in the acuity on `[0, ∞)`. -/
theorem entropy_strictAntiOn (c : ι → ℝ) {a b : ι} (hab : c a ≠ c b) :
    StrictAntiOn (H c) (Set.Ici 0) := by
  refine strictAntiOn_of_deriv_neg (convex_Ici 0)
    (fun x _ => (hasDerivAt_entropy c x).differentiableAt.continuousAt.continuousWithinAt)
    (fun x hx => ?_)
  rw [interior_Ici] at hx
  rw [(hasDerivAt_entropy c x).deriv]
  exact neg_lt_zero.mpr (mul_pos hx (gibbsVar_pos c x hab))

/-- **(iii) Strict-bijection half.** The focus `n_eff = e^H` is strictly
decreasing on `[0, ∞)`: a target focus is reached by at most one scale `s`. -/
theorem focus_strictAntiOn (c : ι → ℝ) {a b : ι} (hab : c a ≠ c b) :
    StrictAntiOn (focus c) (Set.Ici 0) := fun _ hx _ hy hxy =>
  exp_lt_exp.mpr (entropy_strictAntiOn c hab hx hy hxy)

omit [Nonempty ι] in
lemma entropy_at_zero (c : ι → ℝ) : H c 0 = Real.log (Fintype.card ι) := by
  unfold H gibbsMean M1 Z
  simp

/-- **(iii) The `s = 0` endpoint.** The uniform row's focus is the full key
count: `n_eff(0) = T`. -/
theorem focus_at_zero (c : ι → ℝ) : focus c 0 = Fintype.card ι := by
  have hcard : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  rw [focus, entropy_at_zero, Real.exp_log hcard]

/-! ### The Taylor coefficients at `s = 0`

`H(s) = ln T − ½·Var_u(c)·s² + O(s³)`. The three coefficients are
machine-checked: `H(0) = ln T` (`entropy_at_zero`), `H′(0) = 0`
(`deriv_entropy_at_zero`), `H″(0) = −Var_u(c)` (`hasDerivAt_deriv_entropy_at_zero` +
`gibbsVar_zero`: the Gibbs variance at `s = 0` IS the uniform data variance). Hence, to
second order near `s = 0`, curves of constant entropy are `s²·Var_u = const`: fixing the
entropy and fixing `s` times the cosine spread are the same condition there. (The Peano remainder form is
not formalized; the numerical check tests the cubic error decay.) -/

/-- Unnormalized third moment `M₃(s) = Σᵢ cᵢ³·exp(s·cᵢ)`. -/
noncomputable def M3 (c : ι → ℝ) (s : ℝ) : ℝ := ∑ i, c i ^ 3 * exp (s * c i)

omit [Nonempty ι] in
lemma hasDerivAt_M2 (c : ι → ℝ) (s : ℝ) : HasDerivAt (M2 c) (M3 c s) s := by
  unfold M2 M3
  refine HasDerivAt.fun_sum fun i _ => ?_
  have h1 : HasDerivAt (fun t : ℝ => t * c i) (1 * c i) s := (hasDerivAt_id s).mul_const _
  have h2 := h1.exp.const_mul (c i ^ 2)
  convert h2 using 1
  ring

lemma exists_hasDerivAt_gibbsVar (c : ι → ℝ) (s : ℝ) :
    ∃ v, HasDerivAt (gibbsVar c) v s := by
  have h := (((hasDerivAt_M2 c s).mul (hasDerivAt_Z c s)).sub
      ((hasDerivAt_M1 c s).pow 2)).div
    ((hasDerivAt_Z c s).pow 2) (pow_ne_zero 2 (ne_of_gt (Z_pos c s)))
  exact ⟨_, by unfold gibbsVar; exact h⟩

omit [Nonempty ι] in
lemma Z_zero (c : ι → ℝ) : Z c 0 = Fintype.card ι := by unfold Z; simp

omit [Nonempty ι] in
lemma M1_zero (c : ι → ℝ) : M1 c 0 = ∑ i, c i := by unfold M1; simp

omit [Nonempty ι] in
lemma M2_zero (c : ι → ℝ) : M2 c 0 = ∑ i, c i ^ 2 := by unfold M2; simp

omit [Nonempty ι] in
/-- At `s = 0` the Gibbs variance is the **uniform (data) variance** of the cosine
ensemble: `Var_u(c) = mean(c²) − mean(c)²` in unnormalized form. -/
lemma gibbsVar_zero (c : ι → ℝ) :
    gibbsVar c 0
      = ((∑ i, c i ^ 2) * Fintype.card ι - (∑ i, c i) ^ 2) / (Fintype.card ι : ℝ) ^ 2 := by
  unfold gibbsVar
  rw [Z_zero, M1_zero, M2_zero]

/-- **First-order coefficient.** `H′(0) = 0`: the entropy is stationary at
`s = 0` — the expansion has no linear term. -/
theorem deriv_entropy_at_zero (c : ι → ℝ) : deriv (H c) 0 = 0 := by
  have := (hasDerivAt_entropy c 0).deriv
  simpa using this

/-- **Second-order coefficient.** `H″(0) = −Var_u(c)`: the leading curvature of
the entropy in the acuity is minus the uniform variance of the cosine ensemble — so near
`s = 0`, constant entropy means `s²·Var_u ≈ const`. -/
theorem hasDerivAt_deriv_entropy_at_zero (c : ι → ℝ) :
    HasDerivAt (deriv (H c)) (-(gibbsVar c 0)) 0 := by
  obtain ⟨v, hv⟩ := exists_hasDerivAt_gibbsVar c 0
  have hfun : deriv (H c) = fun s => -(s * gibbsVar c s) :=
    funext fun s => (hasDerivAt_entropy c s).deriv
  rw [hfun]
  have h := ((hasDerivAt_id (0 : ℝ)).mul hv).neg
  simpa using h

/-! ### (iii) The `s → ∞` endpoint

The focus converges to the multiplicity of the maximal cosine: `n_eff(s) → m`. Together
with `focus_at_zero` (`n_eff(0) = T`) and `focus_strictAntiOn`, this completes the
bijection `[0,∞) → (m, T]`. -/

/-- The maximal cosine of the ensemble. -/
noncomputable def maxCos (c : ι → ℝ) : ℝ := Finset.univ.sup' univ_nonempty c

open Classical in
/-- The multiplicity `m` of the maximal cosine. -/
noncomputable def maxMult (c : ι → ℝ) : ℕ := #{i | c i = maxCos c}

lemma le_maxCos (c : ι → ℝ) (i : ι) : c i ≤ maxCos c :=
  Finset.le_sup' c (Finset.mem_univ i)

lemma maxMult_pos (c : ι → ℝ) : 0 < maxMult c := by
  classical
  obtain ⟨i, _, hi⟩ := Finset.exists_mem_eq_sup' univ_nonempty c
  unfold maxMult
  rw [Finset.card_pos]
  refine ⟨i, ?_⟩
  simp only [Finset.mem_filter, Finset.mem_univ, true_and, maxCos]
  exact hi.symm

/-- Max-shifted partition function `Ẑ(s) = Σᵢ exp(s(cᵢ − M))` — so `Z = e^{sM}·Ẑ`. -/
noncomputable def Zhat (c : ι → ℝ) (s : ℝ) : ℝ := ∑ i, exp (s * (c i - maxCos c))

/-- Max-shifted first moment `M̂(s) = Σᵢ (cᵢ − M)·exp(s(cᵢ − M))`. -/
noncomputable def Mhat (c : ι → ℝ) (s : ℝ) : ℝ := ∑ i, (c i - maxCos c) * exp (s * (c i - maxCos c))

lemma Zhat_pos (c : ι → ℝ) (s : ℝ) : 0 < Zhat c s :=
  Finset.sum_pos (fun _ _ => exp_pos _) univ_nonempty

/-- The entropy in max-shifted coordinates: `H(s) = ln Ẑ − s·M̂/Ẑ` — the `s·maxCos`
divergences of `ln Z` and `s·⟨c⟩` cancel exactly. -/
lemma entropy_eq_shifted (c : ι → ℝ) (s : ℝ) :
    H c s = log (Zhat c s) - s * (Mhat c s / Zhat c s) := by
  have hZh := Zhat_pos c s
  have hZ : Z c s = exp (s * maxCos c) * Zhat c s := by
    unfold Z Zhat
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Real.exp_add]
    congr 1
    ring
  have hM1 : M1 c s = exp (s * maxCos c) * (maxCos c * Zhat c s + Mhat c s) := by
    unfold M1 Zhat Mhat
    simp only [mul_add, Finset.mul_sum]
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h1 : exp (s * maxCos c) * exp (s * (c i - maxCos c)) = exp (s * c i) := by
      rw [← Real.exp_add]
      congr 1
      ring
    linear_combination (-(c i)) * h1
  unfold H gibbsMean
  rw [hZ, hM1, Real.log_mul (exp_ne_zero _) (ne_of_gt hZh), Real.log_exp]
  field_simp
  ring

lemma tendsto_Zhat (c : ι → ℝ) :
    Tendsto (Zhat c) atTop (𝓝 (maxMult c)) := by
  classical
  have h : Tendsto (fun s => ∑ i, exp (s * (c i - maxCos c))) atTop
      (𝓝 (∑ i, if c i = maxCos c then (1 : ℝ) else 0)) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases hi : c i = maxCos c
    · simp [hi]
    · have hneg : c i - maxCos c < 0 :=
        sub_neg.mpr (lt_of_le_of_ne (le_maxCos c i) hi)
      simp only [hi, if_false]
      have h1 : Tendsto (fun s : ℝ => s * (c i - maxCos c)) atTop atBot := by
        have h0 : Tendsto (fun s : ℝ => s * (-(c i - maxCos c))) atTop atTop :=
          Tendsto.atTop_mul_const (by linarith) tendsto_id
        have h2 := tendsto_neg_atTop_atBot.comp h0
        exact h2.congr fun s => by simp [Function.comp]; ring
      exact Real.tendsto_exp_atBot.comp h1
  have hval : (∑ i, if c i = maxCos c then (1 : ℝ) else 0) = (maxMult c : ℝ) := by
    rw [← Finset.sum_filter]
    simp [maxMult]
  unfold Zhat
  rw [hval] at h
  exact h

lemma tendsto_smul_Mhat (c : ι → ℝ) :
    Tendsto (fun s => s * Mhat c s) atTop (𝓝 0) := by
  have h : Tendsto (fun s => ∑ i, s * ((c i - maxCos c) * exp (s * (c i - maxCos c)))) atTop
      (𝓝 (∑ _i : ι, (0 : ℝ))) := by
    refine tendsto_finsetSum _ fun i _ => ?_
    by_cases hi : c i = maxCos c
    · simp [hi]
    · have hneg : c i - maxCos c < 0 :=
        sub_neg.mpr (lt_of_le_of_ne (le_maxCos c i) hi)
      have h2 : Tendsto (fun u : ℝ => u * exp (-u)) atTop (𝓝 0) := by
        simpa using Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero 1
      have h3 : Tendsto (fun s : ℝ => (-(c i - maxCos c)) * s) atTop atTop :=
        Tendsto.const_mul_atTop (by linarith) tendsto_id
      have h4 := (h2.comp h3).neg
      simp only [neg_zero] at h4
      refine h4.congr fun s => ?_
      simp only [Function.comp]
      rw [show -((-(c i - maxCos c)) * s) = s * (c i - maxCos c) from by ring]
      ring
  have hfun : (fun s => s * Mhat c s)
      = fun s => ∑ i, s * ((c i - maxCos c) * exp (s * (c i - maxCos c))) := by
    funext s
    unfold Mhat
    rw [Finset.mul_sum]
  rw [hfun]
  simpa using h

/-- **(iii) The `s → ∞` endpoint.** The entropy converges to `ln m`, the
log-multiplicity of the maximal cosine. -/
theorem entropy_tendsto_log_maxMult (c : ι → ℝ) :
    Tendsto (H c) atTop (𝓝 (Real.log (maxMult c))) := by
  have hm : (0 : ℝ) < maxMult c := by exact_mod_cast maxMult_pos c
  have h1 : Tendsto (fun s => log (Zhat c s)) atTop (𝓝 (log (maxMult c))) :=
    ((Real.continuousAt_log (ne_of_gt hm)).tendsto).comp (tendsto_Zhat c)
  have h2 : Tendsto (fun s => s * Mhat c s / Zhat c s) atTop (𝓝 0) := by
    have := (tendsto_smul_Mhat c).div (tendsto_Zhat c) (ne_of_gt hm)
    simpa using this
  have h3 := h1.sub h2
  rw [sub_zero] at h3
  refine h3.congr fun s => ?_
  rw [entropy_eq_shifted c s]
  ring

/-- **(iii) Completed.** The focus converges to the multiplicity of the
maximal cosine: `n_eff(s) → m` as `s → ∞`. With `focus_at_zero` (`n_eff(0) = T`) and
`focus_strictAntiOn`, `n_eff` maps `[0, ∞)` bijectively onto `(m, T]`. -/
theorem focus_tendsto_maxMult (c : ι → ℝ) :
    Tendsto (focus c) atTop (𝓝 (maxMult c)) := by
  have hm : (0 : ℝ) < maxMult c := by exact_mod_cast maxMult_pos c
  have h := (Real.continuous_exp.tendsto _).comp (entropy_tendsto_log_maxMult c)
  rw [Real.exp_log hm] at h
  exact h.congr fun s => rfl

/-! ### (iii) Surjectivity: every target focus in `(m, T]` is attained

`focus_strictAntiOn` is the uniqueness half; existence is the intermediate value theorem
(continuity from `hasDerivAt_entropy`, endpoints from `entropy_at_zero` and
`entropy_tendsto_log_maxMult`). Together (`existsUnique_focus_eq`): a target focus
`n_eff* ∈ (m, T]` determines a **unique** scale `s* ≥ 0` — the full bijection, machine-checked. -/

lemma continuous_entropy (c : ι → ℝ) : Continuous (H c) :=
  continuous_iff_continuousAt.mpr fun s =>
    (hasDerivAt_entropy c s).differentiableAt.continuousAt

/-- **(iii) Existence (IVT half) — entropy form.** Every target entropy in
`(ln m, ln T]` is attained at some acuity `s ≥ 0`. -/
theorem exists_entropy_eq (c : ι → ℝ) {h : ℝ}
    (hm : Real.log (maxMult c) < h) (hT : h ≤ Real.log (Fintype.card ι)) :
    ∃ s, 0 ≤ s ∧ H c s = h := by
  obtain ⟨s₁, hs₁0, hs₁⟩ := ((eventually_ge_atTop (0 : ℝ)).and
    ((entropy_tendsto_log_maxMult c).eventually_lt_const hm)).exists
  have hmem : h ∈ Set.Icc (H c s₁) (H c 0) :=
    ⟨hs₁.le, by rw [entropy_at_zero]; exact hT⟩
  obtain ⟨s, hs, hHs⟩ :=
    intermediate_value_Icc' hs₁0 (continuous_entropy c).continuousOn hmem
  exact ⟨s, hs.1, hHs⟩

/-- **(iii) Existence (IVT half) — focus form.** Every target focus in
`(m, T]` is attained at some acuity `s ≥ 0`. -/
theorem exists_focus_eq (c : ι → ℝ) {y : ℝ}
    (hm : (maxMult c : ℝ) < y) (hT : y ≤ (Fintype.card ι : ℝ)) :
    ∃ s, 0 ≤ s ∧ focus c s = y := by
  have hm0 : (0 : ℝ) < maxMult c := by exact_mod_cast maxMult_pos c
  have hy : (0 : ℝ) < y := hm0.trans hm
  obtain ⟨s, hs0, hHs⟩ := exists_entropy_eq c (Real.log_lt_log hm0 hm)
    (Real.log_le_log hy hT)
  exact ⟨s, hs0, by rw [focus, hHs, Real.exp_log hy]⟩

/-- **(iii) Each target focus fixes a unique scale.** For a non-degenerate cosine
ensemble, a target focus `n_eff* ∈ (m, T]` determines the acuity **uniquely**:
existence by the IVT (`exists_focus_eq`), uniqueness by strict monotonicity
(`focus_strictAntiOn`) — the bijection `[0,∞) → (m, T]`, closed. -/
theorem existsUnique_focus_eq (c : ι → ℝ) {a b : ι} (hab : c a ≠ c b) {y : ℝ}
    (hm : (maxMult c : ℝ) < y) (hT : y ≤ (Fintype.card ι : ℝ)) :
    ∃! s, 0 ≤ s ∧ focus c s = y := by
  obtain ⟨s, hs0, hfs⟩ := exists_focus_eq c hm hT
  exact ⟨s, ⟨hs0, hfs⟩, fun t ⟨ht0, hft⟩ =>
    (focus_strictAntiOn c hab).injOn (Set.mem_Ici.mpr ht0) (Set.mem_Ici.mpr hs0)
      (hft.trans hfs.symm)⟩

end Acuity.Thermometer
