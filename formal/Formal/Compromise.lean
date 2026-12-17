/-
Acuity Attention — formal verification (Lean 4 + Mathlib).

**The curvature-weighted compromise.** Units (layers/heads) `u` have quadratic validation losses `½ wᵤ (s − cᵤ)²` with curvatures `wᵤ ≥ 0` and local optima
`cᵤ`; a shared acuity pays `L(s) = ½ Σᵤ wᵤ (s − cᵤ)²`. Then:

  (i)   `L(s) = L(ŝ) + ½(Σw)(s − ŝ)²` about the curvature-weighted mean `ŝ = Σwc/Σw`
        (`loss_decomposition`) — hence `ŝ` is the global optimum (`wmean_isMin`);
  (ii)  the value of full per-unit freedom is `L(ŝ) = ½(Q − S²/W)`, the curvature-weighted
        dispersion of the local optima (`freedom_gain`) — when the local optima cluster, per-unit
        freedom gains almost nothing;
  (iii) mis-set per-unit scales pay exactly `½ Σ wᵤ ηᵤ²` (`overdrive_penalty`), quadratic in
        the mis-settings;
  (iv)  a unit with **zero curvature** (`wᵤ₀ = 0`: its loss does not depend on `s`) cannot
        move the loss — hence neither the optimum nor the freedom gain — no matter where its
        local optimum is put (`vestigial_unit`).

Numerical check: `scripts/verify_focus_theory.py`.
-/
import Mathlib

namespace Acuity.Compromise

variable {ι : Type*} [Fintype ι]

/-- Shared-scale loss against per-unit quadratic losses: `L(s) = ½ Σᵤ wᵤ (s − cᵤ)²`. -/
noncomputable def L (w c : ι → ℝ) (s : ℝ) : ℝ := (1 / 2) * ∑ u, w u * (s - c u) ^ 2

/-- Curvature-weighted mean of the local optima, `ŝ = Σ wᵤcᵤ / Σ wᵤ`. -/
noncomputable def wmean (w c : ι → ℝ) : ℝ := (∑ u, w u * c u) / (∑ u, w u)

/-- Expansion of the weighted square sum into the moments `W = Σw`, `S = Σwc`, `Q = Σwc²`. -/
lemma sum_expand (w c : ι → ℝ) (t : ℝ) :
    ∑ u, w u * (t - c u) ^ 2
      = t ^ 2 * (∑ u, w u) - 2 * t * (∑ u, w u * c u) + ∑ u, w u * c u ^ 2 := by
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun u _ => by ring

/-- **(i) Completing the square.** The shared-acuity loss decomposes about the
curvature-weighted mean: `L(s) = L(ŝ) + ½(Σw)(s − ŝ)²`. -/
theorem loss_decomposition (w c : ι → ℝ) (hW : 0 < ∑ u, w u) (s : ℝ) :
    L w c s = L w c (wmean w c) + (1 / 2) * (∑ u, w u) * (s - wmean w c) ^ 2 := by
  have hW' : (∑ u, w u) ≠ 0 := ne_of_gt hW
  unfold L wmean
  rw [sum_expand, sum_expand]
  field_simp
  ring

/-- The curvature-weighted mean is the global optimum of the shared acuity. -/
theorem wmean_isMin (w c : ι → ℝ) (hW : 0 < ∑ u, w u) (s : ℝ) :
    L w c (wmean w c) ≤ L w c s := by
  rw [loss_decomposition w c hW s]
  nlinarith [sq_nonneg (s - wmean w c), hW.le]

/-- **(ii) Freedom-gain identity.** The best shared acuity trails full per-unit
freedom by exactly `½(Q − S²/W)` — the curvature-weighted dispersion of the local optima.
When the local optima cluster (`Q ≈ S²/W`), per-unit freedom gains almost nothing. -/
theorem freedom_gain (w c : ι → ℝ) (hW : 0 < ∑ u, w u) :
    L w c (wmean w c)
      = (1 / 2) * ((∑ u, w u * c u ^ 2) - (∑ u, w u * c u) ^ 2 / (∑ u, w u)) := by
  have hW' : (∑ u, w u) ≠ 0 := ne_of_gt hW
  unfold L wmean
  rw [sum_expand]
  field_simp
  ring

/-- **(iii) Mis-set penalty.** Per-unit scales mis-set by `ηᵤ`
from their local optima pay exactly `½ Σ wᵤ ηᵤ²`. -/
theorem overdrive_penalty (w c η : ι → ℝ) :
    (1 / 2) * (∑ u, w u * ((c u + η u) - c u) ^ 2) = (1 / 2) * ∑ u, w u * η u ^ 2 := by
  congr 1
  exact Finset.sum_congr rfl fun u _ => by ring

/-- **(iv) Zero-curvature unit.** A unit with zero curvature (`w u₀ = 0`) cannot
move the shared-acuity loss — hence neither the global optimum nor the freedom gain — no
matter where its local optimum is put. -/
theorem vestigial_unit [DecidableEq ι] (w c : ι → ℝ) (u₀ : ι) (hu : w u₀ = 0) (v s : ℝ) :
    L w (Function.update c u₀ v) s = L w c s := by
  unfold L
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  by_cases h : u = u₀
  · subst h; simp [hu]
  · rw [Function.update_of_ne h]

/-- **Zero-curvature units drop out.** Units with zero curvature (a set `Z` on which
`w u = 0`) do not enter the curvature-weighted mean: their local optima `c u` may be
replaced by *any* values `v u` without moving `ŝ`. A unit whose loss does not depend on
the scale cannot pull the shared optimum, however many such units there are and wherever
their own optima sit. -/
theorem wmean_diffuse_irrelevant [DecidableEq ι] (w c v : ι → ℝ) (Z : Finset ι)
    (hZ : ∀ u ∈ Z, w u = 0) :
    wmean w (fun u => if u ∈ Z then v u else c u) = wmean w c := by
  unfold wmean
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  by_cases h : u ∈ Z
  · simp [h, hZ u h]
  · simp [h]

/-- **A common optimum.** If every unit *either* has zero curvature (`w u = 0`) *or*
has its local optimum at one common value `sWall` (`c u = sWall`), the shared optimum is
**exactly `sWall`** — however many zero-curvature units there are and wherever their own
optima lie. The optimum is set by which units carry curvature, not by how many units there
are. -/
theorem presence_gating (w c : ι → ℝ) (hW : 0 < ∑ u, w u) (sWall : ℝ)
    (h : ∀ u, w u = 0 ∨ c u = sWall) :
    wmean w c = sWall := by
  have key : ∑ u, w u * c u = ∑ u, w u * sWall := by
    refine Finset.sum_congr rfl fun u _ => ?_
    rcases h u with h0 | hc
    · rw [h0]; ring
    · rw [hc]
  unfold wmean
  rw [key, ← Finset.sum_mul, mul_comm, mul_div_assoc, div_self (ne_of_gt hW), mul_one]

/-- **The common optimum is the global optimum.** Under the hypothesis of
`presence_gating`, the common value `sWall` is the global optimum of the shared scale —
combining `presence_gating` with `wmean_isMin`. -/
theorem presence_gating_isMin (w c : ι → ℝ) (hW : 0 < ∑ u, w u) (sWall : ℝ)
    (h : ∀ u, w u = 0 ∨ c u = sWall) (s : ℝ) :
    L w c sWall ≤ L w c s := by
  rw [← presence_gating w c hW sWall h]
  exact wmean_isMin w c hW s

end Acuity.Compromise
