import Mathlib

/-!
# What two corrections in use do not guarantee

A packed output `z` can be scaled before it is used. Scaling it to the spread of the original output `y` is not the choice
of least error; the first part gives what it costs. A matrix can be aimed at its own clean output on inputs that have
drifted. For a coding error fixed in advance the second part shows that this can leave a larger error than the original
matrix does, because the coding error may have cancelled the drift.
-/

namespace Water.Codec

open Finset

/-- The squared error of `a z` against `y`, over all tokens, for any scale `a` and the scale of least error. -/
theorem scale_loss_excess {T : Type*} [Fintype T] (y z : T → ℝ) (hz : 0 < ∑ t, z t ^ 2) (a : ℝ) :
    ∑ t, (y t - a * z t) ^ 2 - ∑ t, (y t - (∑ s, y s * z s) / (∑ s, z s ^ 2) * z t) ^ 2
      = (a - (∑ t, y t * z t) / ∑ t, z t ^ 2) ^ 2 * ∑ t, z t ^ 2 := by
  have h : ∀ b : ℝ, ∑ t, (y t - b * z t) ^ 2
      = ∑ t, y t ^ 2 - 2 * b * ∑ t, y t * z t + b ^ 2 * ∑ t, z t ^ 2 := by
    intro b
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun t _ => by ring
  rw [h, h]
  have hne : ∑ t, z t ^ 2 ≠ 0 := hz.ne'
  field_simp
  ring

/-- Matching the spread costs `(σ_y - ⟨y, z⟩ / σ_z)²` more than the best scale: nothing only when `y` and `z` are parallel. -/
theorem spread_matching_excess {T : Type*} [Fintype T] (y z : T → ℝ) (hz : 0 < ∑ t, z t ^ 2) :
    ∑ t, (y t - √(∑ s, y s ^ 2) / √(∑ s, z s ^ 2) * z t) ^ 2
        - ∑ t, (y t - (∑ s, y s * z s) / (∑ s, z s ^ 2) * z t) ^ 2
      = (√(∑ t, y t ^ 2) - (∑ t, y t * z t) / √(∑ t, z t ^ 2)) ^ 2 := by
  rw [scale_loss_excess y z hz]
  set v := √(∑ t, z t ^ 2) with hv
  have hv0 : 0 < v := Real.sqrt_pos.mpr hz
  have hsq : ∑ t, z t ^ 2 = v ^ 2 := (Real.sq_sqrt hz.le).symm
  rw [hsq]
  field_simp

/-- Input `1` arrives as `1/2`. With the coding error `1` the original matrix `1` gives the clean output exactly, and the
matrix corrected for the drift, `1 + 1 * (1 - 1/2) * (1/2) / (1/2)²`, misses it by `1/2`. -/
theorem drift_target_can_lose :
    ∃ w x xh e : ℝ, xh ≠ 0 ∧
      |w * x - (w + e) * xh| < |w * x - (w + w * (x - xh) * xh / xh ^ 2 + e) * xh| := by
  refine ⟨1, 1, 1 / 2, 1, by norm_num, ?_⟩
  norm_num

end Water.Codec
