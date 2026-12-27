import Mathlib

/-!
# Errors that cancel

To second order the loss of a model with error `e` is `B e e`, `B` being half the Fisher form pulled back to the errors.
Errors made in different matrices add up inside `B`, so the loss of two of them has a cross term, and a second error can
lower the loss. The first part says when. The second part is exact for the KL: it bounds what one fixed correction of the
logits, the same for every token, can gain.
-/

namespace Water.Codec

open Finset
open scoped BigOperators

section Quadratic

variable {E : Type*} [AddCommGroup E] [Module ℝ E] (B : LinearMap.BilinForm ℝ E)

/-- The loss of two errors is the sum of their losses and twice their cross term. -/
theorem loss_add (hs : ∀ x y, B x y = B y x) (e d : E) :
    B (e + d) (e + d) = B e e + 2 * B e d + B d d := by
  simp only [map_add, LinearMap.add_apply]
  rw [hs d e]
  ring

/-- A second error lowers the loss exactly when the cross term outweighs its own loss. -/
theorem second_error_helps_iff (hs : ∀ x y, B x y = B y x) (e d : E) :
    B (e + d) (e + d) < B e e ↔ B d d < -2 * B e d := by
  rw [loss_add B hs]
  constructor <;> intro h <;> linarith

/-- An error and its reverse together give the loss of the error on its own, which no run has to measure. -/
theorem loss_alone_of_both_signs (hs : ∀ x y, B x y = B y x) (e d : E) :
    B d d = (B (e + d) (e + d) + B (e - d) (e - d)) / 2 - B e e := by
  have h := loss_add B hs e (-d)
  simp only [map_neg, LinearMap.neg_apply, ← sub_eq_add_neg] at h
  rw [loss_add B hs e d, h]
  ring

/-- An error and its reverse cannot both help, so rounding of random sign raises the loss on average. -/
theorem not_both_signs_help (hs : ∀ x y, B x y = B y x) (hp : ∀ x, 0 ≤ B x x) (e d : E) :
    ¬ (B (e + d) (e + d) < B e e ∧ B (e - d) (e - d) < B e e) := by
  rintro ⟨h₁, h₂⟩
  have h := loss_alone_of_both_signs B hs e d
  have := hp d
  linarith

/-- The best strength of a correction `d` is `-B e d / B d d`. It removes `(B e d)² / B d d`, and no strength removes more. -/
theorem best_correction_strength (hs : ∀ x y, B x y = B y x) (e d : E) (hd : 0 < B d d) (t : ℝ) :
    B (e + (-(B e d) / B d d) • d) (e + (-(B e d) / B d d) • d) = B e e - B e d ^ 2 / B d d ∧
      B e e - B e d ^ 2 / B d d ≤ B (e + t • d) (e + t • d) := by
  have hne : B d d ≠ 0 := hd.ne'
  have h : ∀ s : ℝ, B (e + s • d) (e + s • d) = B e e + 2 * s * B e d + s ^ 2 * B d d := by
    intro s
    rw [loss_add B hs]
    simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]
    ring
  refine ⟨?_, ?_⟩
  · rw [h]
    field_simp
    ring
  · rw [h]
    have hsq : B e e + 2 * t * B e d + t ^ 2 * B d d - (B e e - B e d ^ 2 / B d d)
        = (t * B d d + B e d) ^ 2 / B d d := by
      field_simp
      ring
    have : 0 ≤ (t * B d d + B e d) ^ 2 / B d d := by positivity
    linarith

/-- One fixed correction `c` for tokens of weight `w`: what is left is the spread of the errors around their mean `μ`, and
the distance of `c` from `μ`. -/
theorem fixed_correction_loss (hs : ∀ x y, B x y = B y x) {ι : Type*} [Fintype ι] (w : ι → ℝ)
    (hw : ∑ i, w i = 1) (e : ι → E) (c : E) :
    ∑ i, w i * B (e i - c) (e i - c)
      = ∑ i, w i * B (e i) (e i) - B (∑ i, w i • e i) (∑ i, w i • e i)
        + B (c - ∑ i, w i • e i) (c - ∑ i, w i • e i) := by
  set μ := ∑ i, w i • e i with hμ
  have hsub : ∀ x y : E, B (x - y) (x - y) = B x x - 2 * B x y + B y y := by
    intro x y
    have h := loss_add B hs x (-y)
    simp only [map_neg, LinearMap.neg_apply, ← sub_eq_add_neg] at h
    rw [h]
    ring
  have hcross : ∑ i, w i * B (e i) c = B μ c := by
    rw [hμ, map_sum, LinearMap.sum_apply]
    simp
  have hexp : ∑ i, w i * B (e i - c) (e i - c)
      = ∑ i, w i * B (e i) (e i) - 2 * ∑ i, w i * B (e i) c + (∑ i, w i) * B c c := by
    rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by rw [hsub]; ring
  rw [hexp, hcross, hw, hsub c μ, hs c μ]
  ring

/-- A fixed correction learned elsewhere helps exactly when it is nearer to the mean error than zero is. -/
theorem fixed_correction_helps_iff (hs : ∀ x y, B x y = B y x) {ι : Type*} [Fintype ι] (w : ι → ℝ)
    (hw : ∑ i, w i = 1) (e : ι → E) (c : E) :
    ∑ i, w i * B (e i - c) (e i - c) < ∑ i, w i * B (e i) (e i) ↔
      B (c - ∑ i, w i • e i) (c - ∑ i, w i • e i) < B (∑ i, w i • e i) (∑ i, w i • e i) := by
  rw [fixed_correction_loss B hs w hw e c]
  constructor <;> intro h <;> linarith

end Quadratic

section Tilt

variable {V ι : Type*} [Fintype V] [Fintype ι]

/-- Adding `b` to the logits of a prediction `q` changes its KL from the target `p` by `log ∑ q exp b - ∑ p b`. That is at
least the gap between what `q` and `p` give to `b`. -/
theorem tilt_change_ge (p q b : V → ℝ) (hq : ∀ v, 0 ≤ q v) (hq1 : ∑ v, q v = 1) :
    ∑ v, (q v - p v) * b v ≤ Real.log (∑ v, q v * Real.exp (b v)) - ∑ v, p v * b v := by
  have hj : Real.exp (∑ v, q v * b v) ≤ ∑ v, q v * Real.exp (b v) := by
    have h := convexOn_exp.map_sum_le (t := univ) (w := q) (p := b) (fun v _ => hq v) hq1 (fun v _ => Set.mem_univ _)
    simpa [smul_eq_mul] using h
  have hl : ∑ v, q v * b v ≤ Real.log (∑ v, q v * Real.exp (b v)) :=
    (Real.le_log_iff_exp_le (lt_of_lt_of_le (Real.exp_pos _) hj)).mpr hj
  have hsplit : ∑ v, (q v - p v) * b v = ∑ v, q v * b v - ∑ v, p v * b v := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun v _ => by ring
  rw [hsplit]
  linarith

/-- Over all tokens, a fixed tilt `b` gains at most what the mean target gives to `b` beyond the mean prediction. -/
theorem fixed_tilt_gain_le (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (p q : ι → V → ℝ) (b : V → ℝ)
    (hq : ∀ i v, 0 ≤ q i v) (hq1 : ∀ i, ∑ v, q i v = 1) :
    -∑ i, w i * (Real.log (∑ v, q i v * Real.exp (b v)) - ∑ v, p i v * b v)
      ≤ ∑ v, (∑ i, w i * p i v - ∑ i, w i * q i v) * b v := by
  have h : ∑ i, w i * ∑ v, (q i v - p i v) * b v
      ≤ ∑ i, w i * (Real.log (∑ v, q i v * Real.exp (b v)) - ∑ v, p i v * b v) :=
    Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (tilt_change_ge (p i) (q i) b (hq i) (hq1 i)) (hw i)
  have hswap : ∑ v, (∑ i, w i * p i v - ∑ i, w i * q i v) * b v = -∑ i, w i * ∑ v, (q i v - p i v) * b v := by
    simp_rw [← Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun v _ => by ring
  rw [hswap]
  linarith

/-- When the mean prediction already equals the mean target, no fixed tilt lowers the KL. -/
theorem no_fixed_tilt_helps (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (p q : ι → V → ℝ) (b : V → ℝ)
    (hq : ∀ i v, 0 ≤ q i v) (hq1 : ∀ i, ∑ v, q i v = 1)
    (hmean : ∀ v, ∑ i, w i * p i v = ∑ i, w i * q i v) :
    0 ≤ ∑ i, w i * (Real.log (∑ v, q i v * Real.exp (b v)) - ∑ v, p i v * b v) := by
  have h := fixed_tilt_gain_le w hw p q b hq hq1
  simp only [hmean, sub_self, zero_mul, Finset.sum_const_zero] at h
  linarith

/-- Multiplying the logits `z` of every token by one strength `s` gains at most `1 - s` times the overconfidence: what the
predictions give to their own logits beyond what the targets give to them. -/
theorem strength_gain_le (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (p q z : ι → V → ℝ) (s : ℝ)
    (hq : ∀ i v, 0 ≤ q i v) (hq1 : ∀ i, ∑ v, q i v = 1) :
    -∑ i, w i * (Real.log (∑ v, q i v * Real.exp ((s - 1) * z i v)) - ∑ v, p i v * ((s - 1) * z i v))
      ≤ (1 - s) * ∑ i, w i * ∑ v, (q i v - p i v) * z i v := by
  have h : ∑ i, w i * ∑ v, (q i v - p i v) * ((s - 1) * z i v)
      ≤ ∑ i, w i * (Real.log (∑ v, q i v * Real.exp ((s - 1) * z i v)) - ∑ v, p i v * ((s - 1) * z i v)) :=
    Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (tilt_change_ge (p i) (q i) (fun v => (s - 1) * z i v) (hq i) (hq1 i)) (hw i)
  have he : ∑ i, w i * ∑ v, (q i v - p i v) * ((s - 1) * z i v)
      = -((1 - s) * ∑ i, w i * ∑ v, (q i v - p i v) * z i v) := by
    simp_rw [Finset.mul_sum]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun v _ => by ring
  rw [he] at h
  linarith

/-- Softening helps only overconfident predictions: without overconfidence no strength below one lowers the KL. -/
theorem softening_needs_overconfidence (w : ι → ℝ) (hw : ∀ i, 0 ≤ w i) (p q z : ι → V → ℝ) (s : ℝ) (hs : s ≤ 1)
    (hq : ∀ i v, 0 ≤ q i v) (hq1 : ∀ i, ∑ v, q i v = 1) (ho : ∑ i, w i * ∑ v, (q i v - p i v) * z i v ≤ 0) :
    0 ≤ ∑ i, w i * (Real.log (∑ v, q i v * Real.exp ((s - 1) * z i v)) - ∑ v, p i v * ((s - 1) * z i v)) := by
  have h := strength_gain_le w hw p q z s hq hq1
  have hn : (1 - s) * ∑ i, w i * ∑ v, (q i v - p i v) * z i v ≤ 0 :=
    mul_nonpos_of_nonneg_of_nonpos (by linarith) ho
  linarith

end Tilt

end Water.Codec
