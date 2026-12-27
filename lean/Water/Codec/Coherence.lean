import Mathlib

/-!
# Coherent and incoherent errors

Every layer adds an error to the state. Split it into the part that is the same for every token and the rest. The rest of
different layers is taken to be uncorrelated, as the errors of separate codings are. Then the constant parts add before
they are squared and the rest adds after. A coder that looks at one layer sees neither: it chooses its scale for one layer,
and the best scale for errors that add up is nearer to one.
-/

namespace Water.Codec

open Finset
open scoped BigOperators

variable {E Ω L : Type*} [AddCommGroup E] [Module ℝ E] [Fintype Ω] [Fintype L]
variable (B : LinearMap.BilinForm ℝ E)

/-- Mean loss over tokens `ω` of weight `w`, for errors `μ l + ξ l ω` of the layers `l`. -/
theorem coherent_loss (w : Ω → ℝ) (hw : ∑ ω, w ω = 1) (μ : L → E) (ξ : L → Ω → E)
    (hmean : ∀ l, ∑ ω, w ω • ξ l ω = 0)
    (hunc : ∀ l m, l ≠ m → ∑ ω, w ω * B (ξ l ω) (ξ m ω) = 0) :
    ∑ ω, w ω * B (∑ l, (μ l + ξ l ω)) (∑ l, (μ l + ξ l ω))
      = B (∑ l, μ l) (∑ l, μ l) + ∑ l, ∑ ω, w ω * B (ξ l ω) (ξ l ω) := by
  classical
  set M := ∑ l, μ l with hM
  have hzero : ∑ ω, w ω • ∑ l, ξ l ω = 0 := by
    simp_rw [Finset.smul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun l _ => hmean l
  have hr : ∑ ω, w ω * B M (∑ l, ξ l ω) = 0 := by
    have h := congrArg (B M) hzero
    simpa [map_sum] using h
  have hl : ∑ ω, w ω * B (∑ l, ξ l ω) M = 0 := by
    have h := congrArg (fun x => B x M) hzero
    simpa [map_sum, LinearMap.sum_apply] using h
  have hd : ∑ ω, w ω * B (∑ l, ξ l ω) (∑ l, ξ l ω) = ∑ l, ∑ ω, w ω * B (ξ l ω) (ξ l ω) := by
    have hexp : ∀ ω, w ω * B (∑ l, ξ l ω) (∑ l, ξ l ω) = ∑ l, ∑ m, w ω * B (ξ l ω) (ξ m ω) := by
      intro ω
      simp only [map_sum, LinearMap.sum_apply, Finset.mul_sum]
      exact Finset.sum_comm
    simp_rw [hexp]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.sum_comm, Finset.sum_eq_single l]
    · intro m _ hne
      exact hunc l m (Ne.symm hne)
    · intro h
      exact absurd (Finset.mem_univ l) h
  have hsplit : ∀ ω, w ω * B (∑ l, (μ l + ξ l ω)) (∑ l, (μ l + ξ l ω))
      = w ω * B M M + w ω * B M (∑ l, ξ l ω) + w ω * B (∑ l, ξ l ω) M
        + w ω * B (∑ l, ξ l ω) (∑ l, ξ l ω) := by
    intro ω
    rw [Finset.sum_add_distrib, ← hM]
    simp only [map_add, LinearMap.add_apply]
    ring
  simp_rw [hsplit]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, hr, hl, hd, ← Finset.sum_mul, hw]
  ring

/-- The same push in each of the layers costs the square of their number. -/
theorem same_push_loss (m : E) :
    B (∑ _l : L, m) (∑ _l : L, m) = (Fintype.card L : ℝ) ^ 2 * B m m := by
  rw [Finset.sum_const, Finset.card_univ, ← Nat.cast_smul_eq_nsmul ℝ]
  simp only [map_smul, LinearMap.smul_apply, smul_eq_mul]
  ring

omit [Fintype L] in
/-- An output of energy `s` is stored with noise `n` and scaled by `a`. What the scale takes away, `(1 - a)² s`, counts
`κ` times when it adds up over layers. The best scale is `κ s / (κ s + n)`. -/
theorem coherent_scale_excess {s n κ : ℝ} (hs : 0 < s) (hn : 0 < n) (hκ : 0 < κ) (a : ℝ) :
    (κ * s * (1 - a) ^ 2 + n * a ^ 2)
        - (κ * s * (1 - κ * s / (κ * s + n)) ^ 2 + n * (κ * s / (κ * s + n)) ^ 2)
      = (κ * s + n) * (a - κ * s / (κ * s + n)) ^ 2 := by
  have h : κ * s + n ≠ 0 := by positivity
  field_simp
  ring

/-- The more the layers add up, the nearer the best scale is to one. -/
theorem coherent_scale_strictMono {s n κ₁ κ₂ : ℝ} (hs : 0 < s) (hn : 0 < n) (h₁ : 0 < κ₁) (h : κ₁ < κ₂) :
    κ₁ * s / (κ₁ * s + n) < κ₂ * s / (κ₂ * s + n) ∧ κ₂ * s / (κ₂ * s + n) < 1 := by
  have h₂ : 0 < κ₂ := h₁.trans h
  have hp₁ : 0 < κ₁ * s + n := by positivity
  have hp₂ : 0 < κ₂ * s + n := by positivity
  constructor
  · rw [div_lt_div_iff₀ hp₁ hp₂]
    have : 0 < (κ₂ - κ₁) * s * n := mul_pos (mul_pos (sub_pos.mpr h) hs) hn
    nlinarith
  · rw [div_lt_one hp₂]
    linarith

end Water.Codec
