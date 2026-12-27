import Mathlib

/-!
# Choosing from noisy gains

Some units get more bits. The gain `g i` of a unit is known only through an estimate `h i` from a sample of text. A choice
`S` that is best for the estimate is compared with any other `T` of the same cost.
-/

namespace Water.Allocation

open Finset

variable {ι : Type*} [DecidableEq ι]

/-- What the choice from the estimate loses is at most the errors of the units the two choices disagree on. Units that both
take, or both leave, do not count however wrong their estimates are. -/
theorem noisy_choice_regret (g h : ι → ℝ) (S T : Finset ι) (hS : ∑ i ∈ T, h i ≤ ∑ i ∈ S, h i) :
    ∑ i ∈ T, g i - ∑ i ∈ S, g i ≤ ∑ i ∈ T \ S, |g i - h i| + ∑ i ∈ S \ T, |g i - h i| := by
  have hg : ∑ i ∈ T, g i - ∑ i ∈ S, g i = ∑ i ∈ T \ S, g i - ∑ i ∈ S \ T, g i :=
    (Finset.sum_sdiff_sub_sum_sdiff (s₁ := S) (s₂ := T) (f := g)).symm
  have hh : ∑ i ∈ T, h i - ∑ i ∈ S, h i = ∑ i ∈ T \ S, h i - ∑ i ∈ S \ T, h i :=
    (Finset.sum_sdiff_sub_sum_sdiff (s₁ := S) (s₂ := T) (f := h)).symm
  have h₁ : ∑ i ∈ T \ S, g i - ∑ i ∈ T \ S, h i ≤ ∑ i ∈ T \ S, |g i - h i| := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun i _ => le_abs_self _
  have h₂ : ∑ i ∈ S \ T, h i - ∑ i ∈ S \ T, g i ≤ ∑ i ∈ S \ T, |g i - h i| := by
    rw [← Finset.sum_sub_distrib]
    exact Finset.sum_le_sum fun i _ => by rw [abs_sub_comm]; exact le_abs_self _
  linarith

omit [DecidableEq ι] in
/-- A better choice `T` takes a unit that `S` leaves only if the estimates of the two are wrong by more than what the
estimate sees between them. -/
theorem wrong_swap_needs_error (g h : ι → ℝ) {i j : ι} (hg : g i < g j) :
    h i - h j < |g i - h i| + |g j - h j| := by
  have h₁ := neg_abs_le (g i - h i)
  have h₂ := le_abs_self (g j - h j)
  linarith

end Water.Allocation
