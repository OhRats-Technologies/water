import Mathlib

/-!
# Closed-loop targets

A packed model feeds a matrix inputs `X` (one column per token) that already carry the errors of the layers before. Let `Y`
be what the matrix would have to add for the state after it to equal the original's: its own output on clean inputs, and the
errors the state has gathered so far. The matrix `A` with `A X Xᵀ = Y Xᵀ` is the best one in real numbers, and coding
towards `A` with the second moment `X Xᵀ` is coding for the state itself.
-/

namespace Water.Codec

open Matrix

variable {M K T : Type*} [Fintype M] [Fintype K] [Fintype T]

/-- Whatever a coder stores as `W`, the error of the state is what `A` leaves plus the coding error of `W` against `A`. -/
theorem closed_loop_loss (X : Matrix K T ℝ) (Y : Matrix M T ℝ) (A W : Matrix M K ℝ)
    (hA : A * (X * Xᵀ) = Y * Xᵀ) :
    trace ((Y - W * X) * (Y - W * X)ᵀ)
      = trace ((Y - A * X) * (Y - A * X)ᵀ) + trace ((W - A) * (X * Xᵀ) * (W - A)ᵀ) := by
  have horth : (Y - A * X) * Xᵀ = 0 := by
    rw [Matrix.sub_mul, Matrix.mul_assoc, hA, sub_self]
  have hsplit : Y - W * X = (Y - A * X) - (W - A) * X := by
    rw [Matrix.sub_mul]
    abel
  have hc₁ : (Y - A * X) * ((W - A) * X)ᵀ = 0 := by
    rw [Matrix.transpose_mul, ← Matrix.mul_assoc, horth, Matrix.zero_mul]
  have hc₂ : ((W - A) * X) * (Y - A * X)ᵀ = 0 := by
    have h := congrArg Matrix.transpose hc₁
    rwa [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_zero] at h
  have hq : ((W - A) * X) * ((W - A) * X)ᵀ = (W - A) * (X * Xᵀ) * (W - A)ᵀ := by
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  rw [hsplit, Matrix.transpose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub, hc₁, hc₂, hq]
  simp [Matrix.trace_add]

/-- Every quadratic form of a second moment is a sum of squares. -/
theorem moment_loss_nonneg (X : Matrix K T ℝ) (E : Matrix M K ℝ) : 0 ≤ trace (E * (X * Xᵀ) * Eᵀ) := by
  have h : E * (X * Xᵀ) * Eᵀ = (E * X) * (E * X)ᵀ := by
    rw [Matrix.transpose_mul]
    simp only [Matrix.mul_assoc]
  rw [h]
  simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => mul_self_nonneg _

/-- With no coding error the closed-loop target beats the original matrix `W` by exactly their distance under `X Xᵀ`. -/
theorem closed_loop_target_gain (X : Matrix K T ℝ) (Y : Matrix M T ℝ) (A W : Matrix M K ℝ)
    (hA : A * (X * Xᵀ) = Y * Xᵀ) :
    trace ((Y - W * X) * (Y - W * X)ᵀ) - trace ((Y - A * X) * (Y - A * X)ᵀ)
        = trace ((W - A) * (X * Xᵀ) * (W - A)ᵀ) ∧
      trace ((Y - A * X) * (Y - A * X)ᵀ) ≤ trace ((Y - W * X) * (Y - W * X)ᵀ) := by
  have h := closed_loop_loss X Y A W hA
  have hn := moment_loss_nonneg X (W - A)
  constructor <;> linarith

/-- Between two stored matrices, the one coded better against the closed-loop target leaves the better state. -/
theorem closed_loop_order (X : Matrix K T ℝ) (Y : Matrix M T ℝ) (A W₁ W₂ : Matrix M K ℝ)
    (hA : A * (X * Xᵀ) = Y * Xᵀ) :
    trace ((Y - W₁ * X) * (Y - W₁ * X)ᵀ) ≤ trace ((Y - W₂ * X) * (Y - W₂ * X)ᵀ) ↔
      trace ((W₁ - A) * (X * Xᵀ) * (W₁ - A)ᵀ) ≤ trace ((W₂ - A) * (X * Xᵀ) * (W₂ - A)ᵀ) := by
  rw [closed_loop_loss X Y A W₁ hA, closed_loop_loss X Y A W₂ hA]
  constructor <;> intro h <;> linarith

end Water.Codec
