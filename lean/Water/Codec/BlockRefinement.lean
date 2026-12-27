import Mathlib.LinearAlgebra.Matrix.PosDef
import Mathlib.LinearAlgebra.Matrix.Trace
import Water.Codec.ErrorFeedback
import Water.Allocation.EnergyDensity

/-!
# Block Refinement and Per-Survivor Pair Feedback

Refining a coarse block feedback partition (such as `BLOCK = 128` in Trellis2D) into
finer sequential blocks (such as `BLOCK = 32` MMA lane groups, or `BLOCK = 2` pairs
tracked per Viterbi survivor state) strictly reduces the Schur-complement trace
whenever cross-block correlations are nonzero, without changing the stored format
or any inference kernel.
-/

namespace Water.Codec

open Matrix

/-- Refining a two-block matrix by taking the Schur complement `C - Bᵀ P B` reduces
    the sum of diagonal-block traces by exactly `trace (Bᵀ P B)`. -/
theorem schur_trace_eq {α β : Type*} [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (A : Matrix α α ℝ) (B : Matrix α β ℝ) (C : Matrix β β ℝ) (P : Matrix α α ℝ) :
    trace A + trace (C - Bᵀ * P * B) = (trace A + trace C) - trace (Bᵀ * P * B) := by
  rw [trace_sub]
  ring

/-- Each diagonal entry of `Bᵀ * P * B` is the quadratic form of column `j` of `B` under `P`. -/
private lemma diag_conj_eq {α β : Type*} [Fintype α] [Fintype β]
    (P : Matrix α α ℝ) (B : Matrix α β ℝ) (j : β) :
    (Bᵀ * P * B) j j = (fun i => B i j) ⬝ᵥ (P *ᵥ (fun i => B i j)) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.mulVec, dotProduct]
  calc
    ∑ k, (∑ i, B i j * P i k) * B k j
        = ∑ k, ∑ i, B i j * (P i k * B k j) := by
          refine Finset.sum_congr rfl fun k _ => ?_
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun i _ => ?_
          ring
    _ = ∑ i, ∑ k, B i j * (P i k * B k j) := Finset.sum_comm
    _ = ∑ i, B i j * ∑ k, P i k * B k j := by
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [← Finset.mul_sum]

/-- For any positive semidefinite matrix `P`, `trace (Bᵀ * P * B) ≥ 0`. -/
theorem trace_conj_nonneg {α β : Type*} [Fintype α] [Fintype β]
    (P : Matrix α α ℝ) (hP : ∀ v : α → ℝ, 0 ≤ v ⬝ᵥ (P *ᵥ v))
    (B : Matrix α β ℝ) :
    0 ≤ trace (Bᵀ * P * B) := by
  rw [Matrix.trace]
  refine Finset.sum_nonneg fun j _ => ?_
  simp only [Matrix.diag_apply, diag_conj_eq]
  exact hP (fun i => B i j)

/-- For any positive definite matrix `P` and nonzero coupling `B`, `trace (Bᵀ * P * B) > 0`. -/
theorem trace_conj_pos_of_posDef {α β : Type*} [Fintype α] [Fintype β]
    (P : Matrix α α ℝ) (hP : ∀ v : α → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (P *ᵥ v))
    (B : Matrix α β ℝ) (hB : B ≠ 0) :
    0 < trace (Bᵀ * P * B) := by
  have hne : ∃ i j, B i j ≠ 0 := by
    by_contra hall
    push Not at hall
    exact hB (Matrix.ext fun i j => hall i j)
  rcases hne with ⟨i₀, j₀, hij⟩
  have hcol_ne : (fun i => B i j₀) ≠ 0 := by
    intro h0
    exact hij (congrFun h0 i₀)
  have hnonneg : ∀ j : β, 0 ≤ (Bᵀ * P * B) j j := by
    intro j
    rw [diag_conj_eq]
    by_cases hv : (fun i => B i j) = 0
    · simp [hv]
    · exact le_of_lt (hP _ hv)
  have hpos : 0 < (Bᵀ * P * B) j₀ j₀ := by
    rw [diag_conj_eq]
    exact hP _ hcol_ne
  rw [Matrix.trace]
  exact Finset.sum_pos' (fun j _ => by simp only [Matrix.diag_apply]; exact hnonneg j)
    ⟨j₀, Finset.mem_univ j₀, by simp only [Matrix.diag_apply]; exact hpos⟩

/-- Refining a coarse block into two sequential feedback blocks strictly reduces the
    Schur-complement trace whenever the cross-block coupling `B` is nonzero. -/
theorem schur_refinement_strictly_reduces_trace {α β : Type*}
    [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (A : Matrix α α ℝ) (B : Matrix α β ℝ) (C : Matrix β β ℝ) (P : Matrix α α ℝ)
    (hP : ∀ v : α → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (P *ᵥ v))
    (hB : B ≠ 0) :
    trace A + trace (C - Bᵀ * P * B) < trace A + trace C := by
  rw [schur_trace_eq]
  linarith [trace_conj_pos_of_posDef P hP B hB]

/-- Under isotropic per-block coding error variance `σ² > 0`, refining a coarse block
    with nonzero cross-block coupling `B` strictly lowers expected Hessian loss. -/
theorem subblock_strictly_dominates_coarse_block {α β : Type*}
    [Fintype α] [Fintype β] [DecidableEq α] [DecidableEq β]
    (σ2 : ℝ) (hσ : 0 < σ2)
    (A : Matrix α α ℝ) (B : Matrix α β ℝ) (C : Matrix β β ℝ) (P : Matrix α α ℝ)
    (hP : ∀ v : α → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (P *ᵥ v))
    (hB : B ≠ 0) :
    σ2 * (trace A + trace (C - Bᵀ * P * B)) < σ2 * (trace A + trace C) := by
  exact mul_lt_mul_of_pos_left (schur_refinement_strictly_reduces_trace A B C P hP hB) hσ

/-- Block-wise residual identity for any block size `b` (including `b = 2` pairs in
    Per-Survivor Feedback Viterbi and `b = 32` MMA warp lanes). -/
theorem block_feedback_residual_eq {m b : ℕ}
    (M : Fin m → Fin m → Matrix (Fin b) (Fin b) ℝ)
    (hdiag : ∀ k, M k k = 1)
    (hupper : ∀ j k, k < j → M j k = 0)
    (x y : Fin m → Fin b → ℝ) (k : Fin m) :
    (∑ j : Fin m, (x j - y j) ᵥ* M j k) =
      (x k + ∑ j ∈ Finset.univ.filter (· < k), (x j - y j) ᵥ* M j k) - y k := by
  have hsplit : (∑ j : Fin m, (x j - y j) ᵥ* M j k)
      = (∑ j ∈ Finset.univ.filter (· < k), (x j - y j) ᵥ* M j k)
        + ∑ j ∈ Finset.univ.filter (fun j => ¬ j < k), (x j - y j) ᵥ* M j k := by
    rw [Finset.sum_filter_add_sum_filter_not]
  have hlast : ∑ j ∈ Finset.univ.filter (fun j => ¬ j < k), (x j - y j) ᵥ* M j k = x k - y k := by
    rw [Finset.sum_eq_single k]
    · rw [hdiag, Matrix.vecMul_one]
    · intro j hj hne
      have hk : k < j := lt_of_le_of_ne (not_lt.mp (Finset.mem_filter.mp hj).2) (Ne.symm hne)
      rw [hupper j k hk, Matrix.vecMul_zero]
    · intro h
      exact absurd (Finset.mem_filter.mpr ⟨Finset.mem_univ k, lt_irrefl k⟩) h
  rw [hsplit, hlast]
  ext c
  simp only [Pi.add_apply, Pi.sub_apply]
  ring

/-- Exact additive path-cost decomposition for Per-Survivor Block-`b` Feedback Viterbi:
    the whole-lane quadratic loss under block-diagonal pivots `D k` equals the sum over
    steps `k` of the shifted-target quadratic loss `(z k - y k)ᵀ D k (z k - y k)`. -/
theorem per_survivor_block_feedback_exact {m b : ℕ}
    (M : Fin m → Fin m → Matrix (Fin b) (Fin b) ℝ)
    (D : Fin m → Matrix (Fin b) (Fin b) ℝ)
    (hdiag : ∀ k, M k k = 1)
    (hupper : ∀ j k, k < j → M j k = 0)
    (x y : Fin m → Fin b → ℝ) :
    (∑ k : Fin m, (∑ j : Fin m, (x j - y j) ᵥ* M j k) ⬝ᵥ (D k *ᵥ (∑ j : Fin m, (x j - y j) ᵥ* M j k))) =
      ∑ k : Fin m,
        let z := x k + ∑ j ∈ Finset.univ.filter (· < k), (x j - y j) ᵥ* M j k
        (z - y k) ⬝ᵥ (D k *ᵥ (z - y k)) := by
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [block_feedback_residual_eq M hdiag hupper x y k]

/-- Exact Schur-weighted KKT rate shift: when `PS-B2` feedback scales each unit `u`'s
    effective distortion energy by its Schur trace ratio `γ u > 0`, the optimal rate gap
    between units `i` and `j` shifts by exactly `(1/2) * log₂(γ i / γ j)` relative to
    the pre-feedback allocation. -/
theorem schur_weighted_rate_gap {ι : Type*} [Fintype ι]
    (N E γ c : ι → ℝ) (R_bar : ℝ) (i j : ι)
    (hN : ∀ u, 0 < N u) (hE : ∀ u, 0 < E u) (hγ : ∀ u, 0 < γ u) (hc : ∀ u, 0 < c u) :
    Water.Allocation.EnergyDensity.kktRate N (fun u => γ u * E u) c R_bar i -
      Water.Allocation.EnergyDensity.kktRate N (fun u => γ u * E u) c R_bar j =
      (Water.Allocation.EnergyDensity.kktRate N E c R_bar i -
        Water.Allocation.EnergyDensity.kktRate N E c R_bar j) +
        (1 / 2 : ℝ) * Real.logb 2 (γ i / γ j) := by
  have hγE : ∀ u, 0 < γ u * E u := fun u => mul_pos (hγ u) (hE u)
  rw [Water.Allocation.EnergyDensity.energy_per_param_rate_gap N (fun u => γ u * E u) c R_bar i j hN hγE hc,
      Water.Allocation.EnergyDensity.energy_per_param_rate_gap N E c R_bar i j hN hE hc]
  have hdens :
      Water.Allocation.EnergyDensity.energyDensity N (fun u => γ u * E u) c i /
        Water.Allocation.EnergyDensity.energyDensity N (fun u => γ u * E u) c j =
      (Water.Allocation.EnergyDensity.energyDensity N E c i /
        Water.Allocation.EnergyDensity.energyDensity N E c j) *
        (γ i / γ j) := by
    unfold Water.Allocation.EnergyDensity.energyDensity
    have hNi := (hN i).ne'
    have hNj := (hN j).ne'
    have hEj := (hE j).ne'
    have hγj := (hγ j).ne'
    have hcj := (hc j).ne'
    field_simp [hNi, hNj, hEj, hγj, hcj]
  rw [hdens]
  have hpos1 : 0 < Water.Allocation.EnergyDensity.energyDensity N E c i /
      Water.Allocation.EnergyDensity.energyDensity N E c j := by
    unfold Water.Allocation.EnergyDensity.energyDensity
    exact div_pos (div_pos (mul_pos (hE i) (hc i)) (hN i)) (div_pos (mul_pos (hE j) (hc j)) (hN j))
  have hpos2 : 0 < γ i / γ j := div_pos (hγ i) (hγ j)
  rw [Real.logb_mul hpos1.ne' hpos2.ne']
  ring

end Water.Codec
