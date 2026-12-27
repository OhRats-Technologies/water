# Water Lean 4 library

`./scripts/verify_lean.sh` builds the library, rejects any `sorry`, and checks that every
theorem depends only on `propext`, `Classical.choice` and `Quot.sound`. Each module holds
one mathematical topic.

| Module | Content | Main results |
|---|---|---|
| `WaterFill` | Minimizing `sum_v w_v 4^(-b_v)` at mean rate `R`: value `n GM(w) 4^(-R)`, attained at `b_v = R + log_4(w_v / GM w)`; factoring weights give additive bits | `waterfill_weighted_le`, `waterfill_weighted_attains`, `waterfill_prod_le` |
| `ForwardAllocation` | Error rollout `E_{t+1} = g_t E_t + eta_t` unrolls to a water-filling sum with weights from Lipschitz gains | `rollout_closed_form`, `forward_waterfill` |
| `SoftmaxKL` | `KL(p, softmax(log p + Delta)) <= (b - a)^2 / 8` for `Delta_i in [a, b]` | `hoeffding_softmax_kl_bound` |
| `Allocation/Lagrangian` | Everett optimality of per-unit Lagrangian choices over arbitrary operating sets (zero, lossless, RHT, KLT); total rate antitone in the multiplier; independent noise reaches the loss through the Fisher diagonal, so a unit probe measures `tr(F_uu)`; probit route-flip probability, its concave regime `S >= m^2 / 3`, and descent of the majorize-minimize tangent step | `lagrangian_choice_optimal`, `lagrangian_rate_antitone`, `unit_probe_measures_trace`, `probit_mm_step_descends` |
| `Allocation/EnergyDensity` | Rate gaps from energy per parameter; strict gain over uniform; top-k selector margin and flip jump; operator-norm KL certificate | `heterogeneous_strictly_beats_uniform`, `selector_topk_margin_no_flip`, `operator_norm_logit_kl_certificate` |
| `Allocation/NoisyChoice` | Choosing which units get more bits from estimated gains: the loss against any other choice is at most the errors of the estimates where the two differ | `noisy_choice_regret`, `wrong_swap_needs_error` |
| `Codec/Preconditioning` | Shared-scale relative MSE `D + (1 - D) eta^2`; full-row rotation dominates block rotation; scale-bit and KLT-basis optimality; single-stage ECTCQ beats multistage shaping | `full_rotation_equalization_strictly_dominates`, `single_stage_beats_multistage_compounding`, `global_step_ectcq_beats_per_row_scaled` |
| `Codec/OperatingPoints` | KLT versus RHT rule, KKT basis bit width, high-rate ECTCQ step and slope, nonnegative water-filling with pruning, critical pruning budget, lossless promotion | `klt_vs_rht_row_waterfill_iff`, `nonnegative_waterfill_kkt_optimal`, `lossless_promotion_exact_iff` |
| `Codec/TestChannel` | The simulated Gaussian backward test channel at distortion `D`, the rate-loss conversion `D_act / 4^(-R) = 4^Delta`, why coding beats pruning below one bit, and debiased decoding | `test_channel_mse`, `distortion_gap_in_bits`, `pruning_secant_strictly_worse_than_shannon`, `debiased_lagrangian_optimal` |
| `Codec/ErrorFeedback` | With `H = M D M'` the loss of a row's error is the loss of its residual under `D`, and feedback makes that residual the coding error | `feedback_loss_factor`, `feedback_loss_eq_weighted_coding_error` |
| `Codec/BlockRefinement` | Refining block error feedback strictly reduces the residual Schur-complement trace for positive-definite Hessians; per-survivor block feedback is exact inside Viterbi; Schur-weighted rate gap | `schur_refinement_strictly_reduces_trace`, `subblock_strictly_dominates_coarse_block`, `per_survivor_block_feedback_exact` |
| `Codec/ErrorCancellation` | When a second error lowers the loss of a first, its loss alone from runs with both signs, the best strength of a correction, what one fixed correction can gain, and when softening the predictions can help: exact in the quadratic loss, and an upper bound for the KL | `second_error_helps_iff`, `loss_alone_of_both_signs`, `fixed_correction_loss`, `fixed_tilt_gain_le`, `softening_needs_overconfidence` |
| `Codec/ClosedLoop` | A matrix that reads packed inputs and is aimed at the original's state after the layer: the state's error is what the best real matrix leaves plus the coding error against it | `closed_loop_loss`, `closed_loop_target_gain` |
| `Codec/CorrectionLimits` | What two corrections in use do not guarantee: matching the spread of an output costs more error than the best scale, by an exact amount, and aiming at the clean output can lose to the original matrix for a fixed coding error | `spread_matching_excess`, `drift_target_can_lose` |
| `Codec/Coherence` | Errors of many layers: what is the same for every token adds up before it is squared, uncorrelated rest after, and the best scale of a stored output moves towards one as layers add up | `coherent_loss`, `same_push_loss`, `coherent_scale_excess` |
| `Codec/PromptSwitch` | When a prompt decodes whole matrices: past the engine's limit this moves strictly fewer bytes than steps, and up to it steps move less than one extra packed read more | `whole_lt_step_of_limit`, `step_lt_whole_add_packed` |
| `Routing/Calibration` | Bayes risk of soft-boundary routing, unique calibrated posterior, layerwise scale, accumulated error energy, router masking and the routing floor | `calibrated_posterior_unique_minimizer`, `layerwise_scale_attains_bayes_floor`, `router_masking_preserves_mass`, `discontinuous_routing_floor_obstruction` |
| `KV/SealedBitplane` | Block-mean subtraction splits block energy and enters attention in closed form; lookup-free bit-plane decode versus a LUT ceiling; online Viterbi work versus CPTC(L = 10); cross-layer K/V water-filling strictly beats uniform; certified mean-only value fallback and progressive Stage-1 bit-plane key screening | `bms_orthogonal_decomp`, `bitplane_beats_lut_below_threshold`, `kv_heterogeneous_strictly_beats_uniform`, `bms_blockwise_mean_fallback_bound`, `progressive_key_screening_sound` |
| `KV/BitplaneAttention` | Signed bit-plane dot products as XOR plus popcount; bilinear `mma.b1` factorization of query-key products; softmax tail-pruning bounds | `bitplane_xor_popc_dot_exact`, `bitplane_bilinear_mmab1_homomorphism` |
| `Speculative/DraftTree` | Verifying the most likely nodes first keeps the most tokens for a fixed budget | `best_first_tree_is_optimal`, `first_unprofitable_node_is_optimal` |
| `Speculative/ThroughputWall` | When a draft tree beats a chain, acceptance under a geometric model, and the memory-bandwidth ceiling | `tree_strictly_beats_chain_when_branch_exceeds_tail`, `roofline_tps_le_hbm_ceiling` |

Theorems about the archived codecs (spherical tail-biting codes, Walsh lookup tables,
F2BP stage allocation, speculative decoding) are at tag `stcquant-archive` under
`STCQuant/`.
