# Fully Invertible Transformer research

This repository investigates exact contextual sequence diffeomorphisms on real-valued tokens. The starting map is the identity-value core of Zhang and Martens’ Orthogonal Self-Attention. The current program includes a full nonlinear determinant for that core, recoverable group actions, independently tested alternatives, and controlled experiments with exact density oracles.

- [Independent mathematical audit, signed value retrieval, and new flow experiments](research/independent_audit/README.md)
- [Next iteration: positive-definite signed attention, full-width retrieval, and CIFAR-10](research/attention_discovery/README.md)
- [Focused iteration on directional attention and natural long-range transfer](research/directional_attention/README.md)
- [Generative normalizing-flow training, release weights, and learning curves](research/generative_flow/README.md)
- [First-iteration manuscript](manuscript/recoverable_harmonic_transport.pdf) and [editable source](manuscript/recoverable_harmonic_transport.md)
- [Complete first-iteration experiment handoff](research/EXPERIMENTS_FIRST_ITERATION.md)
- [Research status and decisions](research/research_log.md)
- [Live specification matrix](research/requirements.md)
- [Theorems and dependency index](research/theorems.md)
- [Candidate registry](research/candidate_registry.json)
- [Primary literature and priority assessment](research/novelty_assessment.md)
- [Independent adversarial review](research/adversarial_review.md)
- [Open mathematical and experimental work](research/next_experiments.md)
- [Full technical record](manuscript/recoverable_attention.pdf) and [editable source](manuscript/recoverable_attention.md)
- [Held-period NOAA wind study](research/noaa_ndbc_wind_results.md)
- [Held-period electricity study](research/uci_electricity_results.md)

## Reproduce

Run from the repository root with the `python311` environment. Experiment modules expose settings as constants. The GPU pilots append one complete result per seed and model, and resume after interruption. Timing claims use the separate benchmark with exclusive GPU access.

```powershell
$python = 'C:/Users/diego/anaconda3/envs/python311/python.exe'
$env:PYTHONUTF8 = '1'
& $python -m experiments.symbolic
& $python -m experiments.stage_a
& $python -m experiments.stage_a_extended
& $python -m experiments.torus_checks
& $python -m experiments.torus_elliptic
& $python -m experiments.phase_teacher_checks
& $python -m experiments.edge_checks
& $python -m experiments.routing_checks
& $python -m experiments.sorted_teacher_checks
& $python -m experiments.context_phase_teacher_checks
& $python -m experiments.radial_pair_checks
& $python -m experiments.projective_pair_checks
& $python -m experiments.spectral_torus_checks
& $python -m experiments.learned_modes_checks
& $python -m experiments.singular_value_transport_checks
& $python -m experiments.gram_spectral_backend_checks
& $python -m experiments.qr_spectral_checks
& $python -m experiments.gram_spectral_precision
& $python -m experiments.gram_adaptive_checks
& $python -m experiments.gram_span_checks
& $python -m experiments.weighted_probe_checks
& $python -m experiments.spline_transport_checks
& $python -m experiments.moving_fibre_spline_checks
& $python -m experiments.contextual_moving_fibre_spline_checks
& $python -m experiments.grouped_moving_fibre_spline_checks
& $python -m experiments.grouped_quadratic_fibre_checks
& $python -m experiments.butterfly_checks
& $python -m experiments.shared_summary_checks
& $python -m experiments.transport_cut_checks
& $python -m experiments.budgeted_fit_checks
& $python -m experiments.weighted_paired_rotation_checks
& $python -m experiments.stage_b_weighted_pair
& $python -m experiments.anchored_budgeted_checks
& $python -m experiments.stage_b_anchored_fit
& $python -m experiments.stage_b_anchored_fixed_gain
& $python -m experiments.anchored_certificate_checks
& $python -m experiments.stage_b_centered_budget
& $python -m experiments.stage_b_exact_angle_budget
& $python -m experiments.pair_polar_transport_checks
& $python -m experiments.pair_polar_production_checks
& $python -m experiments.pair_polar_tail_checks
& $python -m experiments.stage_b_pair_polar
& $python -m experiments.banded_pair_polar_checks
& $python -m experiments.stage_b_banded_pair_polar
& $python -m experiments.guarded_additive_radius_checks
& $python -m experiments.discrete_chamber_matching_checks
& $python -m experiments.grouped_chamber_checks
& $python -m experiments.grouped_chamber_scaling
& $python -m experiments.localized_chamber_transport_checks
& $python -m experiments.localized_chamber_global_context_checks
& $python -m experiments.localized_multiscale_checks
& $python -m experiments.noncompact_quadrant_route_checks
& $python -m experiments.compact_pair_radial_checks
& $python -m experiments.radial_phase_transport_checks
& $python -m experiments.harmonic_phase_density_checks
& $python -m experiments.periodic_mobius_checks
& $python -m experiments.joint_phase_controllability_checks
& $python -m experiments.joint_phase_module_checks
& $python -m experiments.phase_graph_depth_checks
& $python -m experiments.phase_initialization_checks
& $python -m experiments.harmonic_graph_checks
& $python -m experiments.radial_parameter_phase_checks
& $python -m experiments.annular_ambient_control_checks
& $python -m experiments.adaptive_hyperedge_phase_checks
& $python -m experiments.adaptive_hadamard_hyperedge_checks
& $python -m experiments.signed_factor_attention_checks
& $python -m experiments.stage_b_budgeted_flow
& $python -m experiments.stage_b_budgeted_context
& $python -m experiments.precision_paths
& $python -m experiments.expressivity_convergence
& $python -m experiments.roundoff_adversarial
& $python -m experiments.discovery
& $python -m experiments.discovery_v2
& $python -m experiments.stage_bc
& $python -m experiments.stage_e_phase
& $python -m experiments.stage_e_relative
& $python -m experiments.stage_e_sorted
& $python -m experiments.stage_e_context
& $python -m experiments.joint_teacher_checks
& $python -m experiments.stage_e_joint
& $python -m experiments.stage_e_heads
& $python -m experiments.stage_b_directional_gram
& $python -m experiments.stage_b_paired_token_rotation
& $python -m experiments.stage_b_grouped_fibre
& $python -m experiments.stage_b_grouped_quadratic
& $python -m experiments.stage_e_butterfly_density
& $python -m experiments.inverse_quadratic_phase_teacher_checks
& $python -m experiments.stage_e_inverse_quadratic_context
& $python -m experiments.stage_e_mixed_routing
& $python -m experiments.stage_e_phase_moment_routing
& $python -m experiments.stage_e_phase_contrast_routing
& $python -m experiments.phase_polynomial_moment_checks
& $python -m experiments.stage_e_phase_routing_stress
& $python -m experiments.phase_routing_calibration
& $python -m experiments.stage_e_joint_mixed_keys
& $python -m experiments.joint_mixed_orientation_audit
& $python -m experiments.grouped_chamber_teacher_checks
& $python -m experiments.stage_e_grouped_chamber
& $python -m experiments.stage_e_grouped_chamber_intervention
& $python -m experiments.grouped_chamber_signed_ablation
& $python -m experiments.stage_e_chamber_joint_likelihood
& $python -m experiments.anisotropic_chamber_density_checks
& $python -m experiments.stage_e_anisotropic_chamber_likelihood
& $python -m experiments.stage_e_hidden_source_chamber_likelihood
& $python -m experiments.stage_e_noncompact_quadrant_likelihood
& $python -m experiments.stage_e_periodic_phase
& $python -m experiments.phase_graph_teacher_checks
& $python -m experiments.stage_e_phase_graph
& $python -m experiments.stage_e_radial_topology
& $python -m experiments.radial_topology_moment_checks
& $python -m experiments.stage_e_adaptive_hyperedge
& $python -m experiments.stage_e_overlapping_phase_heads
& $python -m experiments.overlapping_phase_diagnostics
& $python -m experiments.overlap_cycle_phase_checks
& $python -m experiments.overlap_cycle_exchange_checks
& $python -m experiments.adaptive_overlap_cycle_checks
& $python -m experiments.pair_metric_cycle_checks
& $python -m experiments.stage_e_pair_metric_density
& $python -m experiments.contextual_pair_metric_checks
& $python -m experiments.stage_e_query_pair_metric
& $python -m experiments.stage_e_role_pair_metric
& $python -m experiments.complementary_pair_recovery_checks
& $python -m experiments.complementary_pair_givens_stress
& $python -m experiments.stage_b_adaptive_cycle_transfer
& $python -m experiments.projected_cycle_moment_checks
& $python -m experiments.projected_cycle_timing_checks
& $python -m experiments.unanchored_cycle_moment_checks
& $python -m experiments.extensive_character_conditioning_checks
& $python -m experiments.extensive_phase_cycle_teacher_checks
& $python -m experiments.extensive_phase_moment_checks
& $python -m experiments.stage_e_extensive_phase_cycle
& $python -m experiments.dyadic_character_phase_checks
& $python -m experiments.dyadic_guard_exponents_checks
& $python -m experiments.stage_e_dyadic_phase
& $python -m experiments.localized_forward_kl_checks
& $python -m experiments.global_rms_radial_checks
& $python -m experiments.stage_e_jena_wind
& $python -m experiments.jena_wind_radius_diagnostic
& $python -m experiments.stage_e_jena_radial
& $python -m experiments.energy_tree_checks
& $python -m experiments.energy_tree_dilation_checks
& $python -m experiments.energy_odds_tree_checks
& $python -m experiments.jena_wind_dependency_decomposition
& $python -m experiments.jena_wind_energy_tree
& $python -m experiments.jena_wind_energy_odds_dilation
& $python -m experiments.jena_energy_composition_diagnostic
& $python -m experiments.stage_e_jena_temporal
& $python -m experiments.stage_e_jena_odds_transformer
& $python -m experiments.jena_phase_after_odds_diagnostic
& $python -m experiments.jena_post_odds_amplitude_diagnostic
& $python -m experiments.jena_post_odds_exact_haar
& $python -m experiments.haar_post_odds_radial_refit_checks
& $python -m experiments.stage_e_jena_haar_residual
& $python -m experiments.jena_post_haar_coupling_audit
& $python -m experiments.jena_temporal_summary_affine_replay
& $python -m experiments.stage_e_jena_signed_radial
& $python -m experiments.stage_e_jena_fused_radial
& $python -m experiments.noaa_ndbc_confirmation_checks
& $python -m experiments.noaa_ndbc_replay_audit
& $python -m experiments.plot_noaa_confirmation
& $python -c 'from pathlib import Path; from experiments import recoverable_metric_receiver_checks as audit; audit.OUTPUT = Path("tmp/receiver_rerun.json"); audit.OUTPUT.parent.mkdir(exist_ok=True); audit.run()'
& $python -c 'from pathlib import Path; from experiments import guarded_metric_shear_checks as audit; audit.OUTPUT = Path("tmp/guarded_receiver_rerun.json"); audit.OUTPUT.parent.mkdir(exist_ok=True); audit.run()'
& $python -m experiments.signed_fibre_transport_checks
& $python -m experiments.signed_fibre_gauge_learning
& $python -m experiments.signed_fibre_role_reachability
& $python -m experiments.stage_e_curved_signed_wind
& $python -m experiments.uci_electricity_release_checks
& $python -m experiments.uci_electricity_data
& $python -m experiments.stage_e_uci_electricity
& $python -m experiments.uci_electricity_replay_audit_v2
& $python -m experiments.plot_electricity_confirmation
& $python -m experiments.stage_d_sparse_banded_pair_polar
& $python -m experiments.stage_d_sparse_banded_fit
& $python -m experiments.stage_d_triangular_banded_fit
& $python -m experiments.sparse_banded_rank_diagnostics
& $python -m experiments.normalized_attention_cut_rank
& $python -m experiments.triangular_banded_pair_checks
& $python -m experiments.quadratic_inverse_knot_checks
& $python -m experiments.recoverable_receiver_latent_tags
& $python -m experiments.sparse_banded_guard_matching
& $python -m experiments.uci_electricity_rounding_attribution
& $python -m experiments.uci_electricity_mixed_cuda_audit
& $python -m experiments.carrier_triangular_checks
& $python -m experiments.receiver_response_checks
& $python -m experiments.routing_capacity_checks
& $python -m experiments.stage_d_signed_carrier_fit
& $python -m experiments.stage_d_rotating_carrier_fit
& $python -m experiments.signed_carrier_modulation_ablation
& $python -m experiments.plot_signed_carrier_image
& $python -m experiments.cross_site_prsa_data
& $python -m experiments.cross_site_prsa_fit
& $python -m experiments.cross_site_prsa_confirmation_checks
& $python -m experiments.cross_site_prsa_replay
& $python -m experiments.plot_cross_site_prsa_confirmation
& $python -m experiments.orthogonal_anchor_checks
& $python -m experiments.multirow_chart_checks
& $python -m experiments.large_motion_checks
& $python -m experiments.stage_d_anchor_capacity_fit
& $python -m experiments.stage_d_multi_companion_fit
& $python -m experiments.stage_d_anchor_motion_fit
& $python -m experiments.anchor_capacity_image_diagnostics
& $python -m experiments.plot_anchor_capacity_image
& $python -m experiments.anchor_likelihood_ceiling
& $python -m experiments.anchor_likelihood_ceiling_shared
& $python -m experiments.ball_companion_audit
& $python -m experiments.stage_d_ball_companion_fit
& $python -m experiments.stage_d_fourth_norm_companion_fit
& $python -m experiments.stage_d_ball_companion_late
& $python -m experiments.ball_companion_image_diagnostics
& $python -m experiments.plot_ball_companion
& $python -m experiments.fourth_norm_companion_audit
& $python -m experiments.copula_teacher_checks
& $python -m experiments.copula_teacher_quadrature
& $python -m experiments.copula_teacher_raw_donor
& $python -m experiments.joint_angular_checks
& $python -m experiments.query_specific_station_routing
& $python -m experiments.query_specific_station_routing_untied
& $python -m experiments.companion_character_audit
& $python -m experiments.stage_d_companion_characters
& $python -m experiments.companion_character_image_diagnostics
& $python -m experiments.mixed_harmonic_teacher_checks
& $python -m experiments.mixed_plane_recovery_checks
& $python -m experiments.mixed_plane_recovery_whitening
& $python -m experiments.mixed_companion_harmonic_checks
& $python -m experiments.stage_d_equal_angle_companion
& $python -m experiments.companion_kernel_checks
& $python -m experiments.companion_kernel_character_checks
& $python -m experiments.stage_d_fused_companion_replay
& $python -m experiments.stage_d_fused_companion_characters
& $python -m experiments.fused_companion_checkpoint_audit
& $python -m experiments.plot_companion_characters
& $python -m experiments.natural_plane_independent_checks
& $python -m experiments.natural_companion_plane_probe
& $python -m experiments.natural_companion_plane_line_search
& $python -m experiments.mixed_score_screen_audit
& $python -m experiments.learned_companion_frame_checks
& $python -m experiments.stage_d_adaptive_companion_planes
& $python -m experiments.adaptive_companion_plane_diagnostics
& $python -m experiments.contextual_companion_frame_checks
& $python -m experiments.moving_companion_planes_checks
& $python -m experiments.stage_d_contextual_companion_planes
& $python -m experiments.plot_adaptive_companion_planes
& $python -m experiments.stage_d_mnist_companion_frames
& $python -m experiments.mnist_companion_frame_interventions
& $python -m experiments.fused_contextual_frame_checks
& $python -m experiments.fused_contextual_frame_guard_check
& $python -m experiments.rounded_torus_guard_checks
& $python -m experiments.stage_d_mnist_fused_contextual_frame
& $python -m experiments.mnist_fused_contextual_frame_checkpoint_audit
& $python -m experiments.compactified_context_checks
& $python -m experiments.stage_d_mnist_compactified_companion
& $python -m experiments.mnist_compactified_companion_interventions
& $python -m experiments.radial_angle_joint_teacher_checks
& $python -m experiments.radial_angle_joint_teacher_bias
& $python -m experiments.plot_mnist_companion_transfers
& $python -m experiments.cross_site_naps_screen
& $python -m experiments.cross_site_naps_fit
& $python -m experiments.cross_site_naps_confirmation_checks
& $python -m experiments.plot_cross_site_naps_confirmation
& $python -m experiments.noaa_ndbc_data
& $python -m experiments.stage_d_mnist
& $python -m experiments.stage_d_mnist_extension
& $python -m experiments.stage_d_mnist_spectral
& $python -m experiments.stage_d_fashion
& $python -m experiments.stage_d_gram_lift
& $python -m experiments.gram_lift_usage
& $python -m experiments.trained_gram_lift_jacobians
& $python -m experiments.stage_d_gram_followup
& $python -m experiments.stage_d_paired_exchange
& $python -m experiments.stage_d_grouped_fibre
& $python -m experiments.stage_d_wall_budget
& $python -m experiments.stage_d_positional_spline
& $python -m experiments.pair_polar_image_occupancy
& $python -m experiments.stage_d_pair_polar
& $python -m experiments.stage_d_kmnist
& $python -m experiments.stage_d_banded_pair_polar
& $python -m experiments.banded_image_diagnostics
& $python -m experiments.stage_d_fused_direct
& $python -m experiments.stage_d_feature_backend
& $python -m experiments.stage_d_compact_radial
& $python -m experiments.compact_radial_image_diagnostics
& $python -m experiments.stage_d_radial_phase
& $python -m experiments.stage_d_compact_radial_queries
& $python -m experiments.stage_d_periodic_phase
& $python -m experiments.stage_d_harmonic_feature_edges
& $python -m experiments.stage_d_grouped_chamber
& $python -m experiments.grouped_chamber_image_diagnostics
& $python -m experiments.plot_chamber_progress
& $python -m experiments.plot_anisotropic_likelihood
& $python -m experiments.plot_phase_depth_and_hyperedges
& $python -m experiments.plot_extensive_phase_and_jena
& $python -m experiments.plot_adaptive_cycle_and_jena
& $python -m experiments.plot_pair_metric_and_haar
& $python -m experiments.plot_learned_metric_and_signed_wind
& $python -m experiments.trained_pair_polar_precision
& $python -m experiments.plot_pair_polar_comparison
& $python -m experiments.trained_extension_jacobians
& $python -m experiments.trained_fit_precision
& $python -m experiments.plot_development
& $python -m experiments.summarize
& $python -m experiments.plot_results
& $python -m experiments.benchmark
& $python -m experiments.benchmark_later
& $python -m experiments.benchmark_gram_lift
& $python -m experiments.benchmark_spectral_factorizations
& $python -m experiments.benchmark_fit_stacks
& $python -m experiments.benchmark_captured_training
& $python -m experiments.benchmark_fused_knots
& $python -m experiments.benchmark_fused_quadratic
& $python -m experiments.feature_rqs_vjp_checks
& $python -m experiments.feature_rqs_offline_compile
& $python -m experiments.benchmark_fused_feature_rqs
& $python -m experiments.benchmark_pair_polar_stacks
& $python -m experiments.benchmark_harmonic_feature_edges
& $python -m experiments.benchmark_overlap_cycle_cuda
& $python -m experiments.benchmark_overlap_cycle_capture
& $python -m experiments.benchmark_overlap_cycle_updates
& $python -m experiments.benchmark_adaptive_overlap_cycle_cuda
& $python -m experiments.benchmark_pair_metric_cycle
& $python -m experiments.benchmark_fused_adaptive_overlap_cycle_tape
& $python -m experiments.fused_cycle_vjp_local_checks
& $python -m experiments.verify_artifacts
```

Stage A and pilot training used PyTorch 2.11.0+cu130, NumPy 1.26.4, SciPy 1.14.1 and SymPy 1.14.0 on Windows. The accelerator was a 6 GB RTX 4050 Laptop GPU. The fused RQS pilot used Triton 3.4.0, and the shared spline implementation defaults to native PyTorch. The image studies verify archive checksums for MNIST, Fashion-MNIST and Kuzushiji-MNIST. Training writes local model checkpoints, and official-test studies save fixed-seed sample grids. [Lean checks and scope](proofs/formal/README.md) · [Runtime study](research/runtime_graphs.md)

For an independent timing rerun, set the benchmark module's `OUTPUT` to a new result path before calling its entry point. The new GPU timing modules protect their archived output files.

The extensive cycle and dyadic studies isolate linear-work joint phase updates and controlled length transfer. The independent wind test and development follow-up retain a held likelihood gap to coupling. The localized exact controls supply a forward-KL existence result with a finite base-entropy criterion. [Cycle results](research/extensive_phase_cycle_protocol.md) · [Dyadic results](research/dyadic_phase_learning_protocol.md) · [Real wind](research/jena_wind_protocol.md) · [Localized proof](proofs/derivations/localized_forward_kl.md) · [CUDA replay](proofs/derivations/overlap_cycle_cuda_capture.md)

The radius-adaptive cycle reduces held supervised state error with a length-uniform conditioning proof and costs more in eager GPU execution. On reused Jena development, a train-only temporal chart and seven-parameter energy-odds map greatly improve the reference likelihood. The matched joint residual offers no detectable advantage over its local control and trails coupling with the same prefix. The protocols document the untouched fresh-cohort gate and per-seed resumption after a CUDA upload failure. [Adaptive transfer and timing](research/adaptive_cycle_stage_b_results.md) · [Temporal comparison](research/jena_temporal_protocol.md) · [Odds comparison](research/jena_odds_transformer_protocol.md)

The shared-pair phase metric reduces the exact adaptive solve to elementwise ratios. Its changed-layout density advantage holds on a controlled teacher at unseen lengths. A separate taped CUDA solver accelerates the general cyclic lift with stable tested gradients. The exact Haar-odds prefix brings adjacent direct phase fits near dense spline coupling on reused Jena development, while linear coupling with the same prefix still leads. [Pair metric proof](proofs/derivations/pair_metric_cycle_phase.md) · [Density transfer](research/pair_metric_density_protocol.md) · [Fused general solve](proofs/derivations/fused_adaptive_overlap_cycle.md) · [Shared Haar controls](research/jena_haar_residual_protocol.md)

Role-separated learned metrics restore donor-swap transfer on the controlled phase teacher. Complementary moments can also identify the hidden physical pairs within that fixed lattice. In a separate real experiment, the fused signed radial model scores near linear coupling after eight matched training seconds on reused Jena development. NOAA buoy training and development data are prepared and audited for an independent comparison. [Role metric](research/role_metric_density_protocol.md) · [Latent pairing](proofs/derivations/complementary_pair_recovery.md) · [Fused signed residual](research/jena_fused_radial_protocol.md) · [NOAA provenance](research/noaa_ndbc_wind_data_protocol.md)

To render the manuscript from the repository root, use `pandoc manuscript/recoverable_attention.md --from markdown+tex_math_single_backslash --pdf-engine=pdflatex --output manuscript/recoverable_attention.pdf`.
