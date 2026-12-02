import json
import math
from pathlib import Path


ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "experiments" / "results"
COMPLETE_STUDIES = {
    "stage_bc_pilot_v1": 75,
    "stage_e_phase_v1": 21,
    "stage_e_relative_v1": 15,
    "stage_e_sorted_v1": 18,
    "stage_e_context_v1": 15,
    "stage_e_joint_v1": 15,
    "stage_e_heads_v1": 18,
    "stage_d_mnist_v1": 12,
    "stage_d_mnist_extension_v1": 9,
    "stage_d_mnist_spectral_v1": 12,
    "stage_d_fashion_v1": 9,
    "stage_b_directional_gram_v1": 12,
    "stage_b_budgeted_flow_v1": 9,
    "stage_b_budgeted_context_v1": 9,
    "stage_b_weighted_pair_v1": 6,
    "stage_b_anchored_fit_v1": 9,
    "stage_b_anchored_fixed_gain_v1": 3,
    "stage_b_centered_budget_v1": 9,
    "stage_b_exact_angle_budget_v1": 9,
    "stage_b_grouped_fibre_v1": 9,
    "stage_b_grouped_quadratic_v1": 9,
    "stage_b_paired_token_rotation_v1": 15,
    "stage_d_gram_lift_v1": 18,
    "stage_d_gram_followup_v1": 15,
    "stage_d_paired_exchange_v1": 9,
    "stage_d_grouped_fibre_v1": 9,
    "stage_d_wall_budget_v1": 6,
    "stage_d_positional_spline_v1": 12,
    "stage_d_pair_polar_v1": 12,
    "stage_d_pair_polar_wall_v1": 12,
    "stage_d_kmnist_v1": 12,
    "stage_d_banded_pair_polar_v1": 21,
    "stage_d_fused_direct_v1": 15,
    "stage_d_feature_backend_update_v1": 12,
    "stage_d_feature_backend_time_v1": 12,
    "stage_d_compact_radial_update_v1": 18,
    "stage_d_compact_radial_time_v1": 18,
    "stage_d_radial_phase_time_v1": 15,
    "stage_d_compact_radial_queries_update_v1": 9,
    "stage_d_compact_radial_queries_time_v1": 9,
    "stage_d_periodic_phase_time_v1": 15,
    "stage_d_harmonic_feature_edges_time_v1": 18,
    "stage_d_grouped_chamber_update_v1": 15,
    "stage_d_grouped_chamber_time_v1": 15,
    "stage_e_butterfly_density_v1": 15,
    "stage_e_inverse_quadratic_context_v1": 15,
    "stage_e_mixed_routing_v1": 18,
    "stage_e_phase_moment_routing_v1": 21,
    "stage_e_phase_contrast_routing_v1": 18,
    "stage_e_phase_routing_stress_v1": 36,
    "stage_e_joint_mixed_keys_v1": 12,
    "stage_e_grouped_chamber_v1": 36,
    "stage_e_grouped_chamber_intervention_v1": 9,
    "stage_e_chamber_joint_likelihood_v1": 9,
}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_finite(value):
    if isinstance(value, float):
        assert math.isfinite(value)
    if isinstance(value, dict):
        for item in value.values():
            assert_finite(item)
    if isinstance(value, list):
        for item in value:
            assert_finite(item)


def verify_new_audits():
    certificate = load_json(RESULTS / "anchored_certificate_checks.json")
    assert len(certificate["cases"]) == 30
    assert certificate["padding_state_max_error"] < 1e-12 and certificate["padding_determinant_error"] < 1e-10
    for row in certificate["cases"]:
        maximum = math.exp(row["angle_budget"])
        assert row["forward_spectral_norm"] <= maximum and row["inverse_spectral_norm"] <= maximum
    for name in ("pair_polar_transport_checks.json", "pair_polar_production_checks.json"):
        audit = load_json(RESULTS / name)
        assert_finite(audit)
        cases = audit["fp64"] if "fp64" in audit else audit["cases"]
        assert len(cases) == (11 if "fp64" in audit else 9)
        for row in cases.values():
            for key in ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                        "inverse_logdet_error", "inverse_jacobian_product_error"):
                assert row[key] < 1e-10, (name, key)
    pair_fit = load_json(RESULTS / "stage_b_pair_polar_v1.json")
    assert len(pair_fit["rows"]) == 9
    assert len({(row["seed"], row["model"]) for row in pair_fit["rows"]}) == 9
    assert_finite(pair_fit)
    for row in pair_fit["rows"]:
        for scope in ("same_length", "double_length"):
            assert row[scope]["relative_roundtrip"] < 1e-4
            assert row[scope]["relative_independent_roundtrip"] < 1e-4
    banded = load_json(RESULTS / "banded_pair_polar_checks.json")
    assert len(banded["jacobians"]) == 8 and banded["single_band_parity_error"] == 0
    assert [banded["remote_rank"][name]["rank"] for name in ("1x3", "2x3", "3x3", "2x2")] == [3, 6, 9, 2]
    assert_finite(banded)
    for row in banded["jacobians"].values():
        assert row["forward_logdet_error"] < 1e-10 and row["independent_inverse_logdet_error"] < 1e-10
    band_fit = load_json(RESULTS / "stage_b_banded_pair_polar_v1.json")
    assert len(band_fit["rows"]) == len({(row["seed"], row["model"]) for row in band_fit["rows"]}) == 9
    assert_finite(band_fit)
    for row in band_fit["rows"]:
        for scope in ("heldout", "transfer"):
            assert row[scope]["roundtrip_relative_error"] < 1e-4
            assert row[scope]["independent_roundtrip_relative_error"] < 1e-4
    tails = load_json(RESULTS / "pair_polar_tail_checks.json")
    assert tails["mask_invariant"] and tails["other_token_influence_max"] == tails["logdet_influence_max"] == 0
    assert 0.97 < tails["analytical_total_variation_lower_bound"] < 1
    precision = load_json(RESULTS / "trained_pair_polar_precision.json")["records"]
    assert len(precision) == len({(row["model"], row["dtype"], row["layers"]) for row in precision}) == 48
    assert_finite(precision)
    for row in precision:
        if row["layers"] == 4 and row["dtype"] == "torch.float32":
            assert row["state_roundtrip_inverse_forward"] < 1e-4 and row["state_roundtrip_forward_inverse"] < 1e-4
    capture = load_json(RESULTS / "benchmark_captured_training_cuda_20261202T194609Z.json")
    assert len(capture["records"]) == 4
    assert_finite(capture)
    for row in capture["records"]:
        assert max(row["equivalence"]["loss_absolute_error"]) < 1e-6
        assert max(row["equivalence"]["parameter_max_error_excluding_softmax_key_bias"]) < 1e-4
        assert row["equivalence"]["optimizer_step_counters"] == [6]
    fused = load_json(RESULTS / "benchmark_fused_knots_cuda_20261202T195217Z.json")
    assert len(fused["four_block_updates"]) == 4 and len(fused["scalar_knot_parity"]) == 16
    assert_finite(fused)
    for row in fused["scalar_knot_parity"]:
        assert row["knot_error"] < 2e-6 and row["vjp_error"] < 5e-6
    for row in fused["four_block_updates"]:
        assert max(row["six_update_loss_errors"]) < 1e-4
        assert row["flow_equivalence"]["roundtrip"] < 2e-4
        assert row["flow_equivalence"]["logdet_closure"] < 4e-3
    radius = load_json(RESULTS / "guarded_additive_radius_checks.json")
    assert len(radius["fixtures"]) == 7
    assert_finite(radius)
    for row in radius["fixtures"].values():
        assert row["forward_logdet"] < 1e-10 and row["independent_inverse_logdet"] < 1e-10
        assert row["forward_inverse"] < 1e-10 and row["inverse_forward_independent"] < 1e-10
    chamber = load_json(RESULTS / "discrete_chamber_matching_checks.json")
    assert len(chamber["ambient_audits"]) == 8
    assert_finite(chamber)
    for row in chamber["ambient_audits"].values():
        assert row["forward_logdet_error"] < 1e-10 and row["independent_inverse_logdet_error"] < 1e-10
        assert row["inverse_forward_relative"] < 1e-10 and row["forward_inverse_independent_relative"] < 1e-10
    assert [row["receiver_zero_donor"] for row in chamber["full_rank_switch"]] == [1, 2]
    assert all(row["max_identity_block_error"] == 0 for row in chamber["full_rank_switch"])
    assert all(row["identity_derivative_error"] == 0 for row in chamber["sign_boundary_gluing"])
    diagnostics = load_json(RESULTS / "banded_image_diagnostics.json")
    assert not diagnostics["missing_checkpoint_runs"] and len(diagnostics["indices_in_development_partition"]) == 256
    assert len(diagnostics["rows"]) == len({(row["seed"], row["model"]) for row in diagnostics["rows"]}) == 18
    assert_finite(diagnostics)
    assert all(len(row["layers"]) == 4 for row in diagnostics["rows"])


def verify_routing_and_fusion():
    grouped = load_json(RESULTS / "grouped_chamber_checks.json")
    assert len(grouped["fp64"]) == 9
    localized = load_json(RESULTS / "localized_chamber_transport_checks.json")
    assert len(localized["fixtures"]) == 7
    audit_paths = (
        (grouped["fp64"], ("forward_logdet_error", "inverse_logdet_error", "inverse_forward_relative",
                           "forward_inverse_independent_relative")),
        (localized["fixtures"], ("forward_logdet", "inverse_logdet", "forward_inverse", "independent_inverse_forward")),
    )
    for collection, keys in audit_paths:
        assert_finite(collection)
        for row in collection.values():
            assert all(row[key] < 1e-10 for key in keys)
    multiscale = load_json(RESULTS / "localized_multiscale_checks.json")
    assert [row["tokens"] for row in multiscale["receiver_derivative"]] == [4, 8, 16, 64, 256]
    for row in multiscale["receiver_derivative"]:
        assert row["all_same"]["donor"] == row["tokens"] - 1 and row["sign_switch"]["donor"] == row["tokens"] - 2
        for setting in ("all_same", "sign_switch"):
            assert abs(row[setting]["minimum_singular_value"] - 1) < 1e-12
            assert row[setting]["max_off_path_norm"] < 1e-12
    for row in multiscale["full_jacobian"]:
        assert row["forward_logdet_error"] < 1e-10 and row["inverse_logdet_error"] < 1e-10
    attention = load_json(RESULTS / "signed_factor_attention_checks.json")
    assert len(attention) == len({(row["dtype"], row["tokens"], row["rho"]) for row in attention}) == 24
    for row in attention:
        assert row["min_weight"] >= 1 - row["rho"] - 1e-7
        assert row["state_error"] < 1e-6 and row["vjp_error"] < 1e-6
    ablation = load_json(RESULTS / "grouped_chamber_signed_ablation.json")
    assert len(ablation["rows"]) == 3
    for row in ablation["rows"]:
        assert row["original_replay_max_metric_error"] < ablation["replay_tolerance"]
        for variant in ("signed_pooled", "signed_full_evaluation_mean_query"):
            risk = row[variant]["test_forward"]["receiver_phase_risk_relative_zero_response"]
            assert 0.99999 < risk < 1.00001
        assert row["signed_full"]["test_forward"]["receiver_phase_risk_relative_zero_response"] < 1
    kernels = load_json(RESULTS / "benchmark_fused_quadratic_cuda_20261202T202941Z.json")
    assert len(kernels["scalar_parity"]) == 48 and len(kernels["four_block_updates"]) == 6
    assert_finite(kernels)
    for row in kernels["scalar_parity"]:
        assert row["displacement"] < 2e-6 and row["logdet"] < 2e-6 and row["value_vjp"] < 1e-4
    for row in kernels["four_block_updates"]:
        assert max(row["six_update_loss_errors"]) < 1e-4 and max(row["six_update_max_parameter_errors"]) < 5e-4
    native_feature = load_json(RESULTS / "benchmark_fused_feature_rqs_cuda_20261202T205014Z.json")
    assert len(native_feature["scalar_parity"]) == 72 and len(native_feature["scalar_timing"]) == 12
    assert len(native_feature["four_block_updates"]) == 4
    assert_finite(native_feature)
    for row in native_feature["four_block_updates"]:
        assert max(row["six_update_loss_errors"]) < 1e-4
        for scope in ("pre_update_flow_equivalence", "post_update_parity_at_native_weights", "post_update_parity_at_fused_weights"):
            assert row[scope]["state_forward"] < 1e-4 and row[scope]["forward_logdet"] < 1e-3
    image = load_json(RESULTS / "grouped_chamber_image_diagnostics.json")
    assert not image["missing_checkpoint_runs"] and len(image["indices_in_development_partition"]) == 256
    assert_finite(image)
    assert len(image["rows"]) == 12


def verify_radial_and_anisotropic():
    radius = load_json(RESULTS / "compact_pair_radial_checks.json")
    assert_finite(radius)
    assert len(radius["jacobians"]) == 5
    for row in radius["jacobians"].values():
        for key in ("forward_inverse_max", "inverse_forward_max", "forward_logdet_error", "inverse_logdet_error",
                    "independent_inverse_logdet_error", "inverse_jacobian_product_max"):
            assert row[key] < 1e-10
    phase = load_json(RESULTS / "radial_phase_transport_checks.json")
    assert_finite(phase)
    assert set(phase["modes"]) == {"rotation", "mobius"}
    for mode in phase["modes"].values():
        assert mode["ambient"]
        for row in mode["ambient"].values():
            assert row["inverse_jacobian_product_max"] < 1e-10
            assert row["independent_inverse_logdet_error"] < 1e-10
    harmonic = load_json(RESULTS / "harmonic_phase_density_checks.json")
    assert_finite(harmonic)
    assert harmonic["quadrature_points"] == 8192 and len(harmonic["rows"]) == 4
    for row in harmonic["rows"]:
        assert row["checks"]["forward_inverse"] < 1e-12
        assert row["checks"]["independent_inverse_forward"] < 1e-12
        assert row["checks"]["naive_principal_root_alias_fraction"] > 0.999
        assert abs(row["first_harmonic_controls"][0]["quadrature_kl"] - row["uniform_optimum_kl"]) < 1e-12
    periodic = load_json(RESULTS / "periodic_mobius_checks.json")
    assert_finite(periodic)
    assert set(periodic["jacobians"]) == {"(1,)", "(2,)", "(1, 2)", "(2, 1)"}
    for shapes in periodic["jacobians"].values():
        for row in shapes.values():
            assert row["forward_inverse_max"] < 1e-10
            assert row["independent_inverse_logdet_error"] < 1e-10
    phase_graph = load_json(RESULTS / "joint_phase_controllability_checks.json")
    assert_finite(phase_graph)
    graph_rows = phase_graph["algebra"]["connected"]
    assert sum(row["checked_fourier_fields"] for row in graph_rows) == 18175
    assert all(row["second_harmonic_constructions"] == row["directed_shears"] for row in graph_rows)
    assert phase_graph["algebra"]["disconnected_available_shears"] == 8
    commutator = phase_graph["commutator"]["estimates"]
    assert all(a["scaled_error"] > 1.8 * b["scaled_error"] for a, b in zip(commutator, commutator[1:]))
    phase_modules = load_json(RESULTS / "joint_phase_module_checks.json")
    assert_finite(phase_modules)
    assert {(row["planes"], row["shift"]) for row in phase_modules["commutators"]} == {
        (planes, shift) for planes in (5, 7) for shift in (0, 1)
    }
    for row in phase_modules["commutators"]:
        assert row["steps"][-1]["bracket_error"] < row["steps"][0]["bracket_error"] / 5
        assert max(step["normalized_unrelated_movement"] for step in row["steps"]) < 1e-9
        for key in ("edge_ambient", "commutator_ambient"):
            assert row[key]["independent_inverse_logdet_error"] < 1e-10
            assert row[key]["ambient_jacobian_product_error"] < 1e-10
    periodic_fit = load_json(RESULTS / "stage_e_periodic_phase_v1.json")
    assert_finite(periodic_fit)
    assert len({(row["seed"], row["model"]) for row in periodic_fit["rows"]}) == 9
    assert periodic_fit["config"]["train_tokens"] == 16 and periodic_fit["config"]["transfer_tokens"] == 64
    for row in periodic_fit["rows"]:
        for evaluation in row["heldout"].values():
            assert evaluation["independent_inverse_forward_max"] < 1e-5
            assert evaluation["forward_inverse_max"] < 1e-5
            if row["model"] == "mixed":
                assert evaluation["teacher_gap_nats_per_plane"] < 0.2 * evaluation["frozen_first_only_floor_nats_per_plane"]
    quadrant = load_json(RESULTS / "noncompact_quadrant_route_checks.json")
    assert_finite(quadrant)
    assert {(row["features"], row["donor"]) for row in quadrant["full_rank"]} == {
        (features, donor) for features in (2, 4, 12, 32) for donor in (0, 2)
    }
    assert all(abs(row["minimum_singular"] - math.sin(0.1)) < 1e-12 for row in quadrant["full_rank"])
    for scope in ("full_contextual_jacobian", "negative_gain_at_margin", "unpaired_identity"):
        assert all(quadrant[scope][key] < 1e-10 for key in ("forward_inverse", "independent_inverse_forward",
                   "forward_logdet", "inverse_logdet", "independent_inverse_logdet", "jacobian_product"))
    occupancy = load_json(RESULTS / "stage_d_compact_radial_occupancy_v1.json")
    assert_finite(occupancy)
    assert occupancy["images"] == 512 and len(occupancy["stages"]) == 4
    assert min(row["radial_active_fraction"] for row in occupancy["stages"]) > 0.98
    diagnostic = load_json(RESULTS / "compact_radial_image_diagnostics.json")
    assert_finite(diagnostic)
    assert diagnostic["split_sha256"] == occupancy["split_sha256"]
    assert len({(row["model"], row["seed"]) for row in diagnostic["rows"]}) == 9
    assert all(len(row["stages"]) == 4 for row in diagnostic["rows"])
    counts = []
    for stem, expected in (("anisotropic", 4), ("hidden_source", 3)):
        fit = load_json(RESULTS / f"stage_e_{stem}_chamber_likelihood.json")
        assert_finite(fit)
        assert fit["config"]["train_tokens"] == 16 and fit["config"]["transfer_tokens"] == 64
        assert [row["seed"] for row in fit["rows"]] == fit["config"]["seeds"]
        for row in fit["rows"]:
            assert len(row["methods"]) == expected
            for scope in ("16", "64"):
                assert row["teacher"][scope]["closed_density_max_error"] < 1e-10
                for method in row["methods"].values():
                    assert 0 <= method[scope]["pair_recall"] <= 1
                full, pooled = (row["methods"][name][scope] for name in ("moment_full", "moment_pooled"))
                assert full["pair_recall"] == pooled["pair_recall"]
                assert (full["teacher_minus_model"]["mean_nats_per_sample"]
                        < pooled["teacher_minus_model"]["mean_nats_per_sample"])
        counts.append(len(fit["rows"]) * expected)
    quadrant_fit = load_json(RESULTS / "stage_e_noncompact_quadrant_likelihood_v1.json")
    assert_finite(quadrant_fit)
    assert [row["seed"] for row in quadrant_fit["records"]] == quadrant_fit["config"]["seeds"]
    assert quadrant_fit["config"]["train_tokens"] == 8 and quadrant_fit["config"]["transfer_tokens"] == 32
    for row in quadrant_fit["records"]:
        assert row["selected_phase_at_train_length"] == "phase_0"
        assert row["arms"]["phase_0"]["trainable_parameters"] == row["arms"]["phase_1"]["trainable_parameters"] == 2
        for scope in ("matched", "transfer"):
            assert row["comparisons"][scope]["phase_1_minus_phase_0_nats_per_coordinate"] > 0.02
            assert row["arms"]["phase_0"][scope]["logdet_closure_max_absolute"] < 1e-10
            assert row["arms"]["phase_0"][scope]["independent_inverse_forward_max_relative"] < 1e-10
        counts.append(sum(arm["trainable_parameters"] > 0 for arm in row["arms"].values()))
    return sum(counts) + len(periodic_fit["rows"])


def verify_phase_depth_and_hyperedges():
    graph = load_json(RESULTS / "harmonic_graph_checks.json")
    assert_finite(graph)
    assert len(graph["jacobians"]) == 8 and graph["matching"]["fixtures"] == 272
    for row in graph["jacobians"].values():
        assert row["independent_inverse_logdet_error"] < 1e-10
        assert row["inverse_jacobian_product"] < 1e-10
    assert graph["seam"][0]["displacement"] == graph["seam"][0]["derivative_residual"] == 0
    assert graph["context"]["remote_phase_only_effect"] < 1e-10
    assert graph["context"]["remote_radius_effect"] > 1e-5
    depth = load_json(RESULTS / "phase_graph_depth_checks.json")
    assert_finite(depth)
    assert depth["schedules"]["disjoint_cones_checked"] >= 25000
    initialization = load_json(RESULTS / "phase_initialization_checks.json")
    assert_finite(initialization)
    for case in initialization["cases"]:
        assert abs(case["rows"][-1]["effective_signal_order"] - case["distance"]) < 0.05
        assert abs(case["removed_edge_signal"]) < 1e-10
    radial_field = load_json(RESULTS / "radial_parameter_phase_checks.json")
    assert_finite(radial_field)
    assert radial_field["module"]["max_ambient_logdet_error"] < 1e-10
    ambient = load_json(RESULTS / "annular_ambient_control_checks.json")
    assert_finite(ambient)
    assert ambient["inversion"]["both_roundtrip_max_abs"] < 1e-10
    assert ambient["inversion"]["both_logdet_max_abs"] < 1e-10
    adaptive = load_json(RESULTS / "adaptive_hyperedge_phase_checks.json")
    overlap = load_json(RESULTS / "adaptive_hadamard_hyperedge_checks.json")
    for source, field in ((adaptive, "widths"), (overlap, "ambient")):
        assert_finite(source)
        assert max(case["planes"] for case in source[field]) == 256
        for case in source[field]:
            assert case["audit"]["independent_inverse_logdet_error"] < 1e-10
            assert case["audit"]["forward_logdet_error"] < 1e-10
    for record in overlap["quotient_separation"]:
        assert record["unchanged_character_error"] < 1e-10 and record["planes_moved"] == record["planes"]
    phase_rows = [json.loads(line) for line in (RESULTS / "stage_e_phase_graph_v1/runs.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert len({(row["seed"], row["model"]) for row in phase_rows}) == len(phase_rows) == 27
    assert_finite(phase_rows)
    for row in phase_rows:
        for tokens, metrics in row["heldout"].items():
            assert metrics["independent_inverse_forward_max"] < 1e-4
            if row["model"] in ("disconnected", "adjacent_four"):
                assert metrics["scope"]["covered_teacher_edges"] == 0
            if row["model"] in ("direct_second", "connected", "adjacent_five"):
                assert metrics["scope"]["covered_teacher_edges"] == int(tokens) // 2
            if row["model"] in ("direct_second", "connected"):
                assert metrics["oracle_excess_nats_per_plane"] < 0.003
    dynamic_rows = [json.loads(line) for line in (RESULTS / "stage_e_radial_topology_v1/runs.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert len({(row["seed"], row["family"]) for row in dynamic_rows}) == len(dynamic_rows) == 9
    assert_finite(dynamic_rows)
    for row in dynamic_rows:
        if row["family"] == "dynamic":
            assert row["levels"] == row["teacher_levels"]
            assert row["heldout"]["64"]["graph_accuracy"] > 0.98
        assert row["heldout"]["64"]["independent_inverse_forward_max"] < 1e-4
    for file, count, candidate in (("stage_e_adaptive_hyperedge_v1.json", 6, "adaptive"),
                                    ("stage_e_overlapping_phase_heads_v1.json", 9, "joint_hadamard")):
        fit = load_json(RESULTS / file)
        assert_finite(fit)
        assert len({(row["seed"], row["model"]) for row in fit["rows"]}) == len(fit["rows"]) == count
        for row in fit["rows"]:
            transfer = row["heldout"]["256"]
            assert transfer["independent_inverse_forward_max"] < 1e-4
            assert transfer["forward_inverse_max"] < 1e-4
            if row["model"] == candidate:
                assert transfer["oracle_excess_nats_per_sequence"] < 0.02
    return len(phase_rows) + len(dynamic_rows) + 6 + 9


def verify_extensive_phase():
    cycle = load_json(RESULTS / "overlap_cycle_phase_checks.json")
    assert_finite(cycle)
    assert len(cycle["jacobians"]) == 36
    assert max(row["logdet_error"] for row in cycle["jacobians"]) < 1e-10
    assert max(row["jacobian_chain_error"] for row in cycle["jacobians"]) < 1e-10
    assert cycle["remote_context"]["factored_remote_block_norm"] > 0
    assert cycle["remote_context"]["local_remote_block_norm"] == 0
    exchange = load_json(RESULTS / "overlap_cycle_exchange_checks.json")
    assert_finite(exchange)
    for row in exchange["production_cartesian_ad"]:
        assert row["one_direction_rank"] == row["planes"] // 2 - 1
        assert row["singulars_over_0_2"] >= row["planes"] // 4
    dyadic = load_json(RESULTS / "dyadic_character_phase_checks.json")
    assert_finite(dyadic)
    assert len(dyadic["closure"]) >= 10
    for row in dyadic["closure"]:
        assert row["ambient"]["forward_logdet_error"] < 1e-10
        assert row["ambient"]["independent_inverse_forward_max"] < 1e-10
    localized = load_json(RESULTS / "localized_forward_kl_checks.json")
    assert_finite(localized)
    for row in localized["map_checks"].values():
        assert row["ambient_logdet_max_abs_error"] < 1e-10 and row["outside_support_max_abs"] == 0
    teacher = load_json(RESULTS / "extensive_phase_cycle_teacher_checks.json")
    assert_finite(teacher)
    assert teacher["analytic_scopes"]["checked_scopes"] == 4352
    assert max(row["forward_logdet_error"] for row in teacher["jacobians"] if "forward_logdet_error" in row) < 1e-10
    assert max(row["logdet_closure"] for row in teacher["jacobians"]) < 1e-10
    moment = load_json(RESULTS / "extensive_phase_moment_checks.json")
    assert_finite(moment)
    for row in moment["rows"]:
        assert row["train_only"]["oriented_row_recall"] == 1
        assert row["new_arrangement"]["fresh_train_only"]["permutation_recovery"] == 1
    for source in ("global_rms_radial_checks", "extensive_character_conditioning_checks",
                   "dyadic_guard_exponents_checks", "jena_wind_radius_diagnostic"):
        assert_finite(load_json(RESULTS / f"{source}.json"))

    studies = (("stage_e_extensive_phase_cycle_v1", 36), ("stage_e_dyadic_phase_v1", 15),
               ("stage_e_jena_wind_v1", 18), ("stage_e_jena_radial_v1", 18))
    for study, count in studies:
        config = load_json(RESULTS / study / "config.json")
        settings = config.get("config", config.get("settings"))
        fitted = [json.loads(line) for line in (RESULTS / study / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        expected = {(seed, name, budget) for seed in settings["seeds"] for name in config["models"]
                    for budget in settings.get("budgets", [None])}
        assert len(fitted) == count
        assert {(row["seed"], row["name"], row.get("budget")) for row in fitted} == expected
        assert_finite(fitted)
        assert_finite(load_json(RESULTS / study / "summary.json"))
        if study.startswith("stage_e_jena"):
            for row in fitted:
                assert 15 <= row["train_seconds"] < 16
                assert len(row["validation"]["window_nll"]) == 408
                assert row["validation"]["closure_real_max"] < 2e-4
                if study == "stage_e_jena_wind_v1":
                    assert len(row["test"]["window_nll"]) == 816
                else:
                    assert "test" not in row
        elif study == "stage_e_extensive_phase_cycle_v1":
            for row in fitted:
                result = row["heldout"]["512"]
                assert result["independent_inverse_forward_max"] < 1e-4
                if row["name"] == "banked_factored":
                    assert result["excess_nats_per_plane"] < 0.027
        else:
            for row in fitted:
                gamma, exponential = (row["heldout"][shape]["512"] for shape in ("2", "1"))
                assert max(gamma["inverse_forward_max"], exponential["inverse_forward_max"]) < 1e-4
                if row["name"] == "dyadic_joint":
                    assert gamma["excess_nats_per_plane"] < 0.003
                    assert exponential["excess_nats_per_plane"] < 0.003
    return sum(count for _, count in studies)


def verify_phase_capture():
    capture = load_json(RESULTS / "benchmark_overlap_cycle_capture_cuda_v1.json")
    updates = load_json(RESULTS / "benchmark_overlap_cycle_updates_cuda_v1.json")
    for suite, count in ((capture, 14), (updates, 9)):
        assert_finite(suite)
        assert len({(row["name"], tuple(row["shape"])) for row in suite["records"]}) == count
    for row in capture["records"]:
        assert {"forward", "inverse", "forward_backward"} == set(row["replay"]["measurements"])
        if row["name"].startswith("cycle"):
            for label in ("forward", "inverse", "prior_output_retention", "unsupported_shape_eager_fallback"):
                assert max(row["numerical"][label].values()) == 0
            for label in ("forward_vjp", "inverse_vjp"):
                assert max(row["numerical"][label].values()) == 0
    for row in updates["records"]:
        assert max(row["loss_absolute_error"]) < 2e-6
        assert row["heldout_state_absolute_error"] < 1e-4
    return len(capture["records"]), len(updates["records"])


def main():
    count = 0
    for folder, expected_count in COMPLETE_STUDIES.items():
        config = load_json(RESULTS / folder / "config.json")
        lines = (RESULTS / folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        runs = [json.loads(line) for line in lines]
        if folder == "stage_b_budgeted_flow_v1":
            expected = {(budget, seed) for budget in config["budgets"] for seed in config["seeds"]}
            observed = {(row["budget"], row["seed"]) for row in runs}
        elif folder == "stage_e_joint_mixed_keys_v1":
            expected = {(regime, seed, method) for regime in config["regimes"] for seed in config["seeds"]
                        for method in config["methods"]}
            observed = {(row["regime"], row["seed"], row["method"]) for row in runs}
        else:
            axis = "gain" if folder == "stage_e_phase_routing_stress_v1" else "task"
            tasks = config["teacher_gains"] if axis == "gain" else config.get("tasks", [None])
            expected = {(task, seed, name) for task in tasks for seed in config["seeds"] for name in config["models"]}
            observed = {(row.get(axis), row["seed"], row["model"]) for row in runs}
        assert len(runs) == expected_count == len(observed) and observed == expected, (folder, observed ^ expected)
        assert_finite(runs)
        for row in runs:
            if folder == "stage_e_grouped_chamber_intervention_v1":
                for scope in ("test_forward", "test_inverse", "transfer_forward", "transfer_inverse",
                              "source_fraction_shift_forward"):
                    assert row[scope]["roundtrip_max_relative"] < 1e-4
                    assert row[scope]["logdet_closure_max"] < 1e-3
                continue
            if "development" in row:
                development = row["development"]
                assert development["development_images"] == config["development_count"] == 6000
                assert config["training_count"] == 54000
                assert len(config["split_sha256"]) == 64
                assert development["max_test_batch_forward_inverse_relative"] < 1e-4
                assert development["max_test_batch_inverse_forward_relative"] < 1e-4
                if "wall_time_seconds" in config:
                    verify_wall_time(row, config)
                continue
            test = row["test"]
            if folder.startswith("stage_d_"):
                assert test["official_test_images"] == 10_000
                assert test["max_test_batch_forward_inverse_relative"] < 1e-4
                assert test["max_test_batch_inverse_forward_relative"] < 1e-4
                if "wall_time_seconds" in config:
                    verify_wall_time(row, config)
            elif folder == "stage_b_directional_gram_v1":
                for scope in ("test", "double_length"):
                    assert row[scope]["max_relative_roundtrip_per_example"] < 1e-4
            elif folder in ("stage_b_paired_token_rotation_v1", "stage_b_grouped_fibre_v1",
                             "stage_b_grouped_quadratic_v1"):
                for scope in ("test", "double_length"):
                    assert row[scope]["forward_inverse_max_relative"] < 1e-4
                    assert row[scope]["independent_inverse_forward_max_relative"] < 1e-4
            elif folder in ("stage_b_budgeted_flow_v1", "stage_b_budgeted_context_v1"):
                assert test["forward_inverse_max_relative"] < 1e-4
                assert test["independent_inverse_forward_max_relative"] < 1e-4
                assert row["condition"]["max_condition"] <= math.exp(2 * row.get("budget", config.get("budget", 0)))
            elif folder in ("stage_b_weighted_pair_v1", "stage_b_anchored_fit_v1", "stage_b_anchored_fixed_gain_v1",
                             "stage_b_centered_budget_v1", "stage_b_exact_angle_budget_v1"):
                assert test["forward_inverse_max_relative"] < 1e-4
                assert test["independent_inverse_forward_max_relative"] < 1e-4
                if "longer" in row:
                    assert row["longer"]["forward_inverse_max_relative"] < 1e-4
                    assert row["longer"]["independent_inverse_forward_max_relative"] < 1e-4
            elif folder == "stage_e_phase_routing_stress_v1":
                assert row["selection_candidates"] == config["probe_budget"] == 242
                assert all(0 <= row[scope]["directed_recall"] <= 1 for scope in ("test", "double_length"))
            elif folder == "stage_e_joint_mixed_keys_v1":
                assert row["route_probes"] == 192 and row["gain_probes"] == 2 * config["calibration_points"]
                for scope in ("test", "double_length"):
                    assert row[scope]["inverse_forward_relative"] < 1e-4
                    assert row[scope]["forward_inverse_independent_relative"] < 1e-4
                    for head in ("head_0", "head_1"):
                        assert 0 <= row[scope][head]["directed_recall"] <= 1
            elif folder in ("stage_e_grouped_chamber_v1", "stage_e_chamber_joint_likelihood_v1"):
                expected_probes = 192 if row["model"].endswith("_search") else 0
                assert row["selection"]["probes"] == expected_probes
                scopes = ("test", "longer", "test_mean_query", "longer_mean_query") if "test_mean_query" in row else ("test", "longer")
                for scope in scopes:
                    assert row[scope]["max_forward_inverse_relative"] < 1e-4
                    assert row[scope]["max_independent_inverse_forward_relative"] < 1e-4
                    assert 0 <= row[scope]["donor_recall"] <= 1
            else:
                assert test["roundtrip_relative_l2"] < 1e-4
                assert test["independent_roundtrip_relative_l2"] < 1e-4
                if "double_length" in row:
                    assert row["double_length"]["roundtrip_relative_l2"] < 1e-4
                    assert row["double_length"]["independent_roundtrip_relative_l2"] < 1e-4
        count += len(runs)
    candidates = load_json(ROOT / "research" / "candidate_registry.json")["candidates"]
    for candidate in candidates:
        for resource in ("source", "proof", "evidence"):
            assert (ROOT / candidate[resource]).is_file(), (candidate["id"], resource)
    coverage = (ROOT / "research" / "requirements.md").read_text(encoding="utf-8").splitlines()
    ids = [int(line.split("|")[1].strip()) for line in coverage if line.startswith("| ") and line.split("|")[1].strip().isdigit()]
    assert ids == list(range(1, 37))
    for axis in load_json(ROOT / "research" / "pareto_frontier.json")["comparative_axes"]:
        assert (ROOT / axis["evidence"]).is_file(), axis["objective"]
    timings = (
        ("benchmark_cuda_20261202T171632Z.json", 148, 464),
        ("benchmark_later_cuda_20261202T175702Z.json", 53, 151),
        ("benchmark_gram_lift_cuda_20261202T181446Z.json", 15, 45),
        ("benchmark_gram_lift_cuda_20261202T181759Z.json", 20, 60),
        ("benchmark_spectral_factorizations_cuda_20261202T183551Z.json", 8, 24),
        ("benchmark_fit_stacks_cuda_20261202T190950Z.json", 20, 60),
        ("benchmark_pair_polar_stacks_cuda_20261202T201559Z.json", 16, 48),
        ("benchmark_harmonic_feature_edges_cuda_v1.json", 16, 48),
        ("benchmark_overlap_cycle_cuda_v1.json", 30, 90),
    )
    for filename, expected_shapes, expected_paths in timings:
        records = load_json(RESULTS / filename)["records"]
        assert len(records) == expected_shapes
        assert sum(len(row["measurements"]) for row in records) == expected_paths
        assert_finite(records)
        if filename.startswith(("benchmark_pair_polar_stacks", "benchmark_harmonic_feature_edges")):
            assert len({(row["implementation"], row["batch"], row["tokens"], row["features"]) for row in records}) == 16
            for row in records:
                assert set(row["measurements"]) == {"forward", "inverse", "forward_backward"}
                assert all(item["status"] == "ok" for item in row["measurements"].values())
                for item in row["numerical"].values():
                    assert max(item["inverse_forward_relative"], item["forward_inverse_relative"]) < 1e-4
    audit = load_json(RESULTS / "benchmark_later_cuda_20261202T175702Z_numerics.json")["records"]
    assert len(audit) == 53 and all(row["finite"] for row in audit)
    shared = load_json(RESULTS / "shared_summary_checks.json")
    for row in shared["restricted_cross_block_ranks"]:
        assert row["observed_rank"] <= row["upper_bound"]
    assert shared["restricted_cross_block_ranks"][-1]["observed_rank"] == 32
    for row in shared["rotation_audit"]:
        assert row["result"]["forward_logdet_error"] < 1e-12
    budget = load_json(RESULTS / "budgeted_fit_checks.json")
    for row in budget["ambient"]:
        assert row["result"]["condition"] <= math.exp(2 * row["budget"])
        assert row["result"]["forward_logdet_error"] < 1e-12
    padded = load_json(RESULTS / "anchored_budgeted_checks.json")
    for row in padded["padding"]:
        assert row["relative_prefix_difference"] < 1e-12
        assert row["full_logdet_additivity_error"] < 1e-10
    target = load_json(RESULTS / "stage_b_anchored_fit_v1" / "teacher_audit.json")
    assert target["forward_logdet_error"] < 1e-12 and target["inverse_logdet_error"] < 1e-12
    verify_new_audits()
    verify_routing_and_fusion()
    count += verify_radial_and_anisotropic()
    count += verify_phase_depth_and_hyperedges()
    count += verify_extensive_phase()
    capture, updates = verify_phase_capture()
    print(f"{count} complete study rows, {len(candidates)} candidate entries and {len(ids)} requirement rows")
    print(f"{sum(row[1] for row in timings)} GPU model-shape cases, {sum(row[2] for row in timings)} timed paths, "
          f"{len(audit)} additional shape-matched numerical audits")
    print(f"{capture} paired eager and CUDA graph model-shape cases, {updates} paired full optimizer-update cases")


def verify_wall_time(row, config):
    assert config["wall_time_seconds"] <= row["training_seconds"] <= config["wall_time_seconds"] + 5
    assert 0 < row["completed_updates"] < config["steps"]


if __name__ == "__main__":
    main()
