import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median, stdev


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


def verify_adaptive_transfer():
    folder = RESULTS / "stage_b_adaptive_cycle_transfer_v1"
    protocol = load_json(folder / "protocol_snapshot.json")
    summary = load_json(folder / "summary.json")
    assert_finite(summary)
    assert all(summary[key] == value for key, value in protocol.items())
    source_paths = (ROOT / "experiments" / "stage_b_adaptive_cycle_transfer.py",
                    ROOT / "research" / "adaptive_cycle_stage_b_protocol.md",
                    ROOT / "src" / "candidates" / "adaptive_overlap_cycle_phase.py")
    for path in source_paths:
        content = path.read_bytes()
        assert protocol["protocol_source_sha256"][path.name] in {
            sha256(content).hexdigest(), sha256(content.replace(b"\r\n", b"\n")).hexdigest()
        }, path.name
    config = protocol["config"]
    modes = {"adaptive_one", "fixed_one", "fixed_two_same", "fixed_two_shifted"}
    expected = {(seed, mode) for seed in config["seeds"] for mode in modes}
    rows = summary["seeds"]
    assert len(rows) == len(expected) == 12 and {(row["seed"], row["mode"]) for row in rows} == expected
    lengths = set(map(str, config["test_lengths"]))
    assert lengths == {"64", "256", "512"} and config["train_length"] == 64
    assert set(summary["oracles"]) == set(map(str, config["seeds"]))
    assert set(summary["forward_relative_rmse"]) == lengths
    for row in rows:
        assert load_json(folder / f'{row["mode"]}_{row["seed"]}.json') == row
        assert row["trace"][-1]["step"] == config["steps"] and set(row["metrics"]) == lengths
        for metrics in row["metrics"].values():
            assert {"forward", "paired_inverse", "independent_inverse"} <= metrics.keys()
            assert metrics["self_relative_roundtrip_error"] < 1e-5 and metrics["self_logdet_closure_max"] < 1e-4
    for length, groups in summary["forward_relative_rmse"].items():
        assert set(groups) == modes
        for mode, scores in groups.items():
            values = [row["metrics"][length]["forward"]["relative_cartesian_rmse"] for row in rows if row["mode"] == mode]
            assert abs(math.fsum(values) / len(values) - scores["mean"]) < 1e-12
    assert [row["heads"] for row in protocol["teacher_checks"]] == [2, 3, 5, 16, 32, 128]
    for row in protocol["teacher_checks"]:
        assert max(row["solver_comparison"], *row["both_roundtrips"], *row["both_determinant_closures"]) < 1e-10
    return len(rows)


def verify_jena_calibrated_studies():
    studies = (("stage_e_jena_temporal_v1/raw", 48), ("stage_e_jena_temporal_v1/lagged", 54),
               ("stage_e_jena_odds_transformer_v1", 36))
    archive = load_json(RESULTS / "stage_e_jena_wind_v1" / "config.json")["dataset_sha256"]
    for study, count in studies:
        folder = RESULTS / study
        config = load_json(folder / "config.json")
        settings = config["settings"]
        models, budgets = set(config["models"]), set(config["budgets"])
        assert budgets == {"updates", "wall_time"} and config["sha256"] == archive
        odds = "odds_transformer" in study
        if odds:
            assert (config["train_windows"], config["validation_windows"]) == (8206, 408)
            model_key, mean_key, closure_key, summary_mean = "name", "mean_nll_nats_per_coord", "state_closure_max", "validation_nll"
            capture_keys = ("loss_max", "state_max", "logdet_max")
        else:
            dataset = config["dataset"]
            assert set(dataset) == {"train", "validation"} and config["chart"] == folder.name
            assert (dataset["train"]["windows"], dataset["validation"]["windows"]) == (8206, 408)
            assert dataset["train"]["last_end"] < dataset["validation"]["first_start"]
            assert dataset["validation"]["last_end"] < "2015"
            model_key, mean_key, closure_key, summary_mean = "model", "nll_nats_per_coord", "two_sided_max", "nll_nats_per_coord"
            capture_keys = ("loss_max", "held_state_max", "held_logdet_max")
        rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        expected = {(seed, model, budget) for seed in settings["seeds"] for model in models for budget in budgets}
        found = {(row["seed"], row[model_key], row["budget"]) for row in rows}
        assert len(rows) == len(found) == count and found == expected, study
        assert_finite(rows)
        means = {}
        for row in rows:
            assert "test" not in row and row["training_seconds"] > 0 and row["setup_seconds"] > 0
            if row["budget"] == "updates":
                assert row["updates"] == settings["steps"]
            else:
                assert row["training_seconds"] >= settings["seconds"] and row["updates"] > 0
            if odds:
                assert row["post_odds"] == row[model_key].startswith(("shared_", "odds_"))
            held = row["validation"]
            assert len(held["window_losses"]) == 408
            assert held[closure_key] < 1e-4 and held["logdet_closure_max"] < 1e-3
            assert abs(math.fsum(held["window_losses"]) / 408 - held[mean_key]) < 1e-12
            means.setdefault((row["budget"], row[model_key]), []).append(held[mean_key])
        summary = load_json(folder / "summary.json")
        assert_finite(summary)
        assert set(summary) == budgets
        static = load_json(folder / "calibration.json") if odds else None
        for budget, groups in summary.items():
            assert set(groups) == models
            for model, result in groups.items():
                values = means[(budget, model)]
                assert abs(math.fsum(values) / len(values) - result[summary_mean]) < 1e-12
                for control, paired in result["paired" if odds else "pairs"].items():
                    reference = static["mixture_with_odds_mean"] if control == "static_odds" else groups[control][summary_mean]
                    mean = paired["difference_mean" if odds else "mean_difference"]
                    lower, upper = paired["monthly_95" if odds else "ci_monthly_95"]
                    assert lower <= upper and abs(mean - (result[summary_mean] - reference)) < 1e-12
        audit = load_json(folder / "capture_audit.json")
        assert_finite(audit)
        parity = audit if odds else audit["capture_parity"]
        assert set(parity) == models
        for row in parity.values():
            assert all(row[key] < threshold for key, threshold in zip(capture_keys, (1e-4, 1e-3, 0.03)))
        if odds:
            assert_finite(static)
            assert len(static["strengths"]) == 7 and len(static["weights"]) == len(static["variance"]) == 16
            assert abs(math.fsum(static["weights"]) - 1) < 1e-10 and min(static["variance"]) > 0
            assert static["state_closure_max"] < 1e-10 and static["logdet_closure_max"] < 1e-9
            for setting in ("mixture_with_odds", "mixture_without_odds"):
                losses = static[f"{setting}_losses"]
                assert len(losses) == 408 and abs(math.fsum(losses) / 408 - static[f"{setting}_mean"]) < 1e-12
        elif folder.name == "lagged":
            assert audit["calibration"]["preprocessing_roundtrip_max"] < 1e-4
    return sum(count for _, count in studies)


def verify_new_closures():
    adaptive = load_json(RESULTS / "adaptive_overlap_cycle_checks.json")
    assert_finite(adaptive)
    assert len(adaptive["solve"]["dense"]) == 11 and len(adaptive["extreme_direct_solve"]) == 15
    assert max(row["dense_solution_max_error"] for row in adaptive["solve"]["dense"]) < 1e-10
    assert max(adaptive["solve"]["derivative_errors"]) < 1e-10
    assert max(row["absolute_error"] for row in adaptive["extreme_direct_solve"]) < 1e-10
    ambient = adaptive["ambient"]
    assert len(ambient["trials"]) == 7
    cases = [row["checks"] for row in ambient["trials"]] + [ambient[key] for key in ("multiple_zero_planes", "all_zero_planes")]
    for row in cases:
        assert max(row[key] for key in ("forward_inverse_max", "independent_inverse_forward_max", "forward_logdet_error",
                   "inverse_logdet_error", "independent_inverse_logdet_error", "logdet_closure_max",
                   "inverse_jacobian_product_max")) < 1e-10
    assert adaptive["distant_angular"]["distance_five_response_norm"] > 1e-5
    separation = adaptive["fixed_lift_separation"]
    assert max(separation["matched_head_quotient_error"], separation["matched_one_layer_logdet_error"]) < 1e-10
    assert separation["quotient_exact_fixed_control_error_mean"] > separation["supervised_floor_mean"] > 0

    tree = load_json(RESULTS / "energy_tree_checks.json")
    dilation = load_json(RESULTS / "energy_tree_dilation_checks.json")
    assert_finite(tree)
    assert_finite(dilation)
    assert tree["whole_window_coarse_splits"]["fitted_share_coordinates"] == 7
    assert tree["whole_window_coarse_splits"]["skipped_share_error"] < 1e-10
    assert max(dilation["oracle"].values()) < 1e-10
    tree_cases = list(tree["jacobians"].values()) + [tree["whole_window_coarse_splits"]]
    dilation_cases = [value for value in dilation["tree"].values() if isinstance(value, dict)]
    assert len(tree_cases) == 7 and len(dilation_cases) == 5
    for row in tree_cases + dilation_cases:
        assert max(row[key] for key in ("forward_then_inverse", "inverse_then_forward", "logdet_closure",
                                        "full_logdet", "inverse_jacobian_product")) < 1e-10

    odds = load_json(RESULTS / "energy_odds_tree_checks_v1.json")
    assert_finite(odds)
    assert len(odds["autodiff"]) == 6 and set(odds["numpy"]) == {"forward", "inverse"}
    for row in odds["autodiff"].values():
        assert max(row[key] for key in ("x_roundtrip_relative_max", "y_roundtrip_relative_max", "logdet_closure_max",
                                        "autodiff_logdet_max", "inverse_jacobian_product_max")) < 1e-10
    assert all(max(row.values()) < 1e-10 for row in odds["numpy"].values())
    reproduction = odds["development_reproduction"]
    assert reproduction["development_windows"] == 408
    assert max(reproduction[key] for key in ("numpy_per_window_nll_max_error", "state_roundtrip_max_abs_error",
                                             "logdet_closure_max_abs_error")) < 1e-10

    fourier = load_json(RESULTS / "fourier_coordinate_checks.json")
    circulant = load_json(RESULTS / "circulant_whitening_checks.json")
    assert_finite(fourier)
    assert_finite(circulant)
    assert len(fourier["orthogonal_chart"]) == 8 and len(fourier["full_jacobians"]) == 18
    assert len(circulant["dense_audit"]) == 5
    for row in fourier["full_jacobians"]:
        assert max(row[key] for key in ("forward_inverse", "inverse_forward", "logdet_error", "logdet_closure",
                                        "jacobian_chain")) < 1e-10
    for row in circulant["dense_audit"]:
        assert max(row[key] for key in ("forward_inverse", "inverse_forward", "reference_error", "logdet_error",
                                        "jacobian_error", "autograd_logdet", "logdet_closure")) < 1e-10

    for stem in ("jena_wind_energy_tree_v1", "jena_wind_energy_odds_dilation_v1"):
        audit = load_json(RESULTS / f"{stem}.json")
        assert_finite(audit)
        assert audit["settings"]["train_windows"] == 8206 and audit["settings"]["validation_windows"] == 408
        assert max(audit["audit"].values()) < 1e-7
    diagnostics = load_json(RESULTS / "jena_wind_dependency_decomposition_v1.json")
    assert_finite(diagnostics)
    assert len(diagnostics["dataset"]["validation_window_starts"]) == 408
    assert all(len(values) == 408 for values in diagnostics["validation_window_scores"].values())
    composition = load_json(RESULTS / "jena_energy_composition_diagnostic.json")
    assert_finite(composition)
    assert (composition["train_windows"], composition["development_windows"]) == (8206, 408)
    settings = {(row["group_size"], row["layout"], row["root_conditioned"], row["confined"]) for row in composition["variants"]}
    assert len(composition["variants"]) == len(settings) == 24
    after_odds = load_json(RESULTS / "jena_phase_after_odds_diagnostic.json")
    assert_finite(after_odds)
    assert set(after_odds["rows"]) == {"temporal", "packed_fourier"}
    assert all(len(row["per_window_gain"]) == 408 for rows in after_odds["rows"].values() for row in rows.values())


def verify_projected_recovery():
    report = load_json(RESULTS / "projected_cycle_moment_checks.json")
    assert_finite(report)
    config = report["config"]
    rows = report["fresh_arrangements"]
    expected = {(tokens, cohort, seed + 31 * tokens + 1597 * offset) for tokens in config["tokens"]
                for seed in config["seeds"] for offset, cohort in enumerate(("fixed", "proportional"))}
    assert len(rows) == len(expected) == 24
    assert {(row["tokens"], row["cohort"], row["seed"]) for row in rows} == expected
    assert max(row["fft_vs_direct_score_error"] for row in report["cycle_alignment"]) < 1e-12
    for row in rows:
        tokens = row["tokens"]
        proportional = row["cohort"] == "proportional"
        count = config["proportional_examples_per_plane"] * tokens if proportional else config["fixed_examples"]
        assert row["calibration_examples"] == count and 0 <= row["edge_recall"] <= 1
        if proportional:
            assert row["single_cycle_found"]
        if row["single_cycle_found"]:
            assert row["edge_recall"] == row["oriented_row_recall"] == row["active_permutation_recall"] == 1
            assert row["recovered_character_support_count"] == tokens // 2
            assert abs(row["teacher_gain_nats_per_plane"] - row["fit_gain_nats_per_plane"]
                       - row["oracle_excess_nats_per_plane"]) < 1e-12
        else:
            assert "oracle_excess_nats_per_plane" not in row
    assert any(not row["single_cycle_found"] for row in rows)


def verify_projected_timing():
    report = load_json(RESULTS / "projected_cycle_timing_checks.json")
    assert_finite(report)
    rows = report["records"]
    assert len(rows) == 7
    assert {row["tokens"] for row in rows if row["projected_quality"]["exact_permutation_and_chirality"]} == {32, 64, 96, 128}
    for row in rows:
        assert row["shared_scoring_rows"] + row["shared_pilot_rows"] == row["total_rows"]
        assert sum(row["score_populations"]) == row["shared_scoring_rows"]
        assert row["exhaustive_quality"]["exact_permutation_and_chirality"]
        timing_keys = ("projected_phase_scores", "exhaustive_phase_scores", "projected_successful_alignment_only",
                       "projected_successful_graph_and_alignment", "exhaustive_successful_unwrap")
        for key in timing_keys:
            if row[key] is not None:
                values = sorted(row[key]["samples_ms"])
                assert len(values) == report["timing_repeats"] == 3 and values[0] > 0
                assert row[key]["median_ms"] == values[1]
        if row["purpose"] == "screen_at_archived_size":
            assert row["projected_successful_alignment_only"] is None
            assert row["projected_quality"]["edge_recall"] < 1
        else:
            assert row["projected_successful_graph_and_alignment"]["median_ms"] > 0
    return len(rows)


def cycle_row_support(permutations, chirality):
    left, right = permutations
    width = len(left)
    rows = set()
    for i, sign in enumerate(chirality):
        first = ((left[i], 1), (left[i - 1], -1))
        second = ((right[i] + width, sign), (right[i - 1] + width, -sign))
        ordered = tuple(sorted(first + second))
        rows.add(tuple((plane, value * ordered[0][1]) for plane, value in ordered))
    return rows


def verify_unanchored_recovery():
    report = load_json(RESULTS / "unanchored_cycle_moment_checks.json")
    assert_finite(report)
    config = report["config"]
    expected = {(tokens, seed, coefficient) for tokens in config["tokens"] for seed in config["seeds"]
                for coefficient in config["examples_per_bank_squared"]}
    rows = report["cases"]
    assert len(rows) == len(expected) == 27
    assert {(row["tokens"], row["seed"], row["examples_per_bank_squared"]) for row in rows} == expected
    audit = report["deterministic"]
    assert audit["gram_is_four_identity"] and audit["unique_per_contrast_direction"]
    assert audit["supported_cross_candidates"] == 2 * audit["bank_size"]
    assert audit["all_contrast_factorization_max_abs"] < 1e-12
    for row in rows:
        width = row["bank_size"]
        assert row["tokens"] == 2 * width and row["examples"] == row["examples_per_bank_squared"] * width**2
        assert sum(row["populations"]) + row["cut_pilot_examples"] == row["examples"]
        if all(row["cycles_found"]):
            reference = cycle_row_support(row["hidden_permutations"], [(-1)**i for i in range(width)])
            inferred = cycle_row_support(row["inferred_permutations"], row["inferred_chirality"])
            assert row["exact_signed_support"] == (inferred == reference)
            assert row["signed_character_recall"] == len(inferred & reference) / width
        else:
            assert not row["exact_signed_support"] and row["signed_character_recall"] is None
    return len(rows)


def verify_optional_adaptive_gpu():
    path = RESULTS / "benchmark_adaptive_overlap_cycle_cuda_v1.json"
    if not path.is_file():
        return 0
    report = load_json(path)
    assert_finite(report)
    records = report["records"]
    shapes = {(16, 64, 2), (8, 256, 2), (8, 259, 2), (8, 512, 2), (4, 2048, 2), (4, 4096, 2),
              (1, 8192, 2), (4, 1024, 16)}
    assert len(records) == 8 and {(row["batch"], row["tokens"], row["features"]) for row in records} == shapes
    assert [row["tokens"] for row in report["cpu_fp32_guard_checks"]] == [254, 256, 259]
    modes = {"adaptive", "matched_fixed"}
    paths = {"forward", "inverse", "forward_backward", "inverse_backward"}
    for row in records:
        assert row["cycle_heads"] == row["tokens"] * row["features"] // 4
        assert set(row["matched_invariants"]) == {"forward", "inverse"}
        for invariant in row["matched_invariants"].values():
            assert invariant["same_logdet_max_error"] < 1e-6
            if row["features"] == 2:
                assert invariant["same_quotient_max_chord_error"] < 1e-5
        assert len(row["implementations"]) == 2 and {case["implementation"] for case in row["implementations"]} == modes
        measurements = {case["implementation"]: case["measurements"] for case in row["implementations"]}
        for case in row["implementations"]:
            assert set(case["measurements"]) == paths
            assert all(item["status"] in {"ok", "out_of_memory"} for item in case["measurements"].values())
            if case["measurements"]["forward"]["status"] == case["measurements"]["inverse"]["status"] == "ok":
                for values in case["numerical"].values():
                    assert max(values["inverse_forward_relative"], values["forward_inverse_relative"]) < 1e-4
                    assert values["max_absolute_logdet_closure"] < 1e-3
        assert set(row["comparisons"]) == {path for path in paths if all(trial[path]["status"] == "ok" for trial in measurements.values())}
        for operation, pair in row["comparisons"].items():
            adaptive = measurements["adaptive"][operation]
            fixed = measurements["matched_fixed"][operation]
            for key in ("wall", "cuda_event"):
                metric = f"{key}_ms_median"
                assert 0 < adaptive[metric] and 0 < fixed[metric]
                assert math.isclose(pair[f"{key}_adaptive_over_fixed"], adaptive[metric] / fixed[metric])
    for row in report["cpu_fp32_guard_checks"]:
        assert {case["direction"] for case in row["directions"]} == {"forward", "inverse"}
        for case in row["directions"]:
            assert case["same_logdet_max_error"] < 1e-6 and case["same_quotient_max_chord_error"] < 1e-5
            for name in modes:
                assert case[name]["max_scaled_roundtrip_error"] < 2e-5
                assert case[name]["max_logdet_closure_error"] < 2e-5
    return len(records)


def verify_pair_metric_density():
    folder = RESULTS / "stage_e_pair_metric_density_v1"
    config = load_json(folder / "config.json")
    rows = [json.loads(line) for line in (folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    expected = {(seed, name, budget) for seed in config["seeds"] for name in config["models"] for budget in config["budgets"]}
    assert len(rows) == len(expected) == 30
    assert {(row["seed"], row["name"], row["budget"]) for row in rows} == expected
    assert_finite(rows)
    lengths = set(map(str, config["test_lengths"]))
    assert lengths == {"32", "128", "512"} and config["training_length"] == 32
    assert config["train_examples"] == 8192 and config["held_examples"] == 1536
    for row in rows:
        assert set(row["held"]) == lengths
        if row["budget"] == "updates":
            assert row["updates"] == config["updates"]
        else:
            assert row["training_seconds"] >= config["wall_time"] and row["updates"] > 0
        for held in row["held"].values():
            values = held["excess_per_sample"]
            assert len(values) == config["held_examples"]
            assert math.isclose(math.fsum(values) / len(values), held["excess_nats_per_coord"], abs_tol=1e-12)
            assert held["scaled_state_closure_max"] < 1e-4 and held["logdet_closure_max"] < 1e-3
    controls = load_json(folder / "controls.json")
    assert_finite(controls)
    assert set(controls) == lengths
    for control in controls.values():
        assert control["population_same_layout_lower"] > control["population_factorized_lower"] > 0
        assert control["population_factorized_quadrature"] >= control["population_factorized_lower"]
    summary = load_json(folder / "summary.json")
    assert_finite(summary)
    assert set(summary) == set(config["budgets"])
    for budget, held in summary.items():
        assert set(held) == lengths
        for length, groups in held.items():
            assert set(groups) == set(config["models"])
            for name, result in groups.items():
                subset = [row for row in rows if row["name"] == name and row["budget"] == budget]
                values = [row["held"][length]["excess_nats_per_coord"] for row in subset]
                assert math.isclose(result["excess_nats_per_coord"], math.fsum(values) / len(values), abs_tol=1e-12)
                assert math.isclose(result["mean_updates"], math.fsum(row["updates"] for row in subset) / len(subset))
                lower, upper = result["paired_held_95"]
                difference = result["excess_nats_per_coord"] - groups["adaptive_joint"]["excess_nats_per_coord"]
                assert lower <= upper and abs(result["minus_adaptive_joint"] - difference) < 1e-12
    return len(rows)


class IncompleteStudy(Exception):
    pass


def load_complete_study(folder, expected_count, extra_files=()):
    run_path = folder / "runs.jsonl"
    lines = run_path.read_text(encoding="utf-8").splitlines() if run_path.is_file() else []
    missing = [name for name in ("config.json", "runs.jsonl", "summary.json", *extra_files) if not (folder / name).is_file()]
    if len(lines) < expected_count or missing:
        detail = f"; missing {', '.join(missing)}" if missing else ""
        raise IncompleteStudy(f"{folder.name} has {len(lines)} of {expected_count} rows{detail}")
    return load_json(folder / "config.json"), [json.loads(line) for line in lines], load_json(folder / "summary.json")


def verify_haar_residual(folder_name="stage_e_jena_haar_residual_v1", expected_count=36,
                         audit_names=("lag_joint", "metric_joint"), phase_probe=True, expected_models=None,
                         expected_budgets=("updates", "wall_time")):
    folder = RESULTS / folder_name
    extras = ("calibration.json", "capture_audit.json") + (("phase_probe.json",) if phase_probe else ())
    config, rows, summary = load_complete_study(folder, expected_count, extras)
    if expected_models is not None:
        assert set(config["models"]) == expected_models and config["seeds"] == [2411, 2417, 2423]
        assert set(config["budgets"]) == set(expected_budgets) and (config["steps"], config["seconds"]) == (600, 8.0)
    expected = {(seed, name, budget) for seed in config["seeds"] for name in config["models"] for budget in config["budgets"]}
    assert len(rows) == len(expected) == expected_count, (folder.name, len(rows), expected_count)
    assert {(row["seed"], row["name"], row["budget"]) for row in rows} == expected
    assert_finite(rows)
    assert config["development_windows"] == 408
    wind = load_json(RESULTS / "stage_e_jena_wind_v1" / "config.json")
    assert config["dataset_sha256"] == wind["dataset_sha256"]
    for row in rows:
        assert "test" not in row and row["training_seconds"] > 0 and row["setup_seconds"] > 0
        if row["budget"] == "updates":
            assert row["updates"] == config["steps"]
        else:
            assert row["training_seconds"] >= config["seconds"] and row["updates"] > 0
        held = row["validation"]
        assert len(held["window_losses"]) == 408
        assert held["state_closure_max"] < 1e-4 and held["logdet_closure_max"] < 1e-3
        assert abs(held["mean_nll_nats_per_coord"] - math.fsum(held["window_losses"]) / 408) < 1e-12
    calibration = load_json(folder / "calibration.json")
    assert_finite(calibration)
    original = load_json(RESULTS / "jena_post_odds_exact_haar.json")
    reference = next(arm for arm in original["arms"] if arm["name"] == "haar_odds")
    assert calibration["haar_strengths"] == reference["strengths"] and calibration["reference_fp64"] == reference["nll"]
    assert abs(calibration["static_nll"] - reference["nll"]) < 1e-6
    assert len(calibration["static_window_losses"]) == 408
    assert abs(math.fsum(calibration["static_window_losses"]) / 408 - calibration["static_nll"]) < 1e-12
    assert calibration["closure"]["state"] < 1e-4 and calibration["closure"]["logdet"] < 1e-3
    capture = load_json(folder / "capture_audit.json")
    assert_finite(capture)
    assert set(capture) == set(audit_names)
    for row in capture.values():
        assert row["loss_max"] < 1e-4 and row["state_max"] < 1e-3 and row["logdet_max"] < 0.03
    if phase_probe:
        probe = load_json(folder / "phase_probe.json")
        assert_finite(probe)
        assert set(probe) == {"adjacent", "adjacent_offset", "banked", "random_matching"}
        for row in probe.values():
            assert len(row["per_window_gain"]) == 408
            assert abs(math.fsum(row["per_window_gain"]) / 408 - row["joint_gain"]) < 1e-6
    assert_finite(summary)
    assert set(summary) == set(config["budgets"])
    for budget, groups in summary.items():
        assert set(groups) == set(config["models"])
        for name, group in groups.items():
            values = [row["validation"]["mean_nll_nats_per_coord"] for row in rows if row["budget"] == budget and row["name"] == name]
            assert abs(math.fsum(values) / len(values) - group["validation_nll"]) < 1e-12
            assert set(group["paired"]) == set(config["models"]) | {"static_haar"}
            for key, paired in group["paired"].items():
                score = calibration["static_nll"] if key == "static_haar" else groups[key]["validation_nll"]
                lower, upper = paired["monthly_95"]
                assert lower <= upper and abs(paired["difference_mean"] - group["validation_nll"] + score) < 1e-12
    return len(rows)


def verify_complementary_pair_recovery():
    report = load_json(RESULTS / "complementary_pair_recovery_checks.json")
    assert_finite(report)
    assert report["device"] == "cpu" and report["known_planes"] and not report["known_bank_partition"]
    seeds = {6637, 6661, 6673}
    plane_counts = {16, 64, 256, 512}
    rows = report["layout_trials"]
    observed = {(row["seed"], row["planes"], row["calibration_states"], row.get("haar_null", False)) for row in rows}
    expected = {(seed, planes, size, False) for seed in seeds for planes in plane_counts for size in (256, 2048, 8192)}
    expected |= {(seed, planes, 2048, True) for seed in seeds for planes in plane_counts}
    assert len(rows) == len(expected) and observed == expected
    for row in rows:
        assert 0 <= row["pair_recall"] <= 1 and row["pair_score_gap"] >= 0
        if row.get("haar_null"):
            assert not row["exact_directed_signed_layout_up_to_rotation"]
        else:
            assert 0 <= row["radius_only_pair_recall"] <= 1 and row["fit_seconds"] > 0
            if row["calibration_states"] >= 2048:
                assert row["exact_directed_signed_layout_up_to_rotation"] and row["pair_recall"] == 1
                assert min(row["pair_score_gap"], row["cycle_score_gap"], row["lane_score_gap"]) > 0
    lattice = report["lattice_and_integral"]
    assert lattice["integer_support_tests"] == 2786 and lattice["quadrature_identity_max_error"] < 1e-14
    ambiguity = report["ambiguity_witness"]
    assert ambiguity["exact_density_equality_from_one_active_row"] and 0 < ambiguity["center"] < 1
    for layout in ambiguity["different_partitions"]:
        frequency = [0] * 6
        frequency[layout[0][0]] = frequency[layout[0][1]] = frequency[layout[-1][0]] = 1
        frequency[layout[-1][1]] = -1
        assert frequency == ambiguity["common_active_frequency"]
    first, second = ambiguity["different_partitions"]
    assert {frozenset(pair) for pair in first} != {frozenset(pair) for pair in second}
    givens = report["near_permutation_chart"]
    assert len(givens["blind_angle_trials"]) == 3 and {row["seed"] for row in givens["blind_angle_trials"]} == seeds
    for row in givens["blind_angle_trials"]:
        assert abs(row["angle"] - 0.31) == row["angle_error_radians"] < 0.03
        assert row["signed_kurtosis_moment_magnitude"] > 0 and row["corrected_layout"]["exact_directed_signed_layout_up_to_rotation"]
    ambient = givens["trainable_chart_ambient"]
    for key in ("forward_inverse_max", "independent_inverse_forward_max", "forward_logdet_error", "inverse_logdet_error",
                "independent_inverse_logdet_error", "logdet_closure_max", "inverse_jacobian_product_max"):
        assert ambient[key] < 1e-10
    directions = givens["input_and_chart_parameter_derivatives"]
    assert len(directions) == 2 and max(value for row in directions for value in row.values()) < 2e-7
    stress = load_json(RESULTS / "complementary_pair_givens_stress.json")
    assert_finite(stress)
    assert (stress["planes"], stress["true_angle"], stress["pilot_draws"], stress["independent_pair_discovery_draws"]) == (128, 0.6, 8192, 6144)
    assert len(stress["rows"]) == 3 and {row["seed"] for row in stress["rows"]} == {6691, 6697, 6701}
    for row in stress["rows"]:
        assert abs(row["estimate"] - stress["true_angle"]) == row["absolute_angle_error"] < 0.003
        assert row["raw"]["pair_recall"] == 0 and row["after_angle_fit"]["exact_directed_signed_layout_up_to_rotation"]
    return len(rows), len(givens["blind_angle_trials"]) + len(stress["rows"])


def verify_contextual_pair_metric():
    report = load_json(RESULTS / "contextual_pair_metric_checks.json")
    assert_finite(report)
    modes = {"joint", "pooled", "exchange", "local"}
    rows = report["autodiff"] + report["role_autodiff"]
    assert len(rows) == 8 and all({row["mode"] for row in report[key]} == modes for key in ("autodiff", "role_autodiff"))
    for row in rows:
        assert max(row["maximum_logdet_error"], row["maximum_composition_error"]) < 1e-10 and row["ambient_condition"] >= 1
        assert set(row["directional_checks"]) == {"forward", "inverse"}
        assert max(item for direction in row["directional_checks"].values() for item in direction.values()) < 2e-7
    trials = report["donor_intervention"] + report["role_donor_intervention"]
    assert len(trials) == 24 and {(row["tokens"], row["mode"]) for row in trials} == {
        (tokens, mode) for tokens in (24, 32, 128) for mode in modes
    }
    for row in trials:
        mode = row["mode"]
        gap = row["receiver_log_metric_swap_gap"]
        remote = row["interior_pair_from_first_pair_jacobian_norm"]
        assert (gap < 1e-13 if mode in {"local", "exchange"} else gap > 1e-7)
        assert (remote == 0 if mode == "local" else remote > 1e-8)
    return len(rows), len(trials)


def verify_query_metric_study(folder_name, expected_count, expected_models, held_seed):
    folder = RESULTS / folder_name
    config, runs, summary = load_complete_study(folder, expected_count, ("controls.json", "capture_audit.json"))
    lengths = {"32", "128", "512"}
    budgets = {"updates", "wall_time"}
    assert config["seeds"] == [5563, 5581, 5591] and config["teacher_seed"] == 7713 and config["held_seed"] == held_seed
    assert set(config["models"]) == expected_models and set(config["budgets"]) == budgets
    assert set(map(str, config["test_lengths"])) == lengths and config["training_length"] == 32
    assert (config["train_examples"], config["held_examples"], config["updates"], config["wall_time"]) == (8192, 1536, 1200, 8.0)
    expected = {(seed, mode, budget) for seed in config["seeds"] for mode in expected_models for budget in budgets}
    observed = {(row["seed"], row["mode"], row["budget"]) for row in runs}
    assert len(runs) == len(expected) == expected_count and observed == expected, (folder_name, observed ^ expected)
    au = load_json(folder / "capture_audit.json")
    assert set(au) == {"loss_max", "state_max", "logdet_max"} and all(0 <= value < 2e-5 for value in au.values())
    controls = load_json(folder / "controls.json")
    assert_finite(controls)
    assert set(controls) == lengths
    metrics = ("receiver_kappa_rmse", "swap_kappa_rmse", "swap_kappa_prediction_rms", "swap_kappa_truth_rms")
    for key, control in controls.items():
        assert 0 < control["swap_refit_lower"] < control["local_teacher_excess"]
        assert 0 < control["symmetric_teacher_excess"] and 0 < control["interior_teacher_swap_rms"] < 2
        assert 0 < control["certificate_interior_count"] <= control["full_interior_count"] == int(key) // 4 - 1
    assert_finite(runs)
    for row in runs:
        assert row["parameters"] > 0 and row["training_seconds"] > 0 and row["setup_seconds"] > 0
        assert row["local_checkpoint"] == f'{row["budget"]}_{row["mode"]}_{row["seed"]}.pt'
        if row["budget"] == "updates":
            assert row["updates"] == config["updates"]
        else:
            assert row["training_seconds"] >= config["wall_time"] and row["updates"] > 0 and row["updates"] % 8 == 0
        assert set(row["held"]) == lengths
        for key, held in row["held"].items():
            values = held["excess_per_sample"]
            assert len(values) == config["held_examples"]
            assert math.isclose(math.fsum(values) / len(values), held["excess_nats_per_coord"], abs_tol=1e-12)
            assert 0 <= held["scaled_state_closure_max"] < 1e-4 and 0 <= held["logdet_closure_max"] < 1e-3
            assert all(held[metric] >= 0 for metric in metrics)
            assert math.isclose(held["swap_kappa_truth_rms"], controls[key]["interior_teacher_swap_rms"], abs_tol=1e-12)
            if row["mode"] in {"exchange", "local", "native"}:
                assert held["swap_kappa_prediction_rms"] < 1e-5
    assert_finite(summary)
    assert set(summary) == budgets
    for budget, by_length in summary.items():
        assert set(by_length) == lengths
        for length, groups in by_length.items():
            assert set(groups) == expected_models
            for mode, group in groups.items():
                selected = [row for row in runs if row["mode"] == mode and row["budget"] == budget]
                observations = [row["held"][length] for row in selected]
                averages = [held["excess_nats_per_coord"] for held in observations]
                assert math.isclose(group["excess_nats_per_coord"], math.fsum(averages) / len(averages), abs_tol=1e-12)
                assert math.isclose(group["seed_sd"], stdev(averages), abs_tol=1e-12)
                assert math.isclose(group["mean_updates"], math.fsum(row["updates"] for row in selected) / len(selected))
                for metric in metrics:
                    assert math.isclose(group[metric], math.fsum(held[metric] for held in observations) / len(observations), abs_tol=1e-12)
                difference = group["excess_nats_per_coord"] - groups["joint"]["excess_nats_per_coord"]
                assert math.isclose(group["minus_joint"], difference, abs_tol=1e-12)
                lower, upper = group["paired_held_95"]
                assert lower <= upper
                if mode == "joint":
                    assert lower == upper == 0
    return len(runs)


def verify_current_pair_studies():
    checks = (
        lambda: verify_query_metric_study("stage_e_query_pair_metric_v1", 30, {"joint", "pooled", "exchange", "local", "native"}, 24107),
        lambda: verify_query_metric_study("stage_e_role_pair_metric_v1", 18, {"joint", "pooled", "exchange"}, 58729),
        lambda: verify_haar_residual("stage_e_jena_signed_radial_v1", 24, ("signed_joint", "sign_blind"), phase_probe=False,
                                     expected_models={"signed_joint", "sign_blind", "signed_pool", "shared_linear_affine"}),
        lambda: verify_haar_residual("stage_e_jena_fused_radial_v1", 9, ("signed_fused",), phase_probe=False,
                                     expected_models={"signed_joint", "signed_fused", "shared_linear_affine"},
                                     expected_budgets=("wall_time",)),
    )
    count, incomplete = 0, []
    for check in checks:
        try:
            count += check()
        except IncompleteStudy as error:
            incomplete.append(str(error))
    return count, incomplete


def verify_signed_radial_diagnostics():
    fused = load_json(RESULTS / "stage_e_jena_fused_radial_v1" / "fused_parity.json")
    assert_finite(fused)
    assert {(row["tokens"], row["inverse"]) for row in fused["checks"]} == {
        (length, inverse) for length in (128, 257) for inverse in (False, True)
    }
    for row in fused["checks"]:
        assert max(row["state"], row["logdet"]) < 8e-6
        assert max(row["input_vjp"], row["parameter_vjp"]) < 1e-4
    coupling = load_json(RESULTS / "jena_post_haar_coupling_audit.json")
    projected = load_json(RESULTS / "jena_temporal_summary_affine_replay.json")
    for report, key, count in ((coupling, "ablations", 21), (projected, "comparisons", 11)):
        assert_finite(report)
        assert report["train_windows"] == 8206 and report["development_windows"] == 408
        assert max(report["archived_vs_cpu_max_abs"].values()) < 2e-6
        assert len(report[key]) == count
        for arm in report[key].values():
            assert len(arm["by_seed"]) == 3
            assert abs(arm["nll"] - math.fsum(seed["nll"] for seed in arm["by_seed"].values()) / 3) < 1e-10
    for row in projected["float64_primitive_audit"].values():
        assert max(row["forward_then_inverse"], row["inverse_then_forward"], row["determinant_closure"],
                   row["forward_ad_logdet_error"], row["inverse_ad_logdet_error"]) < 1e-12
        assert row["smallest_token_max_change"] > 0


def verify_noaa_eligibility():
    report = load_json(RESULTS / "noaa_ndbc_wind_eligibility_v1.json")
    assert_finite(report)
    stations = {"46013", "46026", "46042"}
    assert set(report["stations"]) == stations and report["window_hours"] == 128
    expected = {f"{station}h{year}.txt.gz" for station in stations for year in range(2012, 2022)}
    assert set(report["files"]) == expected and report["reserved_years"] == [2022, 2023]
    for name, row in report["files"].items():
        assert row["url"] == f'{report["archive_root"]}/{name}'
        assert len(row["sha256"]) == 64 and int(row["sha256"], 16) >= 0 and row["gzip_bytes"] > 0
    assert report["chronology"] == {"train": [2012, 2020], "development": [2020, 2022]}
    for split, cohorts in report["cohorts"].items():
        assert set(cohorts) == stations
        assert sum(row["eligible_windows"] for row in cohorts.values()) == report["eligible_totals"][split]
        for row in cohorts.values():
            assert row["eligible_windows"] + row["dropped_windows"] == row["candidate_windows"]
            assert sum(row["windows_by_start_year"].values()) == row["eligible_windows"]
    assert report["eligible_totals"] == {"train": 980, "development": 311}
    return len(expected)


def verify_metric_and_haar_audits():
    metric = load_json(RESULTS / "pair_metric_cycle_checks.json")
    assert_finite(metric)
    assert [row["heads"] for row in metric["exact_lift"]] == [2, 3, 5, 256]
    for row in metric["exact_lift"]:
        assert max(row["dense_lift_error"], row["cross_layout_error"]) < 1e-10
        assert row["maximum_cross_layout_transfer"] > 0.9
    assert len(metric["full_jacobians"]) == 6 and len(metric["precision"]) == 6
    for row in metric["full_jacobians"]:
        assert max(row["determinant_max_error"], row["closure_max_error"]) < 1e-10
        assert max(value for gradient in row["gradients"].values() for value in gradient.values()) < 1e-6
    exact = load_json(RESULTS / "jena_post_odds_exact_haar.json")
    assert_finite(exact)
    assert (exact["train_windows"], exact["development_windows"]) == (8206, 408)
    assert exact["audit"]["zero_odds_identity_at_mixed_magnitudes"]
    assert len(exact["arms"]) == len({row["name"] for row in exact["arms"]}) == 8
    for outcome in exact["audit"]["cases"].values():
        assert max(outcome.values()) < 1e-10
    for row in exact["arms"]:
        assert len(row["window_losses"]) == 408
        assert abs(math.fsum(row["window_losses"]) / 408 - row["nll"]) < 1e-12
        assert max(row["both_roundtrips_abs_max"], row["both_logdet_closures_abs_max"], row["relative_energy_error_max"]) < 1e-9
    for control in exact["archived_controls"].values():
        assert all(row["archived_vs_cpu_max_abs"] < 2e-5 for row in control["cpu_replayed"])
    diagnostic = load_json(RESULTS / "jena_post_odds_amplitude_diagnostic.json")
    assert_finite(diagnostic)
    assert len(diagnostic["arms"]) == 24 and diagnostic["static_nll"] == exact["static_nll"]
    refit = load_json(RESULTS / "haar_post_odds_radial_refit_checks.json")
    assert_finite(refit)
    assert set(refit["radial_refit"]["refits"]) == {"before", "after_first_odds", "after_both_odds"}
    for row in refit["radial_refit"]["refits"].values():
        assert row["train_relative_squared_norm_error"] < 1e-12 and row["development_per_window_nll_max_abs"] < 1e-11
    boundary = refit["boundary_audit"]
    assert boundary["zero_subtree_roundtrip"] < 1e-12 and boundary["zero_subtree_logdet_closure"] < 1e-12
    assert all(values[-1] < max(1e-8, values[0] / 30) for values in boundary["one_sided_jacobian_differences"].values())


def verify_diagonal_metric_benchmark():
    report = load_json(RESULTS / "benchmark_pair_metric_cycle_v1.json")
    assert_finite(report)
    rows = report["records"]
    assert len(rows) == len({tuple(row["shape"]) for row in rows}) == 4
    for mode in ("capture", "eager"):
        for operation, ratio in report["adaptive_over_fixed_median"][mode].items():
            observed = []
            for row in rows:
                adaptive, fixed = (row["engines"][name] for name in ("adaptive", "fixed"))
                assert max(adaptive["capture_state_logdet_vjp_error"], fixed["capture_state_logdet_vjp_error"]) < 1e-5
                first, second = adaptive[mode][operation], fixed[mode][operation]
                assert first["status"] == second["status"] == "ok"
                observed.append(first["wall_ms_median"] / second["wall_ms_median"])
            assert math.isclose(ratio, median(observed))
    return len(rows)


def verify_stable_tape_benchmark():
    diagnostic = load_json(RESULTS / "fused_cycle_vjp_local_checks.json")
    assert_finite(diagnostic)
    assert len(diagnostic["local_schur_reverse"]) == 6
    assert diagnostic["implicit_cancellation_example"]["maximum_normalized_input_vjp_error"] > 1
    stable = load_json(RESULTS / "benchmark_fused_adaptive_overlap_cycle_tape_v2.json")
    assert_finite(stable)
    assert len(stable["parity"]) == 12
    assert {(row["tokens"], row["inverse"]) for row in stable["parity"]} == {
        (tokens, inverse) for tokens in (4, 6, 14, 256, 259, 1024) for inverse in (False, True)
    }
    for row in stable["parity"]:
        assert max(row["mapped_state"], row["logdet"]) < 3e-6
        assert max(row["input_vjp"], row["parameter_vjp"]) < 5e-5
    assert len(stable["records"]) == 4
    assert len({tuple(row["shape"]) for row in stable["records"]}) == 4
    paths = {"forward", "inverse", "forward_backward", "inverse_backward"}
    modes = {"eager", "capture"}
    for row in stable["records"]:
        assert set(row["engines"]) == {"adaptive", "fused", "matched_fixed"}
        for values in row["engines"].values():
            assert values["capture_state_logdet_vjp_error"] < 1e-4
            for mode in modes:
                assert set(values[mode]) == paths
    assert len(stable["summary"]) == 8
    assert {(row["mode"], row["operation"]) for row in stable["summary"]} == {(mode, path) for mode in modes for path in paths}
    for row in stable["summary"]:
        first, second = [], []
        for entry in stable["records"]:
            mode, path = row["mode"], row["operation"]
            native, fused, fixed = (entry["engines"][name][mode][path] for name in ("adaptive", "fused", "matched_fixed"))
            if all(item["status"] == "ok" for item in (native, fused, fixed)):
                first.append(native["wall_ms_median"] / fused["wall_ms_median"])
                second.append(fused["wall_ms_median"] / fixed["wall_ms_median"])
        assert math.isclose(row["native_over_fused"], median(first))
        assert math.isclose(row["fused_over_matched_fixed"], median(second))
    return len(stable["records"])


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
    count += verify_adaptive_transfer()
    count += verify_jena_calibrated_studies()
    verify_new_closures()
    verify_projected_recovery()
    projected_timing = verify_projected_timing()
    unanchored = verify_unanchored_recovery()
    adaptive = verify_optional_adaptive_gpu()
    count += verify_pair_metric_density()
    verify_metric_and_haar_audits()
    stable = verify_stable_tape_benchmark()
    diagonal = verify_diagonal_metric_benchmark()
    count += verify_haar_residual()
    pair_layouts, pair_charts = verify_complementary_pair_recovery()
    metric_derivatives, metric_interventions = verify_contextual_pair_metric()
    current_pair_rows, incomplete = verify_current_pair_studies()
    verify_signed_radial_diagnostics()
    noaa_files = verify_noaa_eligibility()
    count += current_pair_rows
    print(f"{count} complete study rows, {len(candidates)} candidate entries and {len(ids)} requirement rows")
    print(f"{sum(row[1] for row in timings)} GPU model-shape cases, {sum(row[2] for row in timings)} timed paths, "
          f"{len(audit)} additional shape-matched numerical audits")
    print(f"{capture} paired eager and CUDA graph model-shape cases, {updates} paired full optimizer-update cases")
    print(f"{projected_timing} matched projected and exhaustive CPU timing cases")
    print(f"{unanchored} exploratory two-cycle recovery cases")
    if adaptive:
        print(f"{adaptive} matched adaptive and fixed GPU shape cases")
    print(f"{stable} stable taped-VJP eager and CUDA graph shape cases")
    print(f"{diagonal} paired diagonal-metric eager and CUDA graph shape cases")
    print(f"{pair_layouts} complementary layout cases and {pair_charts} blind Givens chart cases")
    print(f"{metric_derivatives} contextual metric derivative audits and {metric_interventions} donor interventions")
    print(f"{current_pair_rows} query metric, role metric, and signed-radial study rows checked")
    print(f"{noaa_files} NOAA train and development archive receipts checked")
    if incomplete:
        raise SystemExit("Incomplete study archives\n" + "\n".join(incomplete))


def verify_wall_time(row, config):
    assert config["wall_time_seconds"] <= row["training_seconds"] <= config["wall_time_seconds"] + 5
    assert 0 < row["completed_updates"] < config["steps"]


if __name__ == "__main__":
    main()
