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
    "stage_b_grouped_fibre_v1": 9,
    "stage_b_grouped_quadratic_v1": 9,
    "stage_b_paired_token_rotation_v1": 15,
    "stage_d_gram_lift_v1": 18,
    "stage_d_gram_followup_v1": 15,
    "stage_e_butterfly_density_v1": 15,
    "stage_e_inverse_quadratic_context_v1": 15,
    "stage_e_mixed_routing_v1": 18,
    "stage_e_phase_moment_routing_v1": 21,
    "stage_e_phase_contrast_routing_v1": 18,
    "stage_e_phase_routing_stress_v1": 36,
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


def main():
    count = 0
    for folder, expected_count in COMPLETE_STUDIES.items():
        config = load_json(RESULTS / folder / "config.json")
        lines = (RESULTS / folder / "runs.jsonl").read_text(encoding="utf-8").splitlines()
        runs = [json.loads(line) for line in lines]
        axis = "gain" if folder == "stage_e_phase_routing_stress_v1" else "task"
        tasks = config["teacher_gains"] if axis == "gain" else config.get("tasks", [None])
        expected = {(task, seed, name) for task in tasks for seed in config["seeds"] for name in config["models"]}
        observed = {(row.get(axis), row["seed"], row["model"]) for row in runs}
        assert len(runs) == expected_count == len(observed) and observed == expected, (folder, observed ^ expected)
        assert_finite(runs)
        for row in runs:
            if "development" in row:
                development = row["development"]
                assert development["development_images"] == config["development_count"] == 6000
                assert config["training_count"] == 54000
                assert len(config["split_sha256"]) == 64
                assert development["max_test_batch_forward_inverse_relative"] < 1e-4
                assert development["max_test_batch_inverse_forward_relative"] < 1e-4
                continue
            test = row["test"]
            if folder.startswith("stage_d_"):
                assert test["official_test_images"] == 10_000
                assert test["max_test_batch_forward_inverse_relative"] < 1e-4
                assert test["max_test_batch_inverse_forward_relative"] < 1e-4
            elif folder == "stage_b_directional_gram_v1":
                for scope in ("test", "double_length"):
                    assert row[scope]["max_relative_roundtrip_per_example"] < 1e-4
            elif folder in ("stage_b_paired_token_rotation_v1", "stage_b_grouped_fibre_v1",
                             "stage_b_grouped_quadratic_v1"):
                for scope in ("test", "double_length"):
                    assert row[scope]["forward_inverse_max_relative"] < 1e-4
                    assert row[scope]["independent_inverse_forward_max_relative"] < 1e-4
            elif folder == "stage_e_phase_routing_stress_v1":
                assert row["selection_candidates"] == config["probe_budget"] == 242
                assert all(0 <= row[scope]["directed_recall"] <= 1 for scope in ("test", "double_length"))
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
    )
    for filename, expected_shapes, expected_paths in timings:
        records = load_json(RESULTS / filename)["records"]
        assert len(records) == expected_shapes
        assert sum(len(row["measurements"]) for row in records) == expected_paths
        assert_finite(records)
    audit = load_json(RESULTS / "benchmark_later_cuda_20261202T175702Z_numerics.json")["records"]
    assert len(audit) == 53 and all(row["finite"] for row in audit)
    shared = load_json(RESULTS / "shared_summary_checks.json")
    for row in shared["restricted_cross_block_ranks"]:
        assert row["observed_rank"] <= row["upper_bound"]
    assert shared["restricted_cross_block_ranks"][-1]["observed_rank"] == 32
    for row in shared["rotation_audit"]:
        assert row["result"]["forward_logdet_error"] < 1e-12
    print(f"{count} complete study rows, {len(candidates)} candidate entries and {len(ids)} requirement rows")
    print(f"{sum(row[1] for row in timings)} GPU model-shape cases, {sum(row[2] for row in timings)} timed paths, "
          f"{len(audit)} additional shape-matched numerical audits")


if __name__ == "__main__":
    main()
