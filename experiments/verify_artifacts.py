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
        tasks = config.get("tasks", [None])
        expected = {(task, seed, name) for task in tasks for seed in config["seeds"] for name in config["models"]}
        observed = {(row.get("task"), row["seed"], row["model"]) for row in runs}
        assert len(runs) == expected_count == len(observed) and observed == expected, (folder, observed ^ expected)
        assert_finite(runs)
        for row in runs:
            test = row["test"]
            if folder.startswith("stage_d_"):
                assert test["official_test_images"] == 10_000
                assert test["max_test_batch_forward_inverse_relative"] < 1e-4
                assert test["max_test_batch_inverse_forward_relative"] < 1e-4
            else:
                assert test["roundtrip_relative_l2"] < 1e-4
                assert test["independent_roundtrip_relative_l2"] < 1e-4
        count += len(runs)
    candidates = load_json(ROOT / "research" / "candidate_registry.json")["candidates"]
    for candidate in candidates:
        for resource in ("source", "proof", "evidence"):
            assert (ROOT / candidate[resource]).is_file(), (candidate["id"], resource)
    coverage = (ROOT / "research" / "requirements.md").read_text(encoding="utf-8").splitlines()
    ids = [int(line.split("|")[1].strip()) for line in coverage if line.startswith("| ") and line.split("|")[1].strip().isdigit()]
    assert ids == list(range(1, 37))
    timings = (
        ("benchmark_cuda_20261202T171632Z.json", 148, 464),
        ("benchmark_later_cuda_20261202T175702Z.json", 53, 151),
    )
    for filename, expected_shapes, expected_paths in timings:
        records = load_json(RESULTS / filename)["records"]
        assert len(records) == expected_shapes
        assert sum(len(row["measurements"]) for row in records) == expected_paths
        assert_finite(records)
    audit = load_json(RESULTS / "benchmark_later_cuda_20261202T175702Z_numerics.json")["records"]
    assert len(audit) == 53 and all(row["finite"] for row in audit)
    print(f"{count} complete study rows, {len(candidates)} candidate entries and {len(ids)} requirement rows")
    print("201 GPU model-shape cases, 615 timed paths, 53 shape-matched numerical audits")


if __name__ == "__main__":
    main()
