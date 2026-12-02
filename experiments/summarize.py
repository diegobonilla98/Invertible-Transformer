import json
import statistics
from pathlib import Path


ROOT = Path(__file__).parent / "results"


def describe(values):
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
        "seeds": len(values),
    }


def group_rows(rows, dimensions, metrics):
    groups = {}
    for row in rows:
        key = tuple(row[dimension] for dimension in dimensions)
        groups.setdefault(key, []).append(row)
    summary = []
    for key, group in groups.items():
        report = dict(zip(dimensions, key))
        report["parameters"] = group[0]["parameters"]
        report["train_seconds"] = describe([row["training_seconds"] for row in group])
        report["measures"] = {}
        for field in ("test", "double_length"):
            choices = metrics if metrics else tuple(group[0][field].keys())
            report["measures"][field] = {
                metric: describe([row[field][metric] for row in group]) for metric in choices
            }
        if "generated_phase_alignment" in group[0]:
            report["generated_phase_alignment"] = describe([row["generated_phase_alignment"] for row in group])
            report["target_alignment"] = describe([row["test_phase_alignment"] for row in group])
        summary.append(report)
    return summary


def main():
    for folder, dimensions in (
        ("stage_bc_pilot_v1", ["task", "model"]), ("stage_e_phase_v1", ["model"]),
        ("stage_e_relative_v1", ["model"]),
        ("stage_e_sorted_v1", ["model"]),
        ("stage_e_context_v1", ["model"]),
        ("stage_e_joint_v1", ["model"]),
    ):
        results = ROOT / folder / "runs.jsonl"
        if not results.exists():
            continue
        rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
        assert len({tuple(row[d] for d in dimensions) + (row["seed"],) for row in rows}) == len(rows)
        summary = group_rows(rows, dimensions, None)
        (results.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for row in summary:
            metrics = row["measures"]["test"]
            primary = "forward_nmse" if "forward_nmse" in metrics else "excess_nats_per_coordinate"
            print(" ".join(row[name] for name in dimensions),
                  f"{metrics[primary]['mean']:.6f}", f"sd={metrics[primary]['sample_sd']}", row["parameters"])
    for folder in ("stage_d_mnist_v1", "stage_d_mnist_extension_v1", "stage_d_mnist_spectral_v1", "stage_d_fashion_v1"):
        mnist = ROOT / folder / "runs.jsonl"
        if not mnist.exists():
            continue
        rows = [json.loads(line) for line in mnist.read_text(encoding="utf-8").splitlines()]
        grouped = {name: [r for r in rows if r["model"] == name] for name in {r["model"] for r in rows}}
        summary = []
        key = "uniform_dequantization_upper_bound_bpd"
        for name, group in sorted(grouped.items()):
            bpd = describe([r["test"][key] for r in group])
            summary.append({
                "model": name, "parameters": group[0]["parameters"], key: bpd,
                "test_images": group[0]["test"]["official_test_images"],
                "train_seconds": describe([r["training_seconds"] for r in group]),
                "worst_test_batch_forward_inverse_relative": max(
                    r["test"]["max_test_batch_forward_inverse_relative"] for r in group),
                "worst_test_batch_inverse_forward_relative": max(
                    r["test"]["max_test_batch_inverse_forward_relative"] for r in group),
                "worst_image_logdet_closure": max(r["test"]["max_per_image_logdet_closure"] for r in group),
            })
            print("Fashion-MNIST" if "fashion" in folder else "MNIST", name, f"{bpd['mean']:.6f}",
                  f"sd={bpd['sample_sd']}")
        (mnist.parent / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
