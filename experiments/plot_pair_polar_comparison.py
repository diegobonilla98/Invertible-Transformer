import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "pair_polar_comparison.pdf"
SCORES = (
    ("stage_d_pair_polar_v1", "Fashion-MNIST development · 500 updates", "development"),
    ("stage_d_pair_polar_wall_v1", "Fashion-MNIST development · 15 s", "development"),
    ("stage_d_kmnist_v1", "Kuzushiji-MNIST official test · 30 s", "test"),
)
MODELS = {"position_coupling": "Spline coupling", "position_grouped_rqs": "Grouped RQS",
          "position_pair_polar": "Pair-polar", "position_pair_polar_torus": "Pair-polar + torus"}
COLORS = ("#333a47", "#627282", "#397c8f", "#166759")
METRIC = "uniform_dequantization_upper_bound_bpd"


def draw_scores(ax, folder, title, split):
    path = RESULTS / folder / "runs.jsonl"
    runs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    reference = {run["seed"]: run[split][METRIC] for run in runs if run["model"] == "position_coupling"}
    assert len(runs) == 12 and len(reference) == 3
    all_deltas = []
    for level, (name, color) in enumerate(zip(MODELS, COLORS)):
        rows = [run for run in runs if run["model"] == name]
        deltas = [row[split][METRIC] - reference[row["seed"]] for row in rows]
        assert len(deltas) == 3
        all_deltas.extend(deltas)
        center = statistics.mean(deltas)
        ax.hlines(level, min(deltas), max(deltas), color=color, alpha=0.55, linewidth=1)
        ax.scatter(deltas, [level - 0.13, level, level + 0.13], s=16, alpha=0.75, color=color, zorder=3)
        ax.scatter([center], [level], marker="D", s=33, facecolor=color, edgecolor="white", linewidth=0.6, zorder=4)
    span = max(all_deltas) - min(all_deltas)
    ax.set_xlim(min(all_deltas) - 0.10 * span, max(all_deltas) + 0.09 * span)
    ax.set_yticks(range(len(MODELS)), labels=list(MODELS.values()))
    ax.invert_yaxis()
    ax.axvline(0, linewidth=0.8, color="#63676f", linestyle=":")
    ax.set_xlabel("Paired BPD difference vs. coupling")
    ax.set_title(title, loc="left", pad=9)
    ax.grid(axis="x", color="#e4e6eb", linewidth=0.6)


def draw_precision(ax):
    data = json.loads((RESULTS / "trained_pair_polar_precision.json").read_text(encoding="utf-8"))["records"]
    for dtype, color in zip(("float32", "float16", "bfloat16"), ("#166759", "#397c8f", "#666a72")):
        rows = [row for row in data if row["model"] == "position_pair_polar_torus" and row["dtype"] == f"torch.{dtype}"]
        ax.plot([row["layers"] for row in rows], [row["state_roundtrip_forward_inverse"] for row in rows],
                marker="o", color=color, markersize=4, linewidth=1.3, label=dtype.upper() if dtype != "bfloat16" else "BF16")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([4, 8, 16, 32], labels=[4, 8, 16, 32])
    ax.set_xlabel("Number of layers under weight repetition")
    ax.set_ylabel("Worst relative reconstruction error")
    ax.set_title("Pair-polar + torus · independent latent inputs", loc="left", pad=9)
    ax.grid(axis="y", color="#e4e6eb", linewidth=0.6)
    ax.legend(loc="lower right", frameon=False, handlelength=1.2, fontsize=8)


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 6), layout="constrained")
    for (folder, title, split), ax in zip(SCORES, axes.flat):
        draw_scores(ax, folder, title, split)
    draw_precision(axes.flat[3])
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
