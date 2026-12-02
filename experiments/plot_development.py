import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt


plt.switch_backend("Agg")
ROOT = Path(__file__).parent
METRIC = "uniform_dequantization_upper_bound_bpd"
MODEL_LABELS = {
    "rational_torus": "Rational features",
    "spline_torus": "Spline features",
    "spline_torus_scalar": "Shared scalar warp",
    "spline_torus_singular": "Singular-value warp",
    "spline_torus_probe": "Moving probe",
    "spline_coupling": "Spline coupling",
    "extra_pointwise_spline": "Extra spline",
    "moving_fibre_spline": "Moving-fibre spline",
    "weighted_two_probe": "Weighted probe pair",
    "directional_probe": "Directional probe",
    "normalized_singular": "Normalized spectral warp",
    "static_patch_pairs": "Static patch rotation",
    "mean_query_patch_pairs": "Mean-query patch rotation",
    "linear_patch_pairs": "Full-query patch rotation",
    "grouped_rqs": "Grouped rational-quadratic",
    "grouped_quadratic_mean": "Grouped quadratic · mean query",
    "grouped_quadratic": "Grouped quadratic · full queries",
}
COLORS = ("#003e78", "#00917c", "#b2521d")


def load_study(folder):
    results = ROOT / "results" / folder
    config = json.loads((results / "config.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (results / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    keyed = {(row["seed"], row["model"]): row["development"][METRIC] for row in rows}
    expected = {(seed, name) for seed in config["seeds"] for name in config["models"]}
    assert len(rows) == len(expected) and set(keyed) == expected
    return {name: [keyed[seed, name] for seed in config["seeds"]] for name in config["models"]}


def draw(axis, grouped, minimum, maximum):
    for row, (name, values) in enumerate(grouped.items()):
        color = COLORS[0] if name == "spline_coupling" else "#333c4f"
        mean = statistics.mean(values)
        axis.hlines(row, min(values), max(values), color=color, alpha=0.36, linewidth=1.5)
        for value, offset, point_color in zip(values, (-0.08, 0, 0.08), COLORS):
            axis.scatter(value, row + offset, s=22, color=point_color, alpha=0.80, linewidths=0)
        axis.scatter(mean, row, s=64, marker="D", facecolor="white", edgecolor=color, zorder=5, linewidths=1.25)
    axis.set_yticks(range(len(grouped)), [MODEL_LABELS[name] for name in grouped])
    axis.set_ylim(len(grouped) - 0.45, -0.55)
    axis.set_xlim(minimum, maximum)
    axis.set_xlabel("Development bits per dimension  ·  lower is better", fontsize=9)
    axis.grid(axis="x", alpha=0.22, linewidth=0.8, zorder=-1)
    axis.tick_params(axis="both", labelsize=9, length=0)
    for spine in ("top", "left", "right"):
        axis.spines[spine].set_visible(False)
    axis.spines["bottom"].set_color("#aeb6c4")


def main():
    initial = load_study("stage_d_gram_lift_v1")
    followup = load_study("stage_d_gram_followup_v1")
    exchange = load_study("stage_d_paired_exchange_v1")
    fibres = load_study("stage_d_grouped_fibre_v1")
    figure, axes = plt.subplots(2, 1, figsize=(7.1, 6.35), height_ratios=(6, 12.5), layout="constrained")
    axes[0].set_title("Feature shell and first Gram lifts", loc="left", fontsize=11, fontweight="semibold")
    draw(axes[0], initial, 3.74, 4.26)
    axes[1].set_title("Matched refinements on the same development split", loc="left", fontsize=11,
                      fontweight="semibold")
    compared = {**followup, **exchange, **fibres, "spline_coupling": initial["spline_coupling"]}
    lower = min(3.75, min(min(values) for values in compared.values()) - 0.01)
    upper = max(3.9, max(max(values) for values in compared.values()) + 0.01)
    draw(axes[1], compared, lower, upper)
    figure.savefig(ROOT / "plots" / "stage_d_development.png", dpi=210)
    plt.close(figure)


if __name__ == "__main__":
    main()
