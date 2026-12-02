import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "adaptive_cycle_and_jena.pdf"
GREEN = "#245b53"
BLUE = "#52758d"
ORANGE = "#a26830"


def adaptive_plot(axis):
    results = json.loads((RESULTS / "stage_b_adaptive_cycle_transfer_v1" / "summary.json").read_text(encoding="utf-8"))
    lengths = results["config"]["test_lengths"]
    arms = (("adaptive_one", "Adaptive", GREEN, "o"), ("fixed_one", "Fixed", BLUE, "s"),
            ("fixed_two_shifted", "Fixed, shifted", ORANGE, "^"))
    for arm, label, color, marker in arms:
        rows = [row for row in results["seeds"] if row["mode"] == arm]
        groups = [[row["metrics"][str(length)]["independent_inverse"]["relative_cartesian_rmse"] for row in rows] for length in lengths]
        axis.errorbar(lengths, [mean(group) for group in groups], yerr=[stdev(group) for group in groups],
                      marker=marker, markersize=4, capsize=2, linewidth=1.2, color=color, label=label)
    axis.set_xscale("log", base=2)
    axis.set_xticks(lengths, labels=list(map(str, lengths)))
    axis.set_ylim(0.019, 0.081)
    axis.set_yticks([0.025, 0.050, 0.075])
    axis.set_xlabel("Held sequence length")
    axis.set_ylabel("Relative inverse RMSE")
    axis.set_title("Adaptive phase allocation", loc="left")
    axis.grid(axis="y", color="#e4e6e8", linewidth=0.6)
    axis.legend(frameon=False, loc="center right", handlelength=1.3, labelspacing=0.5)


def jena_plot(axis):
    directory = RESULTS / "stage_e_jena_odds_transformer_v1"
    records = [json.loads(row) for row in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["wall_time"]
    baseline = summary["odds_joint"]["validation_nll"] - summary["odds_joint"]["paired"]["static_odds"]["difference_mean"]
    arms = (("shared_linear_affine", "Odds + linear coupling", ORANGE),
            ("shared_dense_spline", "Odds + dense spline", ORANGE),
            ("odds_joint", "Odds + joint attention", GREEN),
            ("odds_local", "Odds + local", BLUE),
            ("dense_affine", "Dense affine", ORANGE),
            ("dense_spline", "Dense spline", ORANGE))
    for index, (arm, _, color) in enumerate(arms):
        scores = [row["validation"]["mean_nll_nats_per_coord"] for row in records
                  if row["name"] == arm and row["budget"] == "wall_time"]
        axis.hlines(index, min(scores), max(scores), color=color, linewidth=1.1)
        axis.scatter(scores, [index] * len(scores), s=19, color=color, zorder=3)
    axis.axvline(baseline, linestyle="--", linewidth=1, color="#727b83")
    axis.annotate("Static odds", (baseline, 5.65), xytext=(3, 0), textcoords="offset points", color="#555f65")
    axis.set_yticks(range(len(arms)), labels=[label for _, label, _ in arms])
    axis.set_ylim(6.1, -0.5)
    axis.set_xlim(0.695, 0.733)
    axis.set_xticks([0.70, 0.71, 0.72, 0.73])
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.set_xlabel("Development NLL (nats/coordinate)")
    axis.set_title("Calibrated Jena wind, 2014", loc="left")
    axis.grid(axis="x", color="#e4e6e8", linewidth=0.6)


def main():
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(7.85, 2.85), gridspec_kw={"width_ratios": [1, 1.15]}, layout="constrained")
    adaptive_plot(axes[0])
    jena_plot(axes[1])
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
