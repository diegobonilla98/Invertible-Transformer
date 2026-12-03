import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "learned_metric_and_signed_wind.pdf"
GREEN = "#245b53"
BLUE = "#52758d"
ORANGE = "#a26830"


def load_runs(name):
    source = RESULTS / name / "runs.jsonl"
    return [json.loads(row) for row in source.read_text(encoding="utf-8").splitlines()]


def metric_panel(axis):
    lengths = [32, 128, 512]
    generic = load_runs("stage_e_query_pair_metric_v1")
    role = load_runs("stage_e_role_pair_metric_v1")
    arms = ((generic, "joint", "Generic joint", ORANGE, "^"), (role, "joint", "Role joint", GREEN, "o"),
            (role, "pooled", "Labeled pool", BLUE, "s"), (role, "exchange", "Exchange pool", "#817285", "D"))
    for data, arm, label, color, marker in arms:
        rows = [row for row in data if row["mode"] == arm and row["budget"] == "wall_time"]
        groups = [[row["held"][str(length)]["receiver_kappa_rmse"] for row in rows] for length in lengths]
        axis.errorbar(lengths, [mean(group) for group in groups], yerr=[stdev(group) for group in groups], label=label,
                      color=color, marker=marker, markersize=4, capsize=2, linewidth=1.1)
    axis.set_xscale("log", base=2)
    axis.set_xticks(lengths, labels=list(map(str, lengths)))
    axis.set_ylim(0.06, 0.53)
    axis.set_xlabel("Held sequence length")
    axis.set_ylabel("Receiver metric RMSE")
    axis.set_title("Learned radius allocation", loc="left")
    axis.grid(axis="y", color="#e4e6e8", linewidth=0.6)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, -0.22),
                ncols=2, fontsize=8, handlelength=1.2, columnspacing=0.8)


def wind_panel(axis):
    name = "stage_e_jena_fused_radial_v1"
    rows = load_runs(name)
    reference = json.loads((RESULTS / name / "calibration.json").read_text(encoding="utf-8"))["static_nll"]
    arms = (("signed_fused", "Fused signed", GREEN), ("shared_linear_affine", "Linear coupling", ORANGE),
            ("signed_joint", "Native signed", BLUE))
    for index, (arm, _, color) in enumerate(arms):
        scores = [row["validation"]["mean_nll_nats_per_coord"] for row in rows if row["name"] == arm]
        axis.hlines(index, min(scores), max(scores), color=color, linewidth=1.1)
        axis.scatter(scores, [index] * len(scores), s=19, color=color, zorder=3)
    axis.axvline(reference, linestyle="--", linewidth=1, color="#727b83")
    axis.annotate("Frozen prefix", (reference, 2.45), xytext=(-3, 0), textcoords="offset points", ha="right", color="#555f65")
    axis.set_yticks(range(len(arms)), labels=[label for _, label, _ in arms])
    axis.set_ylim(2.8, -0.6)
    axis.set_xlim(0.6914, 0.7012)
    axis.set_xticks([0.692, 0.694, 0.696, 0.698, 0.700])
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis.set_xlabel("Development NLL (nats/coordinate)")
    axis.set_title("Jena with matched wall time", loc="left")
    axis.grid(axis="x", color="#e4e6e8", linewidth=0.6)


def main():
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(7.85, 3.08), gridspec_kw={"width_ratios": [1, 1]}, layout="constrained")
    metric_panel(axes[0])
    wind_panel(axes[1])
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
