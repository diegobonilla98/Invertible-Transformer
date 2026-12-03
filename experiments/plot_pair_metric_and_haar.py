import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "pair_metric_and_haar.pdf"
GREEN = "#245b53"
BLUE = "#52758d"
ORANGE = "#a26830"


def load(name, file):
    return json.loads((RESULTS / name / file).read_text(encoding="utf-8"))


def density_panel(axis):
    study = "stage_e_pair_metric_density_v1"
    lengths = [32, 128, 512]
    estimates = load(study, "summary.json")["wall_time"]
    oracle = load(study, "controls.json")
    arms = (("adaptive_joint", "Adaptive, joint", GREEN, "o"), ("adaptive_local", "Adaptive, local", BLUE, "s"),
            ("fixed_cross", "Fixed, complementary", ORANGE, "^"), ("fixed_same", "Fixed, same layout", "#817285", "D"))
    for arm, label, color, marker in arms:
        rows = [estimates[str(length)][arm] for length in lengths]
        axis.errorbar(lengths, [row["excess_nats_per_coord"] for row in rows], yerr=[row["seed_sd"] for row in rows],
                      color=color, marker=marker, markersize=4, capsize=2, linewidth=1.1, label=label)
    floor = [oracle[str(length)]["population_factorized_quadrature"] for length in lengths]
    axis.plot(lengths, floor, linestyle="--", linewidth=1.0, color="#727b83", label="Best product estimate")
    axis.set_xscale("log", base=2)
    axis.set_xticks(lengths, labels=list(map(str, lengths)))
    axis.set_yscale("log")
    axis.set_ylim(0.0017, 0.118)
    axis.set_yticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.10], labels=[".002", ".005", ".01", ".02", ".05", ".10"])
    axis.yaxis.set_minor_locator(NullLocator())
    axis.set_xlabel("Held sequence length")
    axis.set_ylabel("Excess NLL (nats/coordinate)")
    axis.set_title("Complementary phase layouts", loc="left")
    axis.grid(axis="y", color="#e4e6e8", linewidth=0.6)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, -0.22), fontsize=8,
                ncols=2, handlelength=1.2, columnspacing=0.8)


def jena_panel(axis):
    directory = RESULTS / "stage_e_jena_haar_residual_v1"
    records = [json.loads(row) for row in (directory / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    baseline = json.loads((directory / "calibration.json").read_text(encoding="utf-8"))["static_nll"]
    arms = (("shared_linear_affine", "Linear coupling", ORANGE), ("shared_dense_spline", "Dense spline", ORANGE),
            ("lag_joint", "Adjacent joint", GREEN), ("lag_local", "Adjacent local", BLUE),
            ("metric_joint", "Adaptive cycle", GREEN), ("metric_fixed", "Fixed cycle", BLUE))
    for i, (arm, _, color) in enumerate(arms):
        scores = [row["validation"]["mean_nll_nats_per_coord"] for row in records
                  if row["name"] == arm and row["budget"] == "wall_time"]
        axis.hlines(i, min(scores), max(scores), color=color, linewidth=1.1)
        axis.scatter(scores, [i] * len(scores), s=19, color=color, zorder=3)
    axis.axvline(baseline, linestyle="--", linewidth=1, color="#727b83")
    axis.annotate("Frozen prefix", (baseline, 5.85), xytext=(-3, 0), textcoords="offset points", ha="right", color="#555f65")
    axis.set_yticks(range(len(arms)), labels=[label for _, label, _ in arms])
    axis.set_ylim(6.3, -0.6)
    axis.set_xlim(0.6927, 0.7010)
    axis.set_xticks([0.694, 0.696, 0.698, 0.700])
    axis.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axis.set_xlabel("Development NLL (nats/coordinate)")
    axis.set_title("Jena with common Haar prefix", loc="left")
    axis.grid(axis="x", color="#e4e6e8", linewidth=0.6)


def main():
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 2, figsize=(7.85, 3.20), gridspec_kw={"width_ratios": [1.03, 1]}, layout="constrained")
    density_panel(axes[0])
    jena_panel(axes[1])
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
