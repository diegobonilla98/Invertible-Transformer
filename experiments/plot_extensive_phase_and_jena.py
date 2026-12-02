import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


ROOT = Path(__file__).parent
OUTPUT = ROOT / "plots" / "extensive_phase_and_jena.pdf"
LENGTHS = (32, 128, 512)
COLORS = ("#245b53", "#52758d", "#8c6b94", "#a26830")


def load_runs(study):
    return [json.loads(row) for row in (ROOT / "results" / study / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def curve(axis, rows, key, label, color, marker, select):
    values = [[select(row, length)["excess_nats_per_plane"] for row in rows if row["name"] == key] for length in LENGTHS]
    axis.errorbar(LENGTHS, [mean(group) for group in values], yerr=[stdev(group) for group in values], marker=marker,
                  markersize=4, capsize=2, linewidth=1.2, color=color, label=label)


def displays(axis):
    axis.set_xscale("log", base=2)
    axis.set_xticks(LENGTHS, labels=list(map(str, LENGTHS)))
    axis.set_xlabel("Held sequence length")
    axis.set_ylabel("Excess NLL (nats/plane)")
    axis.grid(axis="y", color="#e4e6e8", linewidth=0.6)
    axis.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.03, -0.22), fontsize=8,
                ncols=2, handlelength=1.2, columnspacing=0.9)


def cycle_plot(axis):
    rows = [row for row in load_runs("stage_e_extensive_phase_cycle_v1") if row["budget"] == "wall_time"]

    def select(row, length):
        return row["heldout"][str(length)]

    for (key, label, marker), color in zip((('banked_factored', 'Joint', 'o'), ('banked_mean', 'Pooled', 's'),
                                            ('banked_local', 'Local', 'v'), ('dense_coupling', 'Dense coupling', 'D')), COLORS):
        curve(axis, rows, key, label, color, marker, select)
    floor = [mean(select(row, length)["independent_banks_analytic_floor"] for row in rows if row["name"] == "banked_factored")
             for length in LENGTHS]
    axis.plot(LENGTHS, floor, ":", linewidth=1.0, color="#728087", label="Bank floor")
    axis.set_ylim(0, 0.079)
    axis.set_title("Overlapping cycle", loc="left")
    displays(axis)


def dyadic_plot(axis):
    rows = load_runs("stage_e_dyadic_phase_v1")

    def select(row, length):
        return row["heldout"]["2"][str(length)]

    for (key, label, marker), color in zip((('dyadic_joint', 'Joint', 'o'), ('dyadic_local', 'Local', 's'),
                                            ('dyadic_cap_4', 'Span ≤4', 'v'), ('dense_coupling', 'Dense coupling', 'D')), COLORS):
        curve(axis, rows, key, label, color, marker, select)
    floor = [mean(select(row, length)["analytic_omitted_floor_nats_per_plane"] for row in rows if row["name"] == "dyadic_cap_4")
             for length in LENGTHS]
    axis.plot(LENGTHS, floor, ":", linewidth=1.0, color="#728087", label="Cap floor")
    axis.set_ylim(0, 0.219)
    axis.set_title("Dyadic characters", loc="left")
    displays(axis)


def jena_plot(axis):
    rows = load_runs("stage_e_jena_wind_v1")
    arms = (("dense_coupling", "Dense coupling"), ("linear_coupling", "Linear coupling"),
            ("torus_linear", "Torus attention"), ("cycle_mixed", "Mixed cycle"), ("spline_shell", "Spline shell"),
            ("cycle_only", "Banked cycle"))
    for i, (key, label) in enumerate(arms):
        scores = [row["test"]["mean_nll_nats_per_coord"] for row in rows if row["name"] == key]
        color = COLORS[3] if key.endswith("coupling") else COLORS[0] if "cycle" in key else COLORS[1]
        axis.hlines(i, min(scores), max(scores), color=color, linewidth=1.2)
        axis.scatter(scores, [i] * len(scores), s=19, color=color, zorder=3)
    axis.set_yticks(range(len(arms)), labels=[label for _, label in arms])
    axis.set_ylim(len(arms) - 0.3, -0.7)
    axis.set_xlim(0.777, 0.835)
    axis.set_xticks([0.78, 0.80, 0.82])
    axis.grid(axis="x", color="#e4e6e8", linewidth=0.6)
    axis.set_title("Jena wind, 2015–16", loc="left")
    axis.set_xlabel("Held NLL (nats/coordinate)")


def main():
    plt.rcParams.update({"font.size": 8.8, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, axes = plt.subplots(1, 3, figsize=(8.55, 2.85), layout="constrained")
    for draw, axis in zip((cycle_plot, dyadic_plot, jena_plot), axes):
        draw(axis)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
