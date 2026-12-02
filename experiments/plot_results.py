import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
COLORS = ("#08605c", "#b56329", "#777777", "#1a60a2", "#7346a6")
DISPLAY = {
    "gram_fit": "Gram-Cayley", "fibre_fit": "Positional fibre", "feature_only": "Feature only",
    "coupling_matched": "Matched coupling", "coupling_wide": "Wide coupling",
    "fixed_torus": "Fixed torus", "rotated_torus": "Rotated torus", "mixed_torus": "Mean-mode torus",
    "hybrid": "Gram + torus", "lorentz": "Lorentz", "coupling_positional": "Positional coupling",
    "balanced_matched": "Relative phase, correct matching", "balanced_wrong_route": "Wrong token matching",
    "balanced_wrong_head": "Wrong feature matching", "graph_affine": "Graph-informed affine",
    "exact_oracle": "Exact two-endpoint oracle",
}


def bars(ax, rows, tasks, models, metric, ylabel):
    index = {(row["task"], row["model"]): row for row in rows}
    positions = np.arange(len(tasks))
    for model_index, model in enumerate(models):
        measures = [index[(task, model)]["measures"]["test"][metric] for task, _ in tasks]
        means = [value["mean"] for value in measures]
        spreads = [value["sample_sd"] for value in measures]
        ax.bar(positions + (model_index - 2) * 0.145, means, width=0.135,
               yerr=spreads, capsize=2, label=DISPLAY[model], color=COLORS[model_index], zorder=3)
    ax.set_xticks(positions, [title for _, title in tasks])
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.24, zorder=0)


def plot_bc(folder):
    rows = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    models = ("gram_fit", "fibre_fit", "feature_only", "coupling_matched", "coupling_wide")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    bars(axes[0], rows, [
        ("score_rotation", "Score"), ("positional_rotation", "Positional"), ("relational_recovery", "Delayed"),
    ], models, "forward_nmse", "Held-out forward NMSE")
    axes[0].set_yscale("log")
    axes[0].set_title("Supervised recovery")
    bars(axes[1], rows, [
        ("relational_density", "Delayed tokens"), ("mixture_density", "Sequence mixture"),
    ], models, "excess_nats_per_coordinate", "Excess nats per coordinate")
    axes[1].set_title("Likelihood relative to the data oracle")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    figure.savefig(ROOT / "plots" / "stage_bc_pilot.png", dpi=180)
    plt.close(figure)


def plot_phase(folder, filename):
    rows = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if any(row["measures"]["test"]["excess_nats_per_coordinate"]["seeds"] < 3 for row in rows):
        return
    labels = [DISPLAY[row["model"]] for row in rows]
    metrics = [row["measures"]["test"]["excess_nats_per_coordinate"] for row in rows]
    align = [row["generated_phase_alignment"] for row in rows]
    y = np.arange(len(rows))
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, values, xlabel in (
        (axes[0], metrics, "Excess nats per coordinate"),
        (axes[1], align, "Mean matched-pair phase cosine"),
    ):
        ax.errorbar([v["mean"] for v in values], y, xerr=[v["sample_sd"] for v in values],
                    fmt="o", color=COLORS[0], capsize=3)
        ax.set_yticks(y, labels)
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", alpha=0.23)
    axes[0].axvline(0.08878988, color=COLORS[2], linestyle="--", label="Fixed-partition KL floor")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axvline(rows[0]["target_alignment"]["mean"], color=COLORS[2], linestyle="--", label="Teacher mean")
    axes[1].legend(frameon=False, fontsize=8)
    axes[0].invert_yaxis()
    figure.savefig(ROOT / "plots" / filename, dpi=180)
    plt.close(figure)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False})
    (ROOT / "plots").mkdir(exist_ok=True)
    plot_bc(ROOT / "results" / "stage_bc_pilot_v1")
    for folder, filename in (
        ("stage_e_phase_v1", "stage_e_phase.png"), ("stage_e_relative_v1", "stage_e_relative.png"),
    ):
        phase = ROOT / "results" / folder
        if (phase / "summary.json").exists():
            plot_phase(phase, filename)


if __name__ == "__main__":
    main()
