import json
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS = Path(__file__).parent / "results"
OUTPUT = Path(__file__).parent / "plots" / "anisotropic_likelihood.pdf"
METHODS = {"moment_pooled": "Shared response, moment route",
           "moment_full": "Separate responses, moment route",
           "joint_gradient_full": "Separate responses, joint gradient"}
STUDIES = (("anisotropic", "Known source score", "o", "#405472", -0.10),
           ("hidden_source", "Hidden source direction", "D", "#20766f", 0.10))


def scatter(ax, values, height, marker, color, label):
    ax.hlines(height, min(values), max(values), color=color, alpha=0.55, linewidth=1)
    ax.scatter(values, [height] * len(values), color=color, marker=marker, s=24, label=label, zorder=3)


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, (likelihood, recall) = plt.subplots(1, 2, figsize=(9.4, 2.85), sharey=True, layout="constrained")
    for stem, label, marker, color, offset in STUDIES:
        path = RESULTS / f"stage_e_{stem}_chamber_likelihood.json"
        fit = json.loads(path.read_text(encoding="utf-8"))["rows"]
        for index, method in enumerate(METHODS):
            rows = [row["methods"][method]["64"] for row in fit]
            gaps = [row["teacher_minus_model"]["mean_nats_per_sample"] for row in rows]
            agreement = [100 * row["pair_recall"] for row in rows]
            scatter(likelihood, gaps, index + offset, marker, color, label if index == 0 else None)
            scatter(recall, agreement, index + offset, marker, color, None)
    for ax in (likelihood, recall):
        ax.set_ylim(len(METHODS) - 0.35, -0.65)
        ax.grid(axis="x", color="#e4e6eb", linewidth=0.65)
    likelihood.set_xscale("log")
    likelihood.set_xlabel("Gap to exact teacher (nats per sample)")
    likelihood.set_title("Held-out likelihood", loc="left")
    likelihood.set_yticks(range(len(METHODS)), labels=list(METHODS.values()), fontsize=8.5)
    recall.set_xlabel("Exact pair agreement (%)")
    recall.set_title("Held-out route agreement", loc="left")
    recall.set_xlim(93, 100)
    likelihood.legend(loc="lower right", fontsize=8, frameon=False)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
