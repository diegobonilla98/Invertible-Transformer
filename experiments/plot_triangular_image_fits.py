import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results" / "stage_d_triangular_banded_fit_v1"
OUTPUT = ROOT / "plots" / "triangular_image_fits.pdf"
ARMS = (("symmetric_full", "Symmetric", "#526773", "s"),
        ("triangular_full", "Triangular", "#255d83", "o"),
        ("triangular_centered", "Centered triangular", "#7d5d83", "D"),
        ("dense_coupling", "Dense coupling", "#9d6638", "^"))


def main():
    score = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))["wall_time"]["arms"]
    ranks = json.loads((RESULTS / "rank_diagnostics.json").read_text(encoding="utf-8"))["rows"]
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, (likelihood, direction) = plt.subplots(1, 2, figsize=(7.85, 2.96))
    for i, (name, label, color, marker) in enumerate(ARMS):
        samples = score[name]["seed_means_bpd"]
        likelihood.hlines(i, min(samples), max(samples), color=color, linewidth=1)
        likelihood.scatter(samples, [i] * len(samples), color=color, marker=marker, s=22, zorder=3)
        likelihood.scatter(score[name]["bpd"], i, facecolors="none", edgecolors=color, marker="o", s=58,
                           linewidths=1, zorder=4)
        if name == "dense_coupling":
            continue
        values = np.asarray([check["singular_values"][:8] for row in ranks
                             if row["name"] == name and row["budget"] == "wall_time"
                             for check in row["layers"][1]["cross_pair"]])
        normalized = values / np.maximum(values[:, :1], 1e-14)
        typical = np.median(normalized, axis=0)
        direction.plot(np.arange(1, 9), typical, color=color, marker=marker, markersize=3.5,
                       label=label, linewidth=1.1)
    likelihood.set_title("Likelihood after 10 optimizer seconds", loc="left")
    likelihood.set_yticks(range(len(ARMS)), labels=[label for _, label, _, _ in ARMS])
    likelihood.set_ylim(3.55, -0.55)
    likelihood.set_xlabel("Development BPD")
    likelihood.grid(axis="x", color="#e7eaec", linewidth=0.6)
    direction.set_title("Four-band receiver response", loc="left")
    direction.set_xticks(np.arange(1, 9))
    direction.set_ylim(1e-6, 2)
    direction.set_yscale("log")
    direction.set_ylabel("Median fraction of leading singular value")
    direction.set_xlabel("Singular value index")
    direction.grid(axis="y", color="#e7eaec", linewidth=0.6)
    direction.legend(frameon=False, loc="upper right", fontsize=8)
    figure.subplots_adjust(wspace=0.34, left=0.172, right=0.98, bottom=0.18, top=0.89)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
