import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "anchor_capacity_image.pdf"
PAIRS = "stage_d_anchor_capacity_fit_v1"
GROUPS = "stage_d_multi_companion_fit_v1"
ARMS = (
    (PAIRS, "dense_chart_t1", "Sparse Gram chart", "#495e6d", "o"),
    (PAIRS, "gram_four_band", "Four-band Gram chart", "#77808a", "s"),
    (PAIRS, "anchor_three_masked", "Pair, 3 axes masked", "#928045", "v"),
    (PAIRS, "anchor_three_matched", "Pair, 3 axes compact", "#806045", "<"),
    (PAIRS, "anchor_full", "Pair, 5 axes", "#10786a", "D"),
    (GROUPS, "group_ten_masked", "Four rows, 10 axes", "#6e6490", "^"),
    (GROUPS, "group_full", "Four rows, 13 axes", "#534479", "P"),
    (PAIRS, "dense_coupling", "Dense coupling", "#392c20", "*"),
)


def main():
    cases = {}
    for study in (PAIRS, GROUPS):
        scores = json.loads((RESULTS / study / "summary.json").read_text(encoding="utf-8"))["wall_time"]["arms"]
        probes = json.loads((RESULTS / study / "local_movement.json").read_text(encoding="utf-8"))["rows"]
        cases[study] = scores, probes
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.05, 1]})
    for index, (study, arm, label, color, marker) in enumerate(ARMS):
        scores, probes = cases[study]
        seeds = np.asarray(scores[arm]["seed_means_bpd"])
        left.plot([seeds.min(), seeds.max()], [index, index], color=color, alpha=0.65, lw=1.1)
        left.scatter(seeds, [index] * len(seeds), marker=marker, s=22, color=color, zorder=3)
        left.scatter([seeds.mean()], [index], marker="o", s=38, facecolors="none", edgecolors=color, zorder=4)
        if arm in {"dense_chart_t1", "anchor_full", "group_full", "dense_coupling"}:
            movements = [[layer["relative_rms_movement"] for layer in row["layers"]] for row in probes if row["name"] == arm]
            right.plot(np.arange(1, 5), 100 * np.mean(movements, axis=0), marker=marker,
                       color=color, label=label, ms=4, lw=1.3)
    left.set_yticks(range(len(ARMS)), [row[2] for row in ARMS])
    left.invert_yaxis()
    left.set_xlabel("Development bits per dimension")
    left.set_title("Likelihood after 10 optimizer seconds", loc="left")
    right.set_yscale("log")
    right.set_ylim(0.9, 115)
    right.set_xticks(np.arange(1, 5))
    right.set_xlabel("Flow block")
    right.set_ylabel("Relative mixer movement (%)")
    right.set_title("Trained movement on 256 fitting inputs", loc="left")
    right.legend(loc="upper left", ncol=2, frameon=False, fontsize=8)
    for axis, grid in ((left, "x"), (right, "y")):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis=grid, color="#e1e4e6")
        axis.set_axisbelow(True)
    fig.tight_layout(pad=0.9, w_pad=1.7)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
