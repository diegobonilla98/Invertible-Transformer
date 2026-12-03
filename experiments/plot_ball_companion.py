import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "ball_companion_image.pdf"
ARMS = {
    "ball_angular": ("Euclidean angular", "#18746c", "D"),
    "ball_rotation": ("Euclidean rotation", "#657b94", "s"),
    "extra_coordinate": ("Extra scalar", "#986d33", "^"),
    "fourth_norm": ("Fourth-norm angular", "#775992", "P"),
    "dense_coupling": ("Dense coupling", "#40372e", "*"),
}
BASE = "stage_d_ball_companion_fit_v1"
FOURTH = "stage_d_fourth_norm_companion_fit_v1"
LATE = "stage_d_ball_companion_late_v1"


def summary(run, budget):
    return json.loads((RESULTS / run / "summary.json").read_text(encoding="utf-8"))[budget]["arms"]


def draw(axis, row, name, arms):
    _, color, marker = ARMS[name]
    difference = np.asarray(arms[name]["seed_means_bpd"]) - arms["anchor_full"]["seed_means_bpd"]
    axis.hlines(row, difference.min(), difference.max(), color=color, alpha=0.7, lw=1.5)
    axis.scatter(difference, [row] * len(difference), color=color, marker=marker, s=22, zorder=3)
    axis.scatter(difference.mean(), row, color=color, facecolors="none", s=52, zorder=4)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), sharey=True)
    for axis, title, run, budget in zip(
        axes, ("600 updates", "10 optimizer seconds", "2,320 updates"), (BASE, BASE, LATE),
        ("updates", "wall_time", "updates"), strict=True,
    ):
        data = summary(run, budget)
        if run == BASE:
            draw(axis, 3, "fourth_norm", summary(FOURTH, budget))
        for row, name in enumerate(ARMS):
            if name in data:
                draw(axis, row, name, data)
        axis.set_ylim(4.6, -0.6)
        axis.set_xlim(-0.15, 0.045)
        axis.set_xticks((-0.15, -0.10, -0.05, 0, 0.04))
        axis.set_title(title, loc="left")
        axis.axvline(0, color="#8c9090", linestyle="--", lw=1)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color="#e1e4e6")
        axis.set_axisbelow(True)
    axes[0].set_yticks(range(len(ARMS)), [row[0] for row in ARMS.values()])
    fig.supxlabel("Development bits per dimension minus the scalar anchor, paired by seed and fit cohort", fontsize=9)
    fig.tight_layout(pad=0.8, w_pad=1)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
