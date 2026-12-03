import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "mnist_companion_transfers.pdf"
FRAMES = "stage_d_mnist_companion_frames_v1"
CHARTS = "stage_d_mnist_compactified_companion_v1"
FUSION = "stage_d_mnist_fused_contextual_frame_v1"
ARMS = (
    (FRAMES, "contextual_torus", "Contextual frame", "#176d4d", "D"),
    (FRAMES, "center_matched", "Center matched", "#956035", "s"),
    (FRAMES, "adaptive_torus", "Adaptive static", "#56718b", ">"),
    (CHARTS, "compactified", "Compactified joint", "#226b87", "P"),
    (CHARTS, "radial", "Radial spline", "#88749b", "v"),
    (CHARTS, "coordinate", "Coordinatewise", "#926953", "^"),
    (FRAMES, "dense_coupling", "Dense coupling", "#40372e", "*"),
)
FUSED = (
    ("contextual_fused", "Fused", "#176d4d", "D"),
    ("contextual_torus", "Native", "#648087", "s"),
)


def results(study_name):
    return json.loads((RESULTS / study_name / "summary.json").read_bytes())


def plot_points(axis, values, height, color, marker):
    axis.hlines(height, min(values), max(values), color=color, alpha=0.65)
    axis.scatter(values, [height] * len(values), color=color, s=22, marker=marker, zorder=3)
    axis.scatter(np.mean(values), height, edgecolors=color, facecolors="none", s=58, zorder=4)


def decorate(axis, title, labels, xlabel):
    axis.set_ylim(len(labels) - 0.4, -0.6)
    axis.set_yticks(range(len(labels)), labels)
    axis.set_title(title, loc="left")
    axis.axvline(0, color="#8c9090", linestyle="--", lw=1)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.grid(axis="x", color="#e1e4e6")
    axis.set_axisbelow(True)
    axis.set_xlabel(xlabel)


def main():
    cases = {cohort: results(cohort) for cohort in (FRAMES, CHARTS, FUSION)}
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.2), gridspec_kw={"width_ratios": [1.12, 1, 0.84]})
    for row, (cohort, arm, _, color, marker) in enumerate(ARMS):
        for axis, budget in zip(axes[:2], ("updates", "wall_time"), strict=True):
            scores = cases[cohort][budget]["arms"]
            values = np.asarray(scores["anchor_full"]["seed_means_bpd"]) - scores[arm]["seed_means_bpd"]
            plot_points(axis, values * 1000, row, color, marker)
    second = cases[FUSION]["wall_time"]["arms"]
    for row, (arm, _, color, marker) in enumerate(FUSED):
        values = np.asarray(second["center_matched"]["seed_means_bpd"]) - second[arm]["seed_means_bpd"]
        plot_points(axes[2], values * 1000, row, color, marker)
    decorate(axes[0], "1,200 updates", [arm[2] for arm in ARMS], "Gain over scalar (mBPD)")
    decorate(axes[1], "10 optimizer seconds", [arm[2] for arm in ARMS], "Gain over scalar (mBPD)")
    decorate(axes[2], "Same-map fusion cohort", [arm[1] for arm in FUSED], "Gain over center (mBPD)")
    fig.tight_layout(pad=0.8, w_pad=1.2)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
