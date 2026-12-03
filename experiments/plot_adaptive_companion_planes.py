import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "adaptive_companion_planes.pdf"
TERMINAL = (
    ("canonical", "Canonical", "#54647e", "s"),
    ("random", "Random", "#807d86", "o"),
    ("spectral", "Spectral", "#2d8276", "D"),
    ("donor_permuted_frame", "Shuffled frame", "#8e644f", "^"),
    ("spectral_local", "Spectral local", "#8f6b90", "v"),
    ("learned", "Learned", "#176d4d", "P"),
)
CONTINUATION = (
    ("fixed_torus", "Fixed torus", "#54647e", "s"),
    ("adaptive_sphere", "Learned sphere", "#157975", "D"),
    ("adaptive_torus", "Learned torus", "#207085", ">"),
    ("spectral_torus", "Spectral init.", "#2d8276", "P"),
    ("permuted_torus", "Shuffled init.", "#8e644f", "^"),
    ("independent_torus", "Independent", "#8f6b90", "v"),
)
CONTEXT = (
    ("center_matched", "Center matched", "#956035", "s"),
    ("contextual_torus", "Contextual frame", "#176d4d", "P"),
)


def points(axis, values, height, color, marker):
    axis.hlines(height, min(values), max(values), color=color, alpha=0.65)
    axis.scatter(values, [height] * len(values), color=color, s=22, marker=marker, zorder=3)
    axis.scatter(np.mean(values), height, edgecolors=color, facecolors="none", s=52, zorder=4)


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
    frozen = json.loads((RESULTS / "natural_companion_plane_probe_v1" / "summary.json").read_bytes())
    learned = json.loads((RESULTS / "stage_d_adaptive_companion_planes_v1" / "summary.json").read_bytes())
    contextual = json.loads((RESULTS / "stage_d_contextual_companion_planes_v1" / "summary.json").read_bytes())
    fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.25), gridspec_kw={"width_ratios": [1.05, 1.15, 0.9]})
    for row, (arm, _, color, marker) in enumerate(TERMINAL):
        points(axes[0], np.asarray(frozen[arm]["seed_gains"]) * 1000, row, color, marker)
    for row, (arm, _, color, marker) in enumerate(CONTINUATION):
        for offset, budget, style in ((-0.15, "updates", marker), (0.15, "wall_time", "o")):
            scores = learned[budget]["arms"]
            values = np.asarray(scores["anchor_full"]["seed_means_bpd"]) - scores[arm]["seed_means_bpd"]
            points(axes[1], values * 1000, row + offset, color, style)
    for row, (arm, _, color, marker) in enumerate(CONTEXT):
        for offset, budget, style in ((-0.13, "updates", marker), (0.13, "wall_time", "o")):
            scores = contextual[budget]["arms"]
            values = np.asarray(scores["adaptive_torus"]["seed_means_bpd"]) - scores[arm]["seed_means_bpd"]
            points(axes[2], values * 1000, row + offset, color, style)
    decorate(axes[0], "Frozen terminal scoring", [a[1] for a in TERMINAL], "Gain over scalar (mBPD)")
    decorate(axes[1], "Early-layer continuation", [a[1] for a in CONTINUATION], "Gain over scalar (mBPD)")
    decorate(axes[2], "Contextual continuation", [a[1] for a in CONTEXT], "Gain over static (mBPD)")
    fig.text(0.65, 0.01, "Upper rows: 800 updates   Lower rows: six optimizer seconds", fontsize=8, ha="center")
    fig.tight_layout(pad=0.8, w_pad=1.1, rect=(0, 0.05, 1, 1))
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
