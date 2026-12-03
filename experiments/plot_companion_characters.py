import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "companion_character_images.pdf"
ARMS = (
    ("stage_d_companion_characters_v1", "mixed_harmonic", "Mixed characters", "#147a70", "D"),
    ("stage_d_companion_characters_v1", "independent_harmonic", "Independent angles", "#57728d", "s"),
    ("stage_d_companion_characters_v1", "disk_rotation", "Disk rotation", "#9e692c", "^"),
    ("stage_d_equal_angle_companion_v1", "equal_angle", "Equal-angle action", "#76598e", "P"),
    ("stage_d_equal_angle_companion_v1", "independent_quotients", "Independent quotients", "#936482", "v"),
    ("stage_d_fused_companion_replay_v1", "ball_angular", "Spherical native", "#5a7468", "<"),
    ("stage_d_fused_companion_replay_v1", "ball_fused", "Spherical fused", "#2b6b46", ">"),
    ("stage_d_fused_companion_characters_v1", "mixed_fused", "Mixed fused", "#0f6860", "D"),
    ("stage_d_fused_companion_characters_v1", "independent_fused", "Independent fused", "#445f7a", "s"),
    ("stage_d_companion_characters_v1", "dense_coupling", "Dense coupling", "#382f29", "*"),
)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 4.15), sharey=True,
                             gridspec_kw={"width_ratios": [1.0, 1.0, 0.9]})
    for row, (cohort, arm, _, color, marker) in enumerate(ARMS):
        data = json.loads((RESULTS / cohort / "summary.json").read_text(encoding="utf-8"))
        for axis, budget in zip(axes[:2], ("updates", "wall_time"), strict=True):
            if budget not in data:
                continue
            scores = data[budget]["arms"]
            values = np.asarray(scores[arm]["seed_means_bpd"]) - scores["anchor_full"]["seed_means_bpd"]
            axis.hlines(row, values.min(), values.max(), color=color, alpha=0.65)
            axis.scatter(values, [row] * len(values), color=color, s=22, marker=marker, zorder=3)
            axis.scatter(values.mean(), row, edgecolors=color, facecolors="none", s=56, zorder=4)
        ratio = (data["wall_time"]["arms"][arm]["mean_updates"]
                 / data["wall_time"]["arms"]["anchor_full"]["mean_updates"])
        axes[2].scatter(ratio, row, color=color, s=32, marker=marker, zorder=3)
    for axis, title, zero in zip(axes, ("1,200 updates", "10 optimizer seconds", "Update throughput"), (0, 0, 1), strict=True):
        axis.set_ylim(len(ARMS) - 0.4, -0.6)
        axis.set_title(title, loc="left")
        axis.axvline(zero, color="#8c9090", linestyle="--", lw=1)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", color="#e1e4e6")
        axis.set_axisbelow(True)
    axes[0].set_xlim(-0.066, 0.035)
    axes[1].set_xlim(-0.094, 0.043)
    axes[2].set_xlim(0.58, 1.84)
    axes[0].set_yticks(range(len(ARMS)), [row[2] for row in ARMS])
    axes[0].set_xlabel("BPD minus scalar anchor")
    axes[1].set_xlabel("BPD minus scalar anchor")
    axes[2].set_xlabel("Updates / scalar anchor")
    fig.tight_layout(pad=0.85, w_pad=1)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
