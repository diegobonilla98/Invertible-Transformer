import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
OUT = ROOT / "plots" / "signed_carrier_image.pdf"
SIGNED = "stage_d_signed_carrier_fit_v1"
ROTATING = "stage_d_rotating_carrier_fit_v1"
ARMS = (
    (SIGNED, "triangular_full", "Factored triangular", "#495e6d", "o"),
    (SIGNED, "factor_balanced", "Balanced factor", "#887f3d", "v"),
    (SIGNED, "carrier_static", "Static signed carrier", "#666477", "s"),
    (SIGNED, "carrier_adaptive", "Adaptive signed carrier", "#126985", "^"),
    (SIGNED, "carrier_hybrid", "Hybrid signed carrier", "#5a527d", "P"),
    (ROTATING, "rotating_carrier", "Rotating carrier", "#0f775a", "D"),
    (ROTATING, "dense_chart_t1", "Dense chart, scale 1", "#94552c", "<"),
    (ROTATING, "dense_chart_t4", "Dense chart, scale 4", "#9d483c", ">"),
    (ROTATING, "dense_coupling", "Dense coupling", "#392c20", "*"),
)


def main():
    artifacts = {}
    for study in (SIGNED, ROTATING):
        location = ROOT / "results" / study
        scores = json.loads((location / "summary.json").read_text(encoding="utf-8"))["wall_time"]["arms"]
        spectrum = json.loads((location / "rank_diagnostics.json").read_text(encoding="utf-8"))["rows"]
        artifacts[study] = scores, spectrum
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1]})
    for index, (study, arm, label, color, marker) in enumerate(ARMS):
        scores, spectrum = artifacts[study]
        seeds = np.asarray(scores[arm]["seed_means_bpd"])
        left.plot([seeds.min(), seeds.max()], [index, index], color=color, alpha=0.65, lw=1.1)
        left.scatter(seeds, [index] * len(seeds), marker=marker, s=22, color=color, zorder=3)
        left.scatter([seeds.mean()], [index], marker="o", s=38, facecolors="none", edgecolors=color, zorder=4)
        if arm in {"triangular_full", "carrier_adaptive", "rotating_carrier", "dense_chart_t1", "dense_chart_t4"}:
            values = [audit["singular_values"][:8] for row in spectrum if row["name"] == arm and row["budget"] == "wall_time"
                      for audit in row["layers"][1]["cross_pair"]]
            right.plot(np.arange(1, 9), np.median(values, axis=0), color=color, marker=marker, ms=4, lw=1.4, label=label)
    left.set_yticks(range(len(ARMS)), [row[2] for row in ARMS])
    left.invert_yaxis()
    left.set_xlabel("Development bits per dimension")
    left.set_title("Likelihood after 10 optimizer seconds", loc="left")
    left.grid(axis="x", color="#e1e4e6")
    right.set_yscale("log")
    right.set_xticks(np.arange(1, 9))
    right.set_xlabel("Singular value index")
    right.set_ylabel("Median absolute singular value")
    right.set_title("Four-band receiver response", loc="left")
    right.grid(which="major", color="#e1e4e6")
    right.legend(frameon=False, loc="lower left", fontsize=8)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=0.9, w_pad=1.7)
    fig.savefig(OUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
