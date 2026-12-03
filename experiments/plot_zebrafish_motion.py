import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_release as release


OUTPUT = Path(__file__).parent / "plots" / "zebrafish_motion.pdf"
MAIN = (("pre_phase_minus_post_phase", "Phase after whitening"),
        ("pre_phase_minus_pre_affine", "Physical affine"),
        ("pre_phase_minus_pre_detail", "Physical detail"),
        ("pre_phase_minus_post_dense_spline", "Residual spline coupling"),
        ("pre_phase_minus_post_temporal", "Residual bivariate"))
WIDE = (("pre_phase_wide_minus_post_phase_wide", "Wide phase after whitening"),
        ("pre_phase_wide_minus_pre_temporal", "Physical bivariate"),
        ("pre_phase_wide_minus_post_temporal", "Residual bivariate"),
        ("pre_phase_wide_minus_pre_phase", "Narrow physical phase"))


def panel(ax, evidence, labels, title):
    for budget, name, offset, color, marker in (("updates", "600 updates", -0.13, "#17677c", "o"),
                                                ("wall_time", "6 optimizer seconds", 0.13, "#955024", "s")):
        for i, (key, _) in enumerate(labels):
            entry = evidence[budget]["paired"][key]
            mean = entry["candidate_minus_reference"]
            low, high = entry["two_sided_95"]
            ax.errorbar(mean, i + offset, xerr=[[max(0., mean - low)], [max(0., high - mean)]],
                        color=color, fmt=marker, capsize=2, markersize=4, label=name if i == 0 else None)
    ax.set_title(title, loc="left")
    ax.set_xlabel("Negative log likelihood difference (nats / vector)")
    ax.set_yticks(range(len(labels)), [label for _, label in labels])
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.23), ncol=2, fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.axvline(0, color="#899499", lw=1, linestyle="--")
    ax.grid(axis="x", color="#e1e4e6")
    ax.set_axisbelow(True)


def main():
    primary = json.loads(release.RESULT.read_text(encoding="utf-8"))["adjudication"]
    wide = json.loads((capacity.ROOT / "held_capacity.json").read_text(encoding="utf-8"))["adjudication"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.8))
    panel(a, primary, MAIN, "Physical phase-window contrasts")
    panel(b, wide, WIDE, "Wide phase-window contrasts")
    fig.tight_layout(w_pad=2.3)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
