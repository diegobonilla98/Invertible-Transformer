import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


ROOT = Path(__file__).parent
RESULT = ROOT / "results" / "stage_e_noaa_wind_v1" / "confirmation.json"
OUTPUT = ROOT / "plots" / "noaa_confirmation.pdf"
ARMS = (("shared_linear_affine", "Linear affine coupling"), ("shared_dense_spline", "Dense spline coupling"),
        ("sign_blind", "Sign-blind radial"), ("signed_pool", "Signed pooled radial"))
BLUE = "#285677"
GRAY = "#55616a"
ORANGE = "#9c652f"


def main():
    confirmation = json.loads(RESULT.read_text(encoding="utf-8"))
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(1, 2, sharey=True, figsize=(7.85, 2.85))
    for axis, (budget, title) in zip(axes, (("updates", "600 updates"), ("wall_time", "8 seconds")), strict=True):
        data = confirmation["budgets"][budget]
        margin = 1e3 * data["noninferiority_margin_nats_per_coord"]
        axis.axvline(0, color="#89939a", linewidth=0.85, zorder=1)
        axis.axvline(margin, color=ORANGE, linewidth=1.1, linestyle="--", zorder=1)
        axis.axhline(1.5, color="#dce0e3", linewidth=0.7, zorder=1)
        for index, (arm, _) in enumerate(ARMS):
            comparison = data["overall"]["comparisons"][arm]
            estimate = 1e3 * comparison["candidate_minus_reference"]
            low, high = (1e3 * value for value in comparison["two_sided_95"])
            upper = 1e3 * comparison["one_sided_95_upper"]
            color = BLUE if index < 2 else GRAY
            axis.errorbar(estimate, index, xerr=[[estimate - low], [high - estimate]], color=color,
                          marker="o", markerfacecolor=color if index < 2 else "white",
                          markersize=4, capsize=2, linewidth=1.1, zorder=3)
            if index < 2:
                axis.scatter(upper, index, marker="D", s=13, color=color, zorder=4)
        axis.set(xlim=(-6.1, 5.85), ylim=(3.55, -0.55), xticks=[-6, -4, -2, 0, 2, 4], title=title)
        axis.grid(axis="x", color="#e9ebed", linewidth=0.55)
        axis.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(ARMS)), labels=[label for _, label in ARMS])
    figure.supxlabel("Signed radial minus comparator NLL (millinats per coordinate)", x=0.595, y=0.245, fontsize=9)
    labels = [Line2D([], [], marker="o", color=BLUE, markersize=4, label="Mean and 95% interval"),
              Line2D([], [], marker="D", color=BLUE, linestyle="none", markersize=3.5, label="Primary 95% upper bound"),
              Line2D([], [], color=ORANGE, linestyle="--", label="Prespecified margin")]
    figure.legend(handles=labels, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=8)
    figure.subplots_adjust(left=0.225, right=0.98, top=0.86, bottom=0.36, wspace=0.11)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
