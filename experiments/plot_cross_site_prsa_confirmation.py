import json

import matplotlib.pyplot as plt
import numpy as np

from experiments.cross_site_prsa_confirmation import RESULT


OUTPUT = RESULT.parents[1].parent / "plots" / "beijing_cross_site_confirmation.pdf"


def main():
    record = json.loads(RESULT.read_text(encoding="utf-8"))
    primary = record["lengths"]["64"]["cells"]["future_unseen"]
    decision = record["decision"]
    counts = decision["site_window_counts"]
    minimum = record["design"]["minimum_site_windows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.7, 3.25), gridspec_kw={"width_ratios": [1, 1.65]})
    for level, (site, count) in enumerate(counts.items()):
        color = "#3e7880" if count >= minimum else "#a6533d"
        left.barh(level, count, height=0.46, color=color)
        if count < minimum:
            left.text(count - 2, level, str(count), ha="right", va="center", color="white")
        else:
            left.text(count + 2, level, str(count), va="center", color=color)
    left.axvline(minimum, color="#a6533d", ls="--", lw=1.1)
    left.set_xlim(0, 100)
    left.set_yticks(range(len(counts)), list(counts))
    left.invert_yaxis()
    left.set_xlabel(f"Eligible windows, minimum {minimum} per site")
    left.set_title("Future-site coverage", loc="left")
    metrics = (("linear_affine", "Linear affine", "#356a82"), ("dense_spline", "Dense spline", "#806045"),
               ("signed_pool", "Pooled radial", "#6d587d"))
    labels = []
    for level, (reference, label, color) in enumerate(metrics):
        labels.append(label)
        for offset, budget, marker in ((-0.18, "updates", "o"), (0.18, "wall_time", "s")):
            row = primary["summaries"][budget]["comparisons"][reference]
            mean = row["candidate_minus_reference"]
            ends = np.array(row["two_sided_95"])
            right.errorbar(mean, level + offset, xerr=np.abs(ends[:, None] - mean), marker=marker,
                           color=color, ms=4.5, capsize=2, lw=1.2,
                           label=("600 updates" if budget == "updates" else "8 seconds") if level == 0 else None)
    right.axvline(0, color="#5e6369", ls=":", lw=1.1)
    right.set_yticks(range(len(labels)), labels)
    right.set_ylim(-0.65, len(labels) - 0.35)
    right.invert_yaxis()
    right.set_xlabel("Joint radial minus reference, nats per coordinate")
    right.set_title("Paired likelihood differences", loc="left")
    right.legend(loc="lower left", frameon=False, fontsize=8)
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e1e4e6")
    fig.tight_layout(pad=0.9, w_pad=1.5)
    fig.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
