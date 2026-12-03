import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from experiments.cross_site_naps_confirmation_fp64 import RESULT


OUTPUT = RESULT.parents[1].parent / "plots" / "canada_naps_confirmation.pdf"
STATIONS = {"050103": "Montréal", "050308": "Québec", "100110": "Burnaby", "101003": "Abbotsford", "101101": "Chilliwack"}


def main():
    record = json.loads(RESULT.read_bytes())
    primary = record["lengths"]["64"]["future_unseen"]
    stations, counts = np.unique(primary["metadata"]["station"], return_counts=True)
    margin = record["design"]["noninferiority_margin"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.7, 3.25), gridspec_kw={"width_ratios": [1, 1.65]})
    for level, (site, count) in enumerate(zip(stations, counts, strict=True)):
        color = "#3e7880" if site.startswith("05") else "#6c6388"
        left.barh(level, count, height=0.5, color=color)
        left.text(count + 2, level, str(count), va="center", color=color)
    left.axvline(36, color="#666969", ls=":", lw=1.1)
    left.set_xlim(0, 120)
    left.set_yticks(range(len(stations)), [STATIONS[site] for site in stations])
    left.invert_yaxis()
    left.set_xlabel("Eligible windows, minimum 36 per station")
    left.set_title("Future-station coverage", loc="left")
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
    right.axvline(margin, color="#5e6369", ls=":", lw=1.1)
    right.set_yticks(range(len(labels)), labels)
    right.set_ylim(-0.65, len(labels) - 0.35)
    right.invert_yaxis()
    right.set_xlabel("Joint radial minus reference, nats per coordinate")
    right.xaxis.set_major_locator(MaxNLocator(nbins=6))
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
