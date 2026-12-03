import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
OUTPUT = ROOT / "plots" / "monomial_noaa.pdf"
ARMS = ("monomial_radial", "monomial_angle", "monomial_axis", "signed_fused", "shared_dense_spline")
LABELS = ("Radius only", "Angle only", "Unsigned remote", "Fused signed radial", "Dense spline")


def main():
    results = json.loads((RESULTS / "stage_e_monomial_noaa_v1" / "confirmation_corrected_fp64.json").read_text())
    timings = json.loads((RESULTS / "monomial_noaa_scaling.json").read_text())["arms"]
    figure, (likelihood, latency) = plt.subplots(1, 2, figsize=(8.6, 3.8), gridspec_kw={"width_ratios": [1.28, 1]})
    for mode, label, offset, color, marker in (("updates", "600 updates", -0.12, "#1a6c85", "o"),
                                              ("wall_time", "8 optimizer seconds", 0.12, "#a25c30", "s")):
        for index, name in enumerate(ARMS):
            entry = results["adjudication"][mode]["paired"][name]
            mean = entry["candidate_minus_reference"] * 1000
            lower, upper = np.asarray(entry["two_sided_95"]) * 1000
            likelihood.errorbar(mean, index + offset, xerr=[[mean - lower], [upper - mean]], fmt=marker, markersize=4,
                                color=color, capsize=2, label=label if index == 0 else None)
    likelihood.set_title("Held NOAA wind", loc="left")
    likelihood.set_yticks(range(len(LABELS)), LABELS)
    likelihood.set_ylim(4.5, -0.5)
    likelihood.set_xlabel("Joint minus control (millinats / coordinate)")
    likelihood.axvline(0, color="#899499", lw=1, linestyle="--")
    likelihood.grid(axis="x", color="#e1e4e6")
    likelihood.legend(loc="upper center", fontsize=8, frameon=False, ncol=2, bbox_to_anchor=(0.5, -0.22))
    lengths = (32, 128, 512, 2048)
    for name, label, color, point in zip(("monomial_joint", "signed_fused", "shared_dense_spline"),
                                         ("Monomial joint", "Fused signed radial", "Dense spline"),
                                         ("#1a6c85", "#50875b", "#a25c30"), ("o", "D", "s")):
        run = [timings[name][f"1x{size}"]["forward_and_ld"]["median_ms"] for size in lengths]
        latency.plot(lengths, run, marker=point, ms=4, color=color, label=label)
    latency.set_title("Forward and exact log determinant", loc="left")
    latency.set_xscale("log", base=2)
    latency.set_xticks(lengths, lengths)
    latency.set_xlabel("Sequence length, batch 1")
    latency.set_ylabel("Captured replay (ms)")
    latency.grid(axis="y", color="#e1e4e6")
    latency.legend(loc="upper left", fontsize=8, frameon=False)
    for axis in (likelihood, latency):
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
    figure.tight_layout(w_pad=2.2)
    figure.savefig(OUTPUT, bbox_inches="tight")


if __name__ == "__main__":
    main()
