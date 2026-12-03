import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, ScalarFormatter


matplotlib.use("Agg")


ROOT = Path(__file__).parent
EXTERNAL = ROOT / "results/stage_e_zebrafish_departures_v1/external_results.json"
CUDA = ROOT / "results/benchmark_blocked_directional_cuda_v1.json"
OUTPUT = ROOT / "plots/zebrafish_departures_and_prefix.pdf"


def main():
    external = json.loads(EXTERNAL.read_text(encoding="utf-8"))
    cuda = json.loads(CUDA.read_text(encoding="utf-8"))
    fig, (score_axes, memory_axes) = plt.subplots(1, 2, figsize=(7.1, 3.2),
                                                gridspec_kw={"width_ratios": [1.32, 1]})
    contrasts = (
        ("circular_minus_phase", "Circular vs. phase"),
        ("ordered_prefix_minus_circular", "Prefix vs. circular"),
        ("ordered_neighbor_minus_circular", "Neighbor vs. circular"),
        ("ordered_blend_minus_circular", "Blend vs. circular"),
        ("ordered_blend_minus_temporal", "Blend vs. temporal"),
    )
    for index, (key, label) in enumerate(contrasts):
        trial = external["contrasts"][key]
        mean = trial["mean"]
        lower, upper = trial["two_sided_95"]
        score_axes.errorbar(mean, index, xerr=[[mean - lower], [upper - mean]],
                            color="#1e6e98" if mean < 0 else "#993b26",
                            marker="o", markersize=4, capsize=3, linestyle="none")
    score_axes.axvline(0, color="#555555", linestyle="--", linewidth=.8)
    score_axes.set_yticks(range(len(contrasts)), labels=[label for _, label in contrasts])
    score_axes.invert_yaxis()
    score_axes.set_title("External triad trials", loc="left")
    score_axes.set_xlabel("Paired NLL difference (nats / velocity)")
    score_axes.grid(axis="x", alpha=.20)
    score_axes.set_xlim(-.021, .068)
    width_32 = [row for row in cuda["rows"] if row["width"] == 32]
    sizes = [row["positions"] for row in width_32]
    for label, color, marker in (("materialized", "#666666", "s"), ("blocked", "#1e6e98", "o")):
        storage = [row["kernels"][label]["forward_vjp"]["peak_additional_allocated_bytes"] / 2**20
                   for row in width_32]
        memory_axes.plot(sizes, storage, label=label.capitalize(), color=color, marker=marker, markersize=4)
    memory_axes.set(xscale="log", yscale="log", xlabel="Pairs", ylabel="Peak extra CUDA memory (MiB)")
    memory_axes.xaxis.set_major_locator(FixedLocator(sizes))
    memory_axes.xaxis.set_major_formatter(ScalarFormatter())
    memory_axes.set_title("Directional kernel, width 32", loc="left")
    memory_axes.grid(axis="y", alpha=.20)
    memory_axes.legend(frameon=False, loc="upper left")
    for axes in (score_axes, memory_axes):
        axes.tick_params(labelsize=8, length=3)
        axes.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(pad=1.0, w_pad=1.2)
    fig.savefig(OUTPUT, metadata={"Title": "External zebrafish transfer and directional kernel memory"})
    plt.close(fig)


if __name__ == "__main__":
    main()
