import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


ROOT = Path(__file__).parent
OUTPUT = ROOT / "plots" / "phase_depth_and_hyperedges.pdf"
GRAPH_LABELS = {"direct_second": "Matched edge, order 2", "connected": "Butterfly incl. long edge",
                "direct_local": "Matched edge, local radii", "adjacent_five": "Nearest neighbors, depth 5",
                "adjacent_four": "Nearest neighbors, depth 4", "disconnected": "Disconnected butterfly"}


def graph_plot(ax):
    rows = [json.loads(line) for line in (ROOT / "results/stage_e_phase_graph_v1/runs.jsonl").read_text(
        encoding="utf-8").splitlines()]
    for level, (key, label) in enumerate(GRAPH_LABELS.items()):
        measurements = [row["heldout"]["64"]["oracle_excess_nats_per_plane"] for row in rows if row["model"] == key]
        color = "#256860" if level < 2 else "#4d6383"
        ax.hlines(level, min(measurements), max(measurements), color=color, linewidth=1.1)
        ax.scatter(measurements, [level] * len(measurements), s=22, color=color, zorder=3)
    floor = mean(row["heldout"]["64"]["analytic_product_floor"] for row in rows if row["model"] == "direct_second")
    ax.axvline(floor, color="#a35c2f", linestyle="--", linewidth=1.1, label="Uncovered-edge floor")
    ax.set_yticks(range(len(GRAPH_LABELS)), list(GRAPH_LABELS.values()), fontsize=8)
    ax.set_ylim(len(GRAPH_LABELS) - 0.3, -0.7)
    ax.set_xlabel("Oracle excess NLL (nats per plane)")
    ax.set_title("Long-edge recovery at 64 tokens", loc="left")
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.02f"))
    ax.legend(loc="upper center", frameon=False, fontsize=8)


def hyperedge_plot(ax):
    raw = json.loads((ROOT / "results/stage_e_adaptive_hyperedge_v1.json").read_text(encoding="utf-8"))
    sizes = [raw["config"]["train_tokens"], *raw["config"]["transfer_tokens"]]
    for key, label, color, marker in (("adaptive", "Adaptive hyperedge", "#256860", "o"),
                                       ("small_groups", "Groups of eight", "#4d6383", "D")):
        rows = [row for row in raw["rows"] if row["model"] == key]
        data = [[row["heldout"][str(size)]["oracle_excess_nats_per_sequence"] for row in rows] for size in sizes]
        ax.errorbar(sizes, [mean(vals) for vals in data], yerr=[stdev(vals) for vals in data], marker=marker,
                    color=color, markersize=4, capsize=3, linewidth=1.2, label=label)
    rows = [row for row in raw["rows"] if row["model"] == "adaptive"]
    values = [mean(row["heldout"][str(size)]["proper_scope_floor"] for row in rows) for size in sizes]
    ax.plot(sizes, values, "--", color="#a35c2f", linewidth=1.1, label="Proper-scope floor")
    ax.set_xscale("log")
    ax.set_xticks(sizes, labels=[str(value) for value in sizes])
    ax.set_ylim(-0.006, 0.158)
    ax.set_xlabel("Number of phase planes in the interaction")
    ax.set_ylabel("Oracle excess NLL (nats per sequence)")
    ax.set_title("One high-order interaction", loc="left")
    ax.legend(loc="center right", frameon=False, fontsize=8)


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, (graph, hyperedge) = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    graph_plot(graph)
    hyperedge_plot(hyperedge)
    graph.grid(axis="x", color="#e5e7eb", linewidth=0.6)
    hyperedge.grid(axis="y", color="#e5e7eb", linewidth=0.6)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
