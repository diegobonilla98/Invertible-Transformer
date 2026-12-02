import json
from pathlib import Path

import matplotlib.pyplot as plt


RESULTS = Path(__file__).parent / "results"
OUTPUT = Path(__file__).parent / "plots" / "chamber_progress.pdf"


def load_runs(study):
    return [json.loads(line) for line in (RESULTS / study / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def plot_route(ax):
    data = load_runs("stage_e_grouped_chamber_v1")
    labels = {"static_attention": "Fixed pairs, true key", "gradient": "Gradient-only key", "random_search": "Likelihood search",
              "moment_search": "Moment-seeded search"}
    for level, (key, label) in enumerate(labels.items()):
        rows = [r for r in data if r["task"] == "density" and r["model"] == key]
        assert len(rows) == 3
        for scope, marker, offset, color in (("test", "o", -0.10, "#465771"), ("longer", "D", 0.10, "#237b76")):
            vals = [row[scope]["donor_recall"] for row in rows]
            ax.hlines(level + offset, min(vals), max(vals), linewidth=1.0, color=color, alpha=0.45)
            ax.scatter(vals, [level + offset] * 3, s=22, marker=marker, color=color,
                       label=("16 tokens" if scope == "test" else "64 tokens") if level == 0 else None, zorder=3)
    ax.set_xlim(0.05, 1.03)
    ax.set_ylim(len(labels) - 0.35, -0.65)
    ax.set_yticks(range(len(labels)), labels=list(labels.values()), fontsize=8)
    ax.set_xlabel("Recall of active teacher donors")
    ax.set_title("Hidden-key learning from output density", loc="left")
    ax.grid(axis="x", color="#e4e6eb", linewidth=0.6)
    ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=8)


def plot_response(ax):
    primary = load_runs("stage_e_grouped_chamber_intervention_v1")
    supplement = json.loads((RESULTS / "grouped_chamber_signed_ablation.json").read_text(encoding="utf-8"))["rows"]
    labels = ("Positive kernel, full queries", "Signed kernel, mean queries", "Signed full, then mean at test", "Signed kernel, full queries")
    models = ([r for r in primary if r["model"] == "positive_full"], [r["signed_pooled"] for r in supplement],
              [r["signed_full_evaluation_mean_query"] for r in supplement], [r["signed_full"] for r in supplement])
    for level, rows in enumerate(models):
        assert len(rows) == 3
        for scope, marker, offset, color in (("test_forward", "o", -0.10, "#465771"),
                                             ("transfer_forward", "D", 0.10, "#237b76")):
            values = [r[scope]["receiver_phase_risk_relative_zero_response"] for r in rows]
            ax.hlines(level + offset, min(values), max(values), linewidth=1.0, color=color, alpha=0.45)
            ax.scatter(values, [level + offset] * 3, s=22, marker=marker, color=color,
                       label=("16 tokens" if scope == "test_forward" else "32 tokens") if level == 0 else None, zorder=3)
    ax.axvline(1, color="#63676f", linestyle=":", linewidth=1)
    ax.set_yticks(range(len(labels)), labels=labels, fontsize=8)
    ax.set_ylim(len(labels) - 0.35, -0.65)
    ax.set_xlim(0.40, 1.04)
    ax.set_xlabel("Receiver phasor error relative to zero response")
    ax.set_title("Receiver-specific response to a remote change", loc="left")
    ax.grid(axis="x", color="#e4e6eb", linewidth=0.6)
    ax.legend(loc="lower left", frameon=False, ncol=2, fontsize=8)


def main():
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.titleweight": "semibold",
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    figure, (routes, response) = plt.subplots(1, 2, figsize=(10.5, 3.35), layout="constrained")
    plot_route(routes)
    plot_response(response)
    figure.savefig(OUTPUT)
    plt.close(figure)


if __name__ == "__main__":
    main()
