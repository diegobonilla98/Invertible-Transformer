import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


ROOT = Path(__file__).parent
BATCH = 8
FEATURES = 64
COLORS = {
    "gram_cayley": "#236754",
    "gram_fibre": "#7955a1",
    "torus_linear": "#176fc4",
    "torus_softmax": "#cf6b1a",
    "lorentz_linear": "#75693c",
    "self_attention": "#283747",
    "attention_coupling": "#a83855",
}
LABELS = {
    "gram_cayley": "GramCayley",
    "gram_fibre": "GramFibre",
    "torus_linear": "TorusAttention (linear)",
    "torus_softmax": "TorusAttention (softmax)",
    "lorentz_linear": "LorentzAttention (linear)",
    "self_attention": "Ordinary SDPA",
    "attention_coupling": "Attention coupling",
}


def points(results, implementation, direction, measure):
    collection = []
    for row in results:
        if row["implementation"] != implementation:
            continue
        measurement = row["measurements"].get(direction, {})
        if measurement.get("status") == "ok" and measurement.get(measure, 0) > 0:
            collection.append((row["tokens"], measurement[measure]))
    return sorted(collection)


def render(source, colors, labels, baseline_names):
    experiment = json.loads(source.read_text(encoding="utf-8"))
    selected = [
        row for row in experiment["records"]
        if row["batch"] == BATCH and row["features"] == FEATURES and row["depth"] == 1
    ]
    assert selected, "No GPU measurements for the configured batch and feature counts"
    specifications = (
        ("forward", "wall_ms_median", "Forward with logdet where applicable", "Time (ms)"),
        ("inverse", "wall_ms_median", "Inverse with logdet", "Time (ms)"),
        ("forward_backward", "wall_ms_median", "Training forward and backward", "Time (ms)"),
        ("forward_backward", "peak_cuda_tensor_extra_mib", "Peak additional training tensor memory", "Memory (MiB)"),
    )
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    figure, panels = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    ticks = sorted({row["tokens"] for row in selected})
    for panel, (direction, measure, title, ylabel) in zip(panels.flat, specifications):
        for implementation, color in colors.items():
            data = points(selected, implementation, direction, measure)
            if data:
                token_count, values = zip(*data)
                style = "--" if implementation in baseline_names else "-"
                panel.plot(token_count, values, label=labels[implementation], color=color, marker="o",
                           markersize=4, linewidth=1.5, linestyle=style)
        panel.set(xscale="log", yscale="log", xlabel="Sequence length (tokens)", ylabel=ylabel, title=title)
        panel.xaxis.set_major_locator(FixedLocator(ticks))
        panel.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        panel.xaxis.set_minor_locator(NullLocator())
        panel.grid(axis="y", alpha=0.25)
    handles, labels = panels[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    hardware = experiment["environment"]["gpu"].removeprefix("NVIDIA ")
    figure.suptitle(f"{hardware} · FP32 · Batch {BATCH} · {FEATURES} features")
    output = ROOT / "plots" / f"{source.stem}.png"
    output.parent.mkdir(exist_ok=True)
    figure.savefig(output, dpi=180)
    plt.close(figure)
    return output


def main():
    source = sorted((ROOT / "results").glob("benchmark_cuda_*.json"))[-1]
    output = render(source, COLORS, LABELS, ("self_attention", "attention_coupling"))
    print(output)


if __name__ == "__main__":
    main()
