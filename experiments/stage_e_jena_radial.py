import json
from pathlib import Path

import numpy as np
import torch

from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_e_jena_wind import CONFIG, SHA256, SpectralPreprocessor, build_model, fit, load_windows
from src.architectures.fit import SequenceFlow
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.global_rms_radial import GlobalRMSRadialTransport
from src.candidates.overlap_cycle_phase import OverlapCyclePhase
from src.candidates.torus import TorusAttention


OUTPUT = Path(__file__).parent / "results" / "stage_e_jena_radial_v1"
MODELS = ("dense_coupling", "sample_radial", "static_token_radial", "dynamic_token_radial", "radial_cycle", "radial_torus")
RADIAL = {"heads": 2, "width": 8, "bins": 10, "inner": (0.075, 3.75), "max_deviation": 0.9,
          "positional": True}


def build_radial(name):
    if name == "dense_coupling":
        return build_model(name)
    layers = iter(range(CONFIG["depth"]))

    def mixer():
        index = next(layers)
        if name == "radial_cycle" and index % 2:
            return OverlapCyclePhase(width=CONFIG["cycle_width"], geometry="banked" if index == 1 else "far")
        if name == "radial_torus" and index % 2:
            return TorusAttention(2, heads=2, width=9, positional=True, kernel="linear", elliptic=True)
        return GlobalRMSRadialTransport(2, **RADIAL, scope="sample" if name == "sample_radial" else "token",
                                        readout_scale=0.0 if name == "static_token_radial" else 2.0)

    def features(width):
        return SplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["spline_bound"])

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, CONFIG["depth"], feature_factory=features))


def summarize(rows, months):
    baseline = {row["seed"]: np.asarray(row["validation"]["window_nll"]) for row in rows if row["name"] == "dense_coupling"}
    output = {}
    rng = np.random.default_rng(21689)
    for name in MODELS:
        selected = [row for row in rows if row["name"] == name]
        scores = [row["validation"]["mean_nll_nats_per_coord"] for row in selected]
        result = {"mean_nll_nats_per_coord": float(np.mean(scores)), "seed_sd": float(np.std(scores, ddof=1)),
                  "mean_updates": float(np.mean([row["updates"] for row in selected]))}
        delta = np.stack([np.asarray(row["validation"]["window_nll"]) - baseline[row["seed"]] for row in selected]).mean(axis=0)
        groups = [delta[months == month] for month in np.unique(months)]
        sums = np.array([group.sum() for group in groups])
        counts = np.array([len(group) for group in groups])
        draw = rng.integers(len(groups), size=(CONFIG["bootstrap_draws"], len(groups)))
        values = sums[draw].sum(axis=-1) / counts[draw].sum(axis=-1)
        result["paired_minus_dense_mean"] = float(delta.mean())
        result["paired_month_bootstrap_95"] = np.quantile(values, [0.025, 0.975]).tolist()
        output[name] = result
    return output


def main():
    device = CONFIG["device"]
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    windows, metadata = load_windows()
    training = windows["train"][0].to(device)
    validation = windows["validation"][0].to(device)
    preprocessor = SpectralPreprocessor(training)
    info = {"settings": CONFIG, "radial": {**RADIAL, "inner": list(RADIAL["inner"])}, "models": list(MODELS),
            "archive_sha256": SHA256, "dataset_splits_scored": {key: metadata[key] for key in ("train", "validation")},
            "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(device)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == info
    else:
        config_path.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows_path = OUTPUT / "runs.jsonl"
    rows = [json.loads(row) for row in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.is_file() else []
    completed = {(row["name"], row["seed"]) for row in rows}
    with rows_path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            shift = seed % len(MODELS)
            for name in MODELS[shift:] + MODELS[:shift]:
                if (name, seed) in completed:
                    continue
                row = fit(name, seed, training, preprocessor, {"validation": validation}, device, model_factory=build_radial)
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(seed, name, row["updates"], row["validation"]["mean_nll_nats_per_coord"], flush=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summarize(rows, windows["validation"][1]), indent=2,
                                                    allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
