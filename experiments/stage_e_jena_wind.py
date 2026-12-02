import hashlib
import json
import math
import time
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from src.architectures.fit import SequenceFlow
from src.architectures.spline_transport import SplineFeatureTransport
from src.baselines.coupling import AttentionCoupling, IdentityMixer
from src.candidates.overlap_cycle_phase import OverlapCyclePhase
from src.candidates.torus import TorusAttention


OUTPUT = Path(__file__).parent / "results" / "stage_e_jena_wind_v1"
ARCHIVE = Path("tmp") / "data" / "jena_climate_2009_2016.csv.zip"
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip"
SHA256 = "63d757501e92284a7de7cdbef0337f03b24e13ead7ac2b5b8c86a18d8e38ba5b"
MODELS = ("spline_shell", "cycle_only", "cycle_mixed", "torus_linear", "dense_coupling", "linear_coupling")
CONFIG = {"device": "cuda", "seeds": [2161, 2167, 2179], "length": 128, "train_stride": 32,
          "borders": ["2009-01-01", "2014-01-01", "2015-01-01", "2017-01-01"], "jitter_half_width_m_s": 0.01,
          "spectrum_shrinkage": 0.05, "train_seconds": 15.0, "batch": 96, "depth": 4, "cycle_width": 12,
          "coupling_width": 24, "bins": 8, "spline_bound": 4.0, "lr": 0.003, "bootstrap_draws": 2000}


class SpectralPreprocessor:
    def __init__(self, windows):
        self.center = windows.mean(dim=(0, 1))
        spectrum = torch.fft.rfft(windows - self.center, dim=-2, norm="ortho").abs().square().mean(dim=(0, 2))
        shrinkage = CONFIG["spectrum_shrinkage"]
        self.scale = ((1 - shrinkage) * spectrum + shrinkage * spectrum.mean()).rsqrt()
        multiplicity = torch.full_like(self.scale, 2)
        multiplicity[[0, -1]] = 1
        self.logdet = windows.shape[-1] * (multiplicity * self.scale.log()).sum()

    def forward(self, windows):
        spectrum = torch.fft.rfft(windows - self.center, dim=-2, norm="ortho")
        return torch.fft.irfft(spectrum * self.scale[:, None], n=windows.shape[-2], dim=-2, norm="ortho")

    def inverse(self, windows):
        spectrum = torch.fft.rfft(windows, dim=-2, norm="ortho")
        return torch.fft.irfft(spectrum / self.scale[:, None], n=windows.shape[-2], dim=-2, norm="ortho") + self.center


def load_windows():
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.is_file():
        urlretrieve(URL, ARCHIVE)
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA256
    time_column = "Date Time"
    speed_column = "wv (m/s)"
    direction_column = "wd (deg)"
    with ZipFile(ARCHIVE) as archive, archive.open("jena_climate_2009_2016.csv") as stream:
        table = pd.read_csv(stream, usecols=[time_column, speed_column, direction_column])
    raw_time = pd.to_datetime(table[time_column], format="%d.%m.%Y %H:%M:%S")
    minutes = raw_time.to_numpy(dtype="datetime64[m]").astype(np.int64)
    speed = table[speed_column].to_numpy(dtype=np.float64)
    degrees = table[direction_column].to_numpy(dtype=np.float64)
    valid = np.isfinite(speed) & (speed >= 0) & np.isfinite(degrees) & (degrees >= 0) & (degrees <= 360)
    direction = np.deg2rad(degrees)
    wind = np.column_stack((speed * np.cos(direction), speed * np.sin(direction)))
    steps = np.arange(CONFIG["length"])
    outcomes = {}
    metadata = {"raw_rows": len(table), "invalid_rows": int((~valid).sum()), "rows_with_zero_speed": int((speed == 0).sum())}
    for split, start, end in zip(("train", "validation", "test"), CONFIG["borders"][:-1], CONFIG["borders"][1:]):
        candidates = np.flatnonzero((raw_time >= start) & (raw_time < end))
        stride = CONFIG["train_stride"] if split == "train" else len(steps)
        positions = candidates[:len(candidates) - len(steps) + 1:stride]
        indices = positions[:, None] + steps
        good = valid[indices].all(axis=-1) & (np.diff(minutes[indices], axis=-1) == 10).all(axis=-1)
        good &= (raw_time.to_numpy()[indices[:, -1]] < np.datetime64(end))
        indices = indices[good]
        windows = torch.from_numpy(wind[indices]).float()
        months = raw_time.to_numpy(dtype="datetime64[M]")[indices[:, 0]].astype(str)
        outcomes[split] = windows, months
        metadata[split] = {"windows": len(windows), "stride": stride, "dropped_windows": int((~good).sum()),
                           "first_start": str(raw_time.iloc[indices[0, 0]]),
                           "last_end": str(raw_time.iloc[indices[-1, -1]])}
        assert len(indices) > 0
        if split != "train":
            assert (indices[1:, 0] > indices[:-1, -1]).all()
    return outcomes, metadata


def jitter(windows, generator):
    noise = torch.rand(windows.shape, dtype=windows.dtype, device=windows.device, generator=generator)
    return windows + (2 * noise - 1) * CONFIG["jitter_half_width_m_s"]


def build_model(name):
    geometries = iter(("adjacent", "far", "banked", "far"))

    def mixer():
        if name == "spline_shell":
            return IdentityMixer()
        if name == "torus_linear":
            return TorusAttention(2, heads=2, width=9, positional=True, kernel="linear", elliptic=True)
        if name in ("dense_coupling", "linear_coupling"):
            kernel = "linear" if name.startswith("linear") else "softmax"
            return AttentionCoupling(2, CONFIG["coupling_width"], positional=True, kernel=kernel)
        geometry = next(geometries) if name == "cycle_mixed" else "banked"
        return OverlapCyclePhase(width=CONFIG["cycle_width"], geometry=geometry)

    def feature(features):
        return SplineFeatureTransport(features, bins=CONFIG["bins"], bound=CONFIG["spline_bound"])

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, CONFIG["depth"], feature_factory=feature))


def nll(latent, inverse_logdet, preprocessor):
    dimension = latent.shape[-1] * latent.shape[-2]
    return (0.5 * (latent.square().sum(dim=(-2, -1)) + dimension * math.log(2 * math.pi))
            - inverse_logdet - preprocessor.logdet) / dimension


@torch.no_grad()
def score(model, data, preprocessor):
    device = data.device
    random = torch.Generator(device=device).manual_seed(7783)
    transformed = preprocessor.forward(jitter(data, random))
    scores = torch.cat([nll(*model.inverse(x), preprocessor) for x in transformed.split(128)])
    base = nll(transformed, transformed.new_zeros(len(transformed)), preprocessor)
    x = preprocessor.forward(jitter(data[:32], random))
    y = torch.randn(x.shape, dtype=x.dtype, device=device, generator=random)
    z, inverse = model.inverse(x)
    reconstructed, forward = model(z)
    generated, direct = model(y)
    closed, reverse = model.inverse(generated)
    return scores.cpu().double().numpy(), {"base_nll_nats_per_coord": float(base.mean()),
        "closure_real_max": float((reconstructed - x).abs().max()),
        "closure_independent_base_max": float((closed - y).abs().max()),
        "logdet_closure_max": max(float((inverse + forward).abs().max()), float((direct + reverse).abs().max()))}


def fit(name, seed, data, preprocessor, evaluation, device, model_factory=build_model):
    torch.manual_seed(seed)
    model = model_factory(name).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    random = torch.Generator(device=device).manual_seed(seed + 6553)
    seconds, updates = 0.0, 0
    decayed = False
    torch.cuda.synchronize()
    started = time.perf_counter()
    while seconds < CONFIG["train_seconds"]:
        if not decayed and seconds >= 0.75 * CONFIG["train_seconds"]:
            for group in optimizer.param_groups:
                group["lr"] *= 0.3
            decayed = True
        index = torch.randint(len(data), (CONFIG["batch"],), device=device, generator=random)
        inputs = preprocessor.forward(jitter(data[index], random))
        loss = nll(*model.inverse(inputs), preprocessor).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        updates += 1
    row = {"name": name, "seed": seed, "updates": updates, "train_seconds": seconds,
           "parameters": sum(parameter.numel() for parameter in model.parameters())}
    for split, values in evaluation.items():
        scores, diagnostics = score(model, values, preprocessor)
        row[split] = {"mean_nll_nats_per_coord": float(scores.mean()), "window_nll": scores.tolist(), **diagnostics}
    return row


def summarize(rows, months):
    summary = {}
    rng = np.random.default_rng(6929)
    reference = {row["seed"]: row for row in rows if row["name"] == "dense_coupling"}
    for name in MODELS:
        selected = [row for row in rows if row["name"] == name]
        if not selected:
            continue
        summary[name] = {}
        for split in ("validation", "test"):
            scores = [row[split]["mean_nll_nats_per_coord"] for row in selected]
            result = {"nll_nats_per_coord": float(np.mean(scores)),
                      "seed_sd": float(np.std(scores, ddof=1)) if len(scores) >= 2 else None,
                      "mean_updates": float(np.mean([row["updates"] for row in selected]))}
            paired = [np.asarray(row[split]["window_nll"]) - np.asarray(reference[row["seed"]][split]["window_nll"])
                      for row in selected if row["seed"] in reference]
            if paired:
                difference = np.stack(paired).mean(axis=0)
                groups = [difference[months[split] == month] for month in np.unique(months[split])]
                sums = np.array([group.sum() for group in groups])
                counts = np.array([len(group) for group in groups])
                selected_groups = rng.integers(len(groups), size=(CONFIG["bootstrap_draws"], len(groups)))
                values = sums[selected_groups].sum(axis=-1) / counts[selected_groups].sum(axis=-1)
                result["paired_minus_dense_mean"] = float(difference.mean())
                result["paired_month_bootstrap_95"] = np.quantile(values, [0.025, 0.975]).tolist()
            summary[name][split] = result
    return summary


def main():
    device = CONFIG["device"]
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    windows, metadata = load_windows()
    months = {key: value[1] for key, value in windows.items() if key != "train"}
    datasets = {key: value[0].to(device) for key, value in windows.items()}
    preprocessor = SpectralPreprocessor(datasets["train"])
    raw = datasets["train"][:16]
    error = float((preprocessor.inverse(preprocessor.forward(raw)) - raw).abs().max())
    assert error <= 1e-5, error
    config = {"settings": CONFIG, "dataset": metadata, "dataset_sha256": SHA256, "torch": torch.__version__,
              "numpy": np.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
              "preprocessor": {"center": preprocessor.center.tolist(), "scale": preprocessor.scale.tolist(),
                               "logdet": float(preprocessor.logdet), "closure_max": error},
              "evaluation_months": {split: values.tolist() for split, values in months.items()}, "models": list(MODELS)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == config
    else:
        config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    path = OUTPUT / "runs.jsonl"
    rows = [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []
    completed = {(row["name"], row["seed"]) for row in rows}
    evaluation = {key: values for key, values in datasets.items() if key != "train"}
    print(metadata, flush=True)
    with path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"]:
            shift = seed % len(MODELS)
            for name in MODELS[shift:] + MODELS[:shift]:
                if (name, seed) in completed:
                    continue
                row = fit(name, seed, datasets["train"], preprocessor, evaluation, device)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, name, row["updates"], row["validation"]["mean_nll_nats_per_coord"],
                      row["test"]["mean_nll_nats_per_coord"], flush=True)
    (OUTPUT / "summary.json").write_text(json.dumps(summarize(rows, months), indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    main()
