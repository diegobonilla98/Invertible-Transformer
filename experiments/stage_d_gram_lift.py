import hashlib
import json
import statistics
from pathlib import Path

import torch

from experiments.stage_d_fashion import CACHE, FILES, MIRROR
from experiments.stage_d_mnist import CONFIG as MNIST_CONFIG
from experiments.stage_d_mnist import fit, load_images, preprocess
from src.architectures.fit import FeatureTransport, SequenceFlow
from src.architectures.hybrid import Composition
from src.architectures.scalar_warp import SharedScalarWarp
from src.architectures.spectral_torus import SpectralTorus
from src.architectures.spline_transport import SplineFeatureTransport
from src.baselines.coupling import AttentionCoupling
from src.candidates.gram_adaptive import GramAdaptive
from src.candidates.singular_value import SingularValueTransport


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "stage_d_gram_lift_v1"
CONFIG = {
    **MNIST_CONFIG,
    "split_seed": 109743,
    "development_count": 6000,
    "models": ["rational_torus", "spline_torus", "spline_torus_scalar",
               "spline_torus_singular", "spline_torus_probe", "spline_coupling"],
    "bins": 8,
    "bound": 3.0,
    "spectral_rank": 25,
    "spectral_width": 20,
    "singular_backend": "gram",
}


def build_model(name):
    features = CONFIG["patch_size"]**2
    charts = {
        "spline_torus_scalar": lambda: SharedScalarWarp(initial_a=1.0),
        "spline_torus_singular": lambda: SingularValueTransport(initial_a=1.0, backend=CONFIG["singular_backend"]),
        "spline_torus_probe": lambda: GramAdaptive(features, strength=0),
    }

    def mixer_factory():
        if name == "spline_coupling":
            return AttentionCoupling(features, width=48, positional=True)
        context = SpectralTorus(features, rank=CONFIG["spectral_rank"], width=CONFIG["spectral_width"])
        if name not in charts:
            return context
        with torch.random.fork_rng(devices=[]):
            chart = charts[name]()
        return Composition([chart, context])

    def spline_factory(width):
        return SplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"])

    factory = FeatureTransport if name == "rational_torus" else spline_factory
    return SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=factory)


def load_split(device):
    name = "train-images-idx3-ubyte.gz"
    images = load_images(name, FILES[name], CACHE, MIRROR)
    assert len(images) == 60000
    split = torch.randperm(len(images), generator=torch.Generator().manual_seed(CONFIG["split_seed"]))
    bound = CONFIG["development_count"]
    train = images[split[bound:]].to(device)
    development = images[split[:bound]].to(device)
    split_hash = hashlib.sha256(split.numpy().tobytes()).hexdigest()
    return train, development, split_hash


def summarize(rows, models):
    key = "uniform_dequantization_upper_bound_bpd"
    quantities = {}
    for name in models:
        items = [row for row in rows if row["model"] == name]
        if not items:
            continue
        values = [row["development"][key] for row in items]
        times = [row["training_seconds"] for row in items]
        quantities[name] = {
            "seeds": len(items), "parameters": items[0]["parameters"],
            "mean_development_bpd": statistics.mean(values),
            "sd_development_bpd": statistics.stdev(values) if len(values) > 1 else None,
            "mean_training_seconds": statistics.mean(times),
        }
    return quantities


def run(config, output, factory):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, development, split_hash = load_split(device)
    random = torch.Generator(device=device).manual_seed(config["normalization_seed"])
    chart = preprocess(train[:2048], random)
    mean, standard = chart.mean(dim=(0, 1)), chart.std(dim=(0, 1))
    output.mkdir(parents=True, exist_ok=True)
    settings = {**config, "dataset": "Fashion-MNIST official training split only", "training_count": len(train),
                "split_sha256": split_hash, "train_archive_md5": FILES["train-images-idx3-ubyte.gz"],
                "torch": torch.__version__, "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    meta = output / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == settings
    else:
        meta.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    results = output / "runs.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    completed = {(row["model"], row["seed"]) for row in rows}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for index, seed in enumerate(settings["seeds"]):
            names = settings["models"]
            if settings.get("alternate_model_order") and index % 2:
                names = reversed(names)
            for name in names:
                if (name, seed) in completed:
                    continue
                row = fit(name, seed, train, development, mean, standard, device, model_factory=factory,
                          results_folder=output, evaluation_split="development", settings=settings,
                          save_samples=False)
                row["development"] = row.pop("test")
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                value = row["development"]["uniform_dequantization_upper_bound_bpd"]
                print(f"{seed} {name} development {value:0.6f} [{row['training_seconds']:0.2f}s]", flush=True)
                (output / "summary.json").write_text(json.dumps(summarize(rows, settings["models"]), indent=2) + "\n",
                                                    encoding="utf-8")


def main():
    run(CONFIG, OUTPUT, build_model)


if __name__ == "__main__":
    main()
