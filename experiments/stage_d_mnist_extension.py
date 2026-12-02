import json
from pathlib import Path

import torch

from experiments.stage_d_mnist import CACHE, CONFIG, FILES, MIRROR, fit, load_images, preprocess
from src.architectures.pair_transformer import pair_transformer


ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "experiments" / "results" / "stage_d_mnist_extension_v1"
PLOTS = ROOT / "experiments" / "plots" / "stage_d_mnist_extension"
MODELS = ["amplitude", "angular_amplitude", "projective"]


def make_model(name):
    return pair_transformer(CONFIG["patch_size"]**2, CONFIG["depth"], mode=name, schedule="pilot")


def run(models, factory, output, plots, cache=CACHE, mirror=MIRROR, files=FILES, dataset=None):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train, test = [load_images(name, checksum, cache, mirror).to(device) for name, checksum in files.items()]
    random = torch.Generator(device=device).manual_seed(CONFIG["normalization_seed"])
    chart = preprocess(train[:2048], random)
    mean = chart.mean(dim=(0, 1))
    standard = chart.std(dim=(0, 1))
    output.mkdir(parents=True, exist_ok=True)
    metadata = {**CONFIG, "models": models, "mnist_source": mirror, "image_hashes_md5": files,
                "torch": torch.__version__, "device": device,
                "gpu": torch.cuda.get_device_name() if device == "cuda" else None}
    if dataset is not None:
        metadata["dataset"] = dataset
    meta = output / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == metadata
    else:
        meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    results = output / "runs.jsonl"
    existing = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    complete = {(r["model"], r["seed"]) for r in existing}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for seed in CONFIG["seeds"]:
            for name in models:
                if (name, seed) not in complete:
                    result = fit(name, seed, train, test, mean, standard, device,
                                 model_factory=factory, results_folder=output, plot_folder=plots)
                    log.write(json.dumps(result, allow_nan=False) + "\n")
                    gap = result["test"]["uniform_dequantization_upper_bound_bpd"]
                    print(f"{name} {seed} {gap:.6f} [{result['training_seconds']:.2f}s]", flush=True)


def main():
    run(MODELS, make_model, OUTPUT, PLOTS)


if __name__ == "__main__":
    main()
