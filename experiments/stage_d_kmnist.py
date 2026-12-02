import json
from pathlib import Path

import torch

from experiments.stage_d_gram_lift import summarize
from experiments.stage_d_mnist import fit, load_images, patchify, preprocess, unpatch
from experiments.stage_d_pair_polar import WALL_CONFIG, build_model


ROOT = Path(__file__).parent.parent
CACHE = ROOT / ".cache" / "kmnist"
OUTPUT = ROOT / "experiments" / "results" / "stage_d_kmnist_v1"
PLOTS = ROOT / "experiments" / "plots" / "stage_d_kmnist"
MIRROR = "https://codh.rois.ac.jp/kmnist/dataset/kmnist/"
FILES = {
    "train-images-idx3-ubyte.gz": "bdb82020997e1d708af4cf47b453dcf7",
    "t10k-images-idx3-ubyte.gz": "5c965bf0a639b31b8f53240b1b52f4d7",
}
CONFIG = {
    "models": WALL_CONFIG["models"],
    **{key: WALL_CONFIG[key] for key in (
        "patch_size", "depth", "batch_size", "steps", "learning_rate", "bins", "bound", "spectral_rank",
        "spectral_width", "position_basis", "reference_tokens", "captured_training", "pair_inner", "pair_outer",
        "pair_width", "hybrid_pair_width", "pair_positional", "pair_lattice_size", "pair_bins", "pair_max_deviation",
        "spline_backend",
    )},
    "seeds": [401, 419, 443],
    "wall_time_seconds": 30.0,
    "normalization_seed": 901711,
    "dequantization_seed": 230273,
    "alternate_model_order": True,
}


def main():
    torch.set_num_threads(2)
    device = "cuda"
    train, test = [load_images(name, md5, CACHE, MIRROR).to(device) for name, md5 in FILES.items()]
    assert len(train) == 60000 and len(test) == 10000 and torch.equal(unpatch(patchify(train[:8])), train[:8])
    random = torch.Generator(device=device).manual_seed(CONFIG["normalization_seed"])
    chart = preprocess(train[:2048], random)
    mean, standard = chart.mean(dim=(0, 1)), chart.std(dim=(0, 1))
    settings = {**CONFIG, "dataset": "Kuzushiji-MNIST official train and test splits", "training_count": len(train),
                "dataset_source": MIRROR, "image_hashes_md5": FILES, "torch": torch.__version__, "device": device,
                "gpu": torch.cuda.get_device_name()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    meta = OUTPUT / "config.json"
    if meta.exists():
        assert json.loads(meta.read_text(encoding="utf-8")) == settings
    else:
        meta.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    results = OUTPUT / "runs.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()] if results.exists() else []
    completed = {(row["model"], row["seed"]) for row in rows}
    with results.open("a", encoding="utf-8", buffering=1) as log:
        for index, seed in enumerate(settings["seeds"]):
            names = reversed(settings["models"]) if index % 2 else settings["models"]
            for name in names:
                if (name, seed) in completed:
                    continue
                row = fit(name, seed, train, test, mean, standard, device, model_factory=build_model,
                          results_folder=OUTPUT, plot_folder=PLOTS, settings=settings)
                log.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                value = row["test"]["uniform_dequantization_upper_bound_bpd"]
                print(f"{seed} {name} official test {value:0.6f} [{row['completed_updates']} updates]", flush=True)
                aggregate = summarize([{**r, "development": r["test"]} for r in rows], settings["models"])
                for values in aggregate.values():
                    values["mean_test_bpd"] = values.pop("mean_development_bpd")
                    values["sd_test_bpd"] = values.pop("sd_development_bpd")
                (OUTPUT / "summary.json").write_text(json.dumps(aggregate, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
