import json
import math
from pathlib import Path

import torch

from experiments.stage_d_gram_lift import CONFIG, OUTPUT, build_model, load_split
from experiments.stage_d_mnist import preprocess
from src.architectures.hybrid import Composition
from src.evaluators.synthetic import gaussian_log_density


ROOT = Path(__file__).parent / "results"
INDICES = list(range(192))


def quantiles(x):
    return torch.quantile(x.float().reshape(-1), torch.tensor([0.1, 0.5, 0.9])).tolist()


@torch.no_grad()
def trace(model, data, preprocessing):
    coefficient = math.log(2) * data[0].numel()
    logs = {"feature": 0.0, "added": 0.0, "context": 0.0}
    per_block = []
    for block in model.layers:
        data, logdet = block.features(data)
        logs["feature"] += float(logdet.mean())
        mixer = block.mixer
        if isinstance(mixer, Composition):
            extra, mixer = mixer.layers
            prior = data
            data, logdet = extra(data)
            logs["added"] += float(logdet.mean())
            sample = {
                "mean_added_logdet_per_image": float(logdet.mean()),
                "mean_relative_added_displacement": float(((data - prior).norm(dim=(-2, -1)) /
                                                             prior.norm(dim=(-2, -1))).mean()),
            }
            if hasattr(extra, "shape"):
                sample["learned_a"] = float((extra.log_bound * extra.shape.tanh()).exp())
            if hasattr(extra, "backend"):
                spectrum = torch.linalg.svdvals(prior)
                normalized = spectrum.square() / max(prior.shape[-2:])
                response = spectrum.square() / (1 + spectrum.square())
                normalized_response = normalized / (1 + normalized)
                sample["squared_singular_value_quantiles"] = quantiles(spectrum.square())
                sample["spectral_response_quantiles"] = quantiles(response)
                sample["size_normalized_response_quantiles"] = quantiles(normalized_response)
            per_block.append(sample)
        data, logdet = mixer(data)
        logs["context"] += float(logdet.mean())
    base = float(gaussian_log_density(data).mean())
    return {"layer_logdet_bits_per_dim": {key: value / coefficient for key, value in logs.items()},
            "base_nll_bits_per_dim": -base / coefficient,
            "preprocessing_logdet_bits_per_dim": float(preprocessing.mean()) / coefficient,
            "sample_bpd": 8 - (base + sum(logs.values()) + float(preprocessing.mean())) / coefficient,
            "individual_added_actions": per_block}


def main():
    torch.set_num_threads(2)
    _, dev, data_hash = load_split("cpu")
    results = []
    for seed in CONFIG["seeds"]:
        for name in CONFIG["models"]:
            path = OUTPUT / f"{name}_{seed}.pt"
            if not path.exists():
                continue
            with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                weights = torch.load(path, map_location="cpu", weights_only=True)
            assert weights["config"]["split_sha256"] == data_hash
            model = build_model(name).double()
            model.load_state_dict(weights["model"])
            random = torch.Generator().manual_seed(48372)
            data, pre = preprocess(dev[INDICES], random, weights["logit_mean"], weights["logit_std"])
            record = {"model": name, "seed": seed, **trace(model, data.double(), pre)}
            results.append(record)
            if name == "spline_torus_singular":
                print(seed, [row["spectral_response_quantiles"] for row in record["individual_added_actions"]])
    (ROOT / "gram_lift_usage.json").write_text(json.dumps({"examples": len(INDICES), "records": results},
                                                       indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
