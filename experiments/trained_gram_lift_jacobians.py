import json
import statistics
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.stage_d_gram_lift import CONFIG, OUTPUT, build_model, load_split
from experiments.stage_d_mnist import preprocess


ROOT = Path(__file__).parent / "results"
IMAGE_INDICES = [0, 47]
ITERATIONS = 18
STEP = 3e-5


def spectral_norm_probe(operation, state, generator):
    x = state.detach().requires_grad_()
    value = operation(x)[0]
    query = torch.randn(value.shape, dtype=value.dtype, generator=generator)
    query /= query.norm()
    for _ in range(ITERATIONS):
        test = torch.autograd.grad(value, x, query, retain_graph=True)[0]
        direction = test / test.norm().clamp_min(1e-14)
        with torch.no_grad():
            plus = operation(x + STEP * direction)[0]
            minus = operation(x - STEP * direction)[0]
            image = plus - minus
            query = image / image.norm().clamp_min(1e-14)
    return float(torch.autograd.grad(value, x, query)[0].norm())


def measure(model, state, generator):
    with torch.no_grad():
        mapped = model(state)[0]
    forward = spectral_norm_probe(model, state, generator)
    inverse = spectral_norm_probe(model.inverse, mapped, generator)
    return {"forward_operator_norm_lower_bound": forward, "inverse_operator_norm_lower_bound": inverse,
            "condition_lower_bound": forward * inverse}


def audit_checkpoints(studies, report_path):
    torch.set_num_threads(2)
    _, development, split_hash = load_split("cpu")
    results = []
    with sdpa_kernel(SDPBackend.MATH):
        for config, output, factory in studies:
            for seed in config["seeds"]:
                for name in config["models"]:
                    path = output / f"{name}_{seed}.pt"
                    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
                        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
                    assert checkpoint["config"]["split_sha256"] == split_hash
                    model = factory(name).double().requires_grad_(False)
                    model.load_state_dict(checkpoint["model"])
                    normalizer = torch.Generator().manual_seed(48372)
                    states, _ = preprocess(development[IMAGE_INDICES], normalizer, checkpoint["logit_mean"],
                                           checkpoint["logit_std"])
                    probe = torch.Generator().manual_seed(7845)
                    bounds = [measure(model, x.double(), probe) for x in states]
                    results.append({"model": name, "seed": seed, "development_indices": IMAGE_INDICES,
                                    "bounds": bounds})
                    print(name, seed, [round(row["condition_lower_bound"], 3) for row in bounds], flush=True)
    median = {
        name: statistics.median(point["condition_lower_bound"] for row in results if row["model"] == name
                                for point in row["bounds"])
        for config, _, _ in studies for name in config["models"]
    }
    report = {"scope": "exact VJP evaluated at unit vectors selected by finite-difference power iterations",
              "observations": results, "median_estimate": median, "iterations": ITERATIONS, "fd_step": STEP}
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    audit_checkpoints(((CONFIG, OUTPUT, build_model),), ROOT / "trained_gram_lift_jacobians.json")


if __name__ == "__main__":
    main()
