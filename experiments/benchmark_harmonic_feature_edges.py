import json

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_gram_lift import numerical_check
from experiments.stage_d_harmonic_feature_edges import CONFIG, OUTPUT, ROOT, build_model


RESULTS = ROOT / "benchmark_harmonic_feature_edges_cuda_v1.json"
TRAINING_SEED = 967
SHAPES = ((64, 49, 16), (8, 256, 16), (8, 1024, 16), (4, 4096, 16))
MODELS = ("dense_fused", "pair_polar_reference", "harmonic_first", "harmonic_alternating")


def main():
    torch.set_num_threads(2)
    device = "cuda"
    environment = benchmark_environment(device, 2)
    rows = []
    for name in MODELS:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(OUTPUT / f"{name}_{TRAINING_SEED}.pt", map_location="cpu", weights_only=True)
        model = build_model(name)
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        for batch, tokens, features in SHAPES:
            row = benchmark_one(name, model, batch, tokens, features, CONFIG["depth"], device, profile_sdpa=False)
            row["numerical"] = numerical_check(model, batch, tokens, features, device)
            rows.append(row)
            elapsed = {label: item.get("wall_ms_median") for label, item in row["measurements"].items()}
            print(name, batch, tokens, features, elapsed, flush=True)
    result = {"environment": environment, "training_seed": TRAINING_SEED,
              "scope": "Eager CUDA state and logdet using trained 15-second Fashion-MNIST development weights; random benchmark inputs.",
              "records": rows}
    RESULTS.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
