import json
from datetime import datetime, timezone

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_gram_lift import numerical_check
from experiments.stage_d_pair_polar import CONFIG, OUTPUT, ROOT, build_model


TRAINING_SEED = 227
SHAPES = ((64, 49, 16), (8, 256, 16), (8, 1024, 16), (4, 4096, 16))


def main():
    device = "cuda"
    environment = benchmark_environment(device, 2)
    rows = []
    for name in CONFIG["models"]:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            state = torch.load(OUTPUT / f"{name}_{TRAINING_SEED}.pt", map_location="cpu", weights_only=True)
        model = build_model(name)
        model.load_state_dict(state["model"])
        model.to(device)
        for batch, tokens, features in SHAPES:
            row = benchmark_one(name, model, batch, tokens, features, CONFIG["depth"], device, profile_sdpa=False)
            row["numerical"] = numerical_check(model, batch, tokens, features, device)
            rows.append(row)
            elapsed = {label: item.get("wall_ms_median") for label, item in row["measurements"].items()}
            print(name, batch, tokens, features, elapsed, flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / f"benchmark_pair_polar_stacks_cuda_{stamp}.json"
    payload = {
        "environment": environment,
        "training_seed": TRAINING_SEED,
        "scope": "Fixed-update Fashion-MNIST development weights; eager dispatch with fused RQS; timed random states. "
        "Off-grid sizes use the flattened pairing rather than a transposed image grid.",
        "records": rows,
    }
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
