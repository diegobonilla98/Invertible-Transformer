import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_gram_lift import numerical_check
from experiments.stage_d_gram_followup import OUTPUT as FOLLOWUP_OUTPUT
from experiments.stage_d_gram_followup import build_model as followup_model
from experiments.stage_d_gram_lift import OUTPUT as INITIAL_OUTPUT
from experiments.stage_d_gram_lift import build_model as initial_model
from experiments.stage_d_paired_exchange import OUTPUT as EXCHANGE_OUTPUT
from experiments.stage_d_paired_exchange import build_model as exchange_model


ROOT = Path(__file__).parent / "results"
TRAINING_SEED = 227
SHAPES = ((64, 49, 16), (8, 256, 16), (8, 1024, 16), (8, 4096, 16))
MODELS = (
    ("spline_torus", initial_model, INITIAL_OUTPUT),
    ("spline_coupling", initial_model, INITIAL_OUTPUT),
    ("directional_probe", followup_model, FOLLOWUP_OUTPUT),
    ("static_patch_pairs", exchange_model, EXCHANGE_OUTPUT),
    ("linear_patch_pairs", exchange_model, EXCHANGE_OUTPUT),
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    environment = benchmark_environment(device, 2)
    records = []
    for name, factory, path in MODELS:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            checkpoint = torch.load(path / f"{name}_{TRAINING_SEED}.pt", map_location="cpu", weights_only=True)
        model = factory(name)
        model.load_state_dict(checkpoint["model"])
        model.to(device)
        for batch, tokens, features in SHAPES:
            row = benchmark_one(name, model, batch, tokens, features, 4, device, profile_sdpa=False)
            row["numerical"] = numerical_check(model, batch, tokens, features, device)
            records.append(row)
            summary = {direction: item.get("wall_ms_median") for direction, item in row["measurements"].items()}
            print(name, batch, tokens, features, summary, flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = ROOT / f"benchmark_fit_stacks_{device}_{stamp}.json"
    payload = {"environment": environment, "training_seed": TRAINING_SEED,
               "scope": "Development-trained weights on timed independent random states. The image pairing falls back to fixed XOR order away from 49 positions.",
               "records": records}
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
