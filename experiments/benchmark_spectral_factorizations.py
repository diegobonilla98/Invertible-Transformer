import json
from datetime import datetime, timezone

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_gram_lift import RESULTS, numerical_check
from src.candidates.singular_value import SingularValueTransport


SHAPES = ((64, 49, 16), (8, 4096, 64))
BACKENDS = ("svd", "qr", "gram", "gram_rayleigh")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    environment = benchmark_environment(device, 1)
    records = []
    for batch, tokens, features in SHAPES:
        for backend in BACKENDS:
            name = f"spectral_{backend}"
            model = SingularValueTransport(initial_a=1.3, backend=backend).to(device)
            record = benchmark_one(name, model, batch, tokens, features, 1, device, profile_sdpa=False)
            record["numerical"] = numerical_check(model, batch, tokens, features, device)
            records.append(record)
            summary = {path: trial.get("wall_ms_median") for path, trial in record["measurements"].items()}
            print(name, batch, tokens, features, summary, flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS / f"benchmark_spectral_factorizations_{device}_{stamp}.json"
    path.write_text(json.dumps({"environment": environment, "records": records}, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
