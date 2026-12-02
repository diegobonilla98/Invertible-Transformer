import json
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from src.architectures.scalar_warp import SharedScalarWarp
from src.candidates.gram_adaptive import GramAdaptive
from src.candidates.singular_value import SingularValueTransport


RESULTS = Path(__file__).parent / "results"
SHAPES = ((1, 49, 16), (64, 49, 16), (8, 256, 32), (8, 1024, 64), (8, 4096, 64))


@torch.no_grad()
def numerical_check(model, batch, tokens, features, device):
    generator = torch.Generator(device=device).manual_seed(11551)
    values = {}
    for label, x, y in (
        ("generic", torch.randn(batch, tokens, features, device=device, generator=generator),
         torch.randn(batch, tokens, features, device=device, generator=generator)),
        ("low_rank", torch.randn(batch, tokens, 1, device=device, generator=generator).expand(-1, -1, features),
         torch.randn(batch, 1, features, device=device, generator=generator).expand(-1, tokens, -1)),
    ):
        output, logdet = model(x)
        restored, inverse_logdet = model.inverse(output)
        preimage, inverse_logdet_y = model.inverse(y)
        reproduced, logdet_y = model(preimage)
        values[label] = {
            "inverse_forward_relative": float((restored - x).norm() / (x.norm() + 1e-8)),
            "forward_inverse_relative": float((reproduced - y).norm() / (y.norm() + 1e-8)),
            "max_absolute_logdet_closure": max(float((logdet + inverse_logdet).abs().max()),
                                               float((logdet_y + inverse_logdet_y).abs().max())),
        }
    return values


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    environment = benchmark_environment(device, 1)
    records = []
    for batch, tokens, features in SHAPES:
        implementations = (
            ("spectral_svd", SingularValueTransport(initial_a=1.3)),
            ("spectral_gram", SingularValueTransport(initial_a=1.3, backend="gram")),
            ("pointwise_scalar", SharedScalarWarp(initial_a=1.3)),
            ("moving_probe", GramAdaptive(features)),
        )
        for name, model in implementations:
            model = model.to(device)
            row = benchmark_one(name, model, batch, tokens, features, 1, device, profile_sdpa=False)
            row["numerical"] = numerical_check(model, batch, tokens, features, device)
            records.append(row)
            summary = {path: trial.get("wall_ms_median") for path, trial in row["measurements"].items()}
            print(name, batch, tokens, features, summary, flush=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = RESULTS / f"benchmark_gram_lift_{device}_{stamp}.json"
    path.write_text(json.dumps({"environment": environment, "records": records}, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    print(path, flush=True)


if __name__ == "__main__":
    main()
