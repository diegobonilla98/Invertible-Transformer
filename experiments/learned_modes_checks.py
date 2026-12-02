import json
from pathlib import Path

import torch

from src.architectures.spectral_torus import SpectralTorus, SpectralTransport
from src.evaluators.mathematics import directional_check, examine


ROOT = Path(__file__).parent / "results"


def main():
    torch.manual_seed(44511)
    torch.set_num_threads(2)
    results = {}
    for model in (SpectralTransport(3, rank=6, learned_modes=True),
                  SpectralTorus(3, rank=6, width=4, learned_modes=True)):
        model = model.double()
        chart = model.chart if isinstance(model, SpectralTorus) else model
        with torch.no_grad():
            chart.mode_rotation.normal_(0, 0.3)
            chart.log_scale.normal_(0, 0.4)
        measurements = {}
        for tokens in (1, 4, 5, 9):
            x = torch.randn(tokens, 3, dtype=torch.float64)
            independent = torch.randn_like(x)
            basis = chart._basis(x)
            identity = torch.eye(basis.shape[-1], dtype=x.dtype)
            reconstruction = examine(model, x, independent)
            direction = directional_check(model, x)
            assert reconstruction["inverse_forward_relative"] < 1e-10
            assert reconstruction["forward_logdet_error"] < 1e-10
            assert max(direction.values()) < 2e-6
            measurements[str(tokens)] = {
                "max_orthogonality_error": float((basis.mT @ basis - identity).detach().abs().max()),
                "roundtrip": reconstruction["inverse_forward_relative"],
                "independent_roundtrip": reconstruction["forward_inverse_independent_relative"],
                "logdet_error": reconstruction["forward_logdet_error"],
                "jacobian_product_error": reconstruction["inverse_jacobian_product_error"],
                "finite_differences": direction,
            }
        results[type(model).__name__] = measurements
    (ROOT / "learned_modes_checks.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print({name: max(row["logdet_error"] for row in values.values()) for name, values in results.items()})


if __name__ == "__main__":
    main()
