import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import logsumexp

from src.architectures.scale_mixture_base import IsotropicScaleMixture


OUTPUT = Path(__file__).parent / "results" / "scale_mixture_base_checks.json"


def reference(values, weights, variances):
    dimension = math.prod(values.shape[-2:])
    power = (values**2).sum(axis=(-2, -1))
    return logsumexp(np.log(weights) - 0.5 * (dimension * np.log(2 * np.pi * variances)
                                            + power[..., None] / variances), axis=-1)


def main():
    torch.set_num_threads(2)
    random = torch.Generator().manual_seed(24967)
    weights = torch.tensor([0.3, 0.7], dtype=torch.float64)
    variances = torch.tensor([0.3, 1.7], dtype=torch.float64)
    model = IsotropicScaleMixture(weights, variances)
    state = torch.randn(24, 16, 2, dtype=torch.float64, generator=random).requires_grad_()
    density = model.log_density(state)
    independently = reference(state.detach().numpy(), weights.numpy(), variances.numpy())
    numeric_error = float(np.max(np.abs(density.detach().numpy() - independently)))
    difference = torch.autograd.grad(density.sum(), state)[0]
    direction = torch.randn(state.shape, dtype=state.dtype, generator=random)
    amplitude = 1e-4
    shifted = [model.log_density(state + i * amplitude * direction).sum() for i in (-2, -1, 1, 2)]
    finite_difference = (shifted[0] - 8 * shifted[1] + 8 * shifted[2] - shifted[3]) / (12 * amplitude)
    derivative_error = float(abs((difference * direction).sum() - finite_difference).detach())
    integrated = quad(lambda radius: 2 * math.pi * radius * math.exp(reference(np.array([[radius, 0.0]]),
                                                                               weights.numpy(), variances.numpy())),
                      0, np.inf, epsabs=1e-9)[0]
    sample = model.sample(8192, 32, 2, generator=random)
    estimate = IsotropicScaleMixture.fit(sample, components=2, updates=100)
    latent_variances = estimate.variances.tolist()
    correct = float(abs(1 - integrated))
    assert numeric_error <= 2e-13 and derivative_error < 2e-8 and correct < 1e-9
    assert max(abs(a - b) for a, b in zip(sorted(latent_variances), sorted(variances.tolist()))) < 0.035
    rows = {"torch": torch.__version__, "np": np.__version__, "independent_logdensity_max": numeric_error,
            "input_directional_error": derivative_error, "integrated_density": integrated, "em_variances": latent_variances,
            "em_weights": estimate.log_weights.exp().tolist()}
    OUTPUT.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(rows)


if __name__ == "__main__":
    main()
