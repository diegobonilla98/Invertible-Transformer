import json
import math
import statistics
import time
from pathlib import Path

import torch

from experiments.stage_e_phase_moment_routing import create_samples, phase_and_powers
from src.evaluators.phase_polynomial_moment import (
    compressed_cubic_moment,
    cubic_phase_features,
    factored_contrast,
    periodic_gaussian_coefficients,
)


ROOT = Path(__file__).parent / "results"
WIDTH = 0.16
MODES = 48


def dense_data(phase, radii):
    pairs = torch.triu_indices(phase.shape[-2], phase.shape[-2], offset=1)
    first, second = pairs.unbind()
    powers = (phase[:, first] * phase[:, second]).sum(dim=-1) / radii.shape[-1]
    changes = radii[:, first] - radii[:, second]
    return powers.pow(3), changes


def dense_contrast(weights, differences, direction):
    projection = differences @ direction
    return (weights * (-0.5 * (projection / WIDTH).square()).exp()).mean()


def gradient(operation, direction):
    direction = direction.detach().requires_grad_()
    value = operation(direction)
    derivative, = torch.autograd.grad(value, direction)
    return value.detach(), derivative.detach()


def timed(operation, repeats=5):
    operation()
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        operation()
        samples.append(1000 * (time.perf_counter() - begin))
    return statistics.median(samples)


def check(tokens, batch):
    x, _ = create_samples(batch, tokens, 15724 + tokens)
    phase, radii = phase_and_powers(x.double())
    planes = radii.shape[-1]
    weights, differences = dense_data(phase, radii)
    phi = cubic_phase_features(phase, planes)
    expected = torch.einsum("bn,bni,bnj->ij", weights, differences, differences) / batch
    measured = compressed_cubic_moment(phi, radii)
    torch.testing.assert_close(measured, expected, rtol=0, atol=1e-10)
    frequency, amplitude = periodic_gaussian_coefficients(radii, math.sqrt(planes), WIDTH, MODES)
    vector = torch.randn(planes, dtype=radii.dtype)
    vector /= vector.norm()

    def exact(direction):
        return dense_contrast(weights, differences, direction)

    def approximate(direction):
        return factored_contrast(phi, radii, direction, frequency, amplitude)

    val, grad = gradient(exact, vector)
    factored, factored_grad = gradient(approximate, vector)
    absolute_value_error = float((val - factored).abs())
    gradient_error = float((grad - factored_grad).abs().max())
    assert absolute_value_error < 2e-14 and gradient_error < 2e-13
    return {
        "tokens": tokens, "batch": batch, "planes": planes,
        "cubic_kernel_width": phi.shape[-1], "modes": MODES,
        "cubic_moment_max_error": float((expected - measured).abs().max()),
        "contrast_absolute_error": absolute_value_error,
        "contrast_gradient_max_error": gradient_error,
        "dense_setup_ms": timed(lambda: dense_data(phase, radii)),
        "factored_setup_ms": timed(lambda: cubic_phase_features(phase, planes)),
        "dense_value_and_gradient_ms": timed(lambda: gradient(exact, vector)),
        "factored_value_and_gradient_ms": timed(lambda: gradient(approximate, vector)),
        "dense_cached_elements": weights.numel() + differences.numel(),
        "factored_cached_elements": phi.numel() + radii.numel(),
    }


def main():
    torch.manual_seed(37671)
    torch.set_num_threads(2)
    rows = [check(tokens, 2) for tokens in (24, 128, 512, 1024)]
    report = {"torch": str(torch.__version__), "device": "cpu", "threads": 2, "gaussian_width": WIDTH,
              "cases": rows}
    (ROOT / "phase_polynomial_moment_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                            encoding="utf-8")
    for row in rows:
        print(row, flush=True)


if __name__ == "__main__":
    main()
