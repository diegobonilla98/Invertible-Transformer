import json
from pathlib import Path

import torch

from src.evaluators.mathematics import jacobian, relative_error


ROOT = Path(__file__).parent / "results"


def translated_seed(x, center, time, skew):
    centered = x - center
    gram = centered.mT @ centered
    return center + centered @ torch.matrix_exp(time * (skew @ gram))


def splitting(x, time, steps, center, skew, symmetric):
    step = time / steps
    coefficients = ((1, 0.5), (-1, 0.5), (0, -2), (-1, 0.5), (1, 0.5)) if symmetric else (
        (1, 1), (-1, 1), (0, -2)
    )
    for _ in range(steps):
        for translation, duration in coefficients:
            x = translated_seed(x, translation * center, duration * step, skew)
    return x


def exact_shear(x, time, weight):
    q, p = x.unbind(dim=-1)
    delta_p = 2 * time * (weight.square().sum() * q - (q * weight).sum(dim=-1, keepdim=True) * weight)
    return torch.stack((q, p + delta_p), dim=-1)


def main():
    torch.manual_seed(39925)
    torch.set_num_threads(2)
    dtype = torch.float64
    n = 4
    time = 0.23
    weight = torch.tensor([0.3, -0.5, 0.4, 0.1], dtype=dtype)
    center = torch.stack((torch.zeros_like(weight), weight), dim=-1)
    skew = torch.tensor([[0, 1], [-1, 0]], dtype=dtype)
    x = torch.randn(128, n, 2, dtype=dtype) * 0.8
    expected = exact_shear(x, time, weight)
    record = {"tokens": n, "time": time, "translation": weight.tolist(), "seeds": 39925, "methods": {}}
    for label, symmetric in (("ordered", False), ("symmetric", True)):
        experiments = []
        prior = None
        for steps in (2, 4, 8, 16, 32, 64):
            output = splitting(x, time, steps, center, skew, symmetric)
            error = relative_error(output, expected)
            experiments.append({"steps": steps, "relative_forward_error": error,
                                "successive_error_ratio": prior / error if prior is not None else None})
            prior = error
        steps = 32
        model = lambda value: (splitting(value, time, steps, center, skew, symmetric), value.new_zeros(()))
        exact = lambda value: (exact_shear(value, time, weight), value.new_zeros(()))
        full = jacobian(model, x[0])
        target = jacobian(exact, x[0])
        record["methods"][label] = {
            "samples": experiments,
            "steps_for_full_jacobian": steps,
            "full_jacobian_relative_error": relative_error(full, target),
            "absolute_full_logdet": float(torch.linalg.slogdet(full)[1].abs()),
        }
    assert record["methods"]["ordered"]["samples"][-1]["successive_error_ratio"] > 1.8
    assert record["methods"]["symmetric"]["samples"][-1]["successive_error_ratio"] > 3.8
    path = ROOT / "expressivity_convergence.json"
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    for label, measures in record["methods"].items():
        print(label, measures["samples"][-1], measures["full_jacobian_relative_error"])


if __name__ == "__main__":
    main()
