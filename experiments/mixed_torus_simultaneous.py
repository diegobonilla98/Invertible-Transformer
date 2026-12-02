import json
import math
from pathlib import Path

import torch
from torch.func import functional_call

from experiments.mixed_torus_checks import fixed_scale
from src.architectures.hybrid import MixedTorus


@torch.no_grad()
def choose_conditioner(model, points):
    examples, tokens, _ = points.shape
    phase = 0.39
    position = 2 * math.pi * (torch.arange(tokens, dtype=torch.float64) + 0.5) / tokens
    mixed = model._mix(points, 1)
    radii_squared = mixed.square().sum(-1)
    energy = radii_squared / (1 + radii_squared)
    projected = (0.7 * energy + (position + phase).sin()).reshape(-1).sort().values
    gaps = projected.diff()
    thresholds = (projected[:-1] + projected[1:]) / 2
    steepness = 8 / float(gaps.min())
    mixer = model.mixer
    width = examples * tokens
    weight = mixer.project.weight.reshape(3, mixer.heads, mixer.width, -1)
    bias = mixer.project.bias.reshape(3, mixer.heads, mixer.width)
    weight.zero_()
    bias.zero_()
    bias[:, 0, 0] = 1
    weight[:, 0, 1:width, 0] = steepness * 0.7
    weight[:, 0, 1:width, 1] = steepness * math.cos(phase)
    weight[:, 0, 1:width, 2] = steepness * math.sin(phase)
    bias[:, 0, 1:width] = -steepness * thresholds
    mixer.output.weight.zero_()
    mixer.output.bias.zero_()
    return float(gaps.min())


def controls_at_points(kernel, points):
    examples, tokens, _ = points.shape
    width = examples * tokens
    models = [MixedTorus(2, width=width, kernel=kernel, positional=True).double() for _ in range(3)]
    min_gaps = []
    for model, scale in zip(models, (1, 0.7, 1.5)):
        fixed_scale(model, scale)
        min_gaps.append(choose_conditioner(model, points))

    def transform(control):
        state = points
        for model, row in zip(models, control):
            first = torch.cat((row, torch.zeros_like(row)))
            weight = torch.stack((first, torch.zeros_like(first)))
            state, _ = functional_call(model, {"mixer.output.weight": weight}, (state,))
        return state

    initial = torch.zeros(3, width, dtype=torch.float64)
    matrix = torch.autograd.functional.jacobian(transform, initial).reshape(2 * width, 3 * width)
    rank = int(torch.linalg.matrix_rank(matrix))
    assert rank == 2 * width, (kernel, tokens, torch.linalg.svdvals(matrix))
    assert torch.allclose(transform(initial), points, rtol=0, atol=2e-15)
    return {"rank": rank, "singular_values": torch.linalg.svdvals(matrix).tolist(), "projected_energy_gaps": min_gaps}


def main():
    torch.manual_seed(716562)
    torch.set_num_threads(2)
    cases = {}
    for examples, tokens in ((2, 3), (2, 5), (3, 5)):
        points = torch.randn(examples, tokens, 2, dtype=torch.float64)
        cases[f"{examples}x{tokens}"] = {kernel: controls_at_points(kernel, points) for kernel in ("softmax", "linear")}
    path = Path(__file__).parent / "results" / "stage_a_mixed_torus_simultaneous.json"
    path.write_text(json.dumps({"seed": 716562, "cases": cases}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "simultaneous two-feature rank checks passed")


if __name__ == "__main__":
    main()
