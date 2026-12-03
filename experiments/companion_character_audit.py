import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments.ball_companion_audit import Composition
from src.candidates.companion_character_transport import CompanionCharacterTransport, companion_character_displacement
from src.evaluators.mathematics import directional_check, examine, parameter_search


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments" / "results" / "companion_character_audit.json"
GEOMETRIES = (("mixed", 1), ("mixed", 2), ("independent", 1), ("independent", 2), ("rotation", 1))


def direct_reference(values, coefficients, gate, geometry, order, direction):
    pairs = values.unflatten(-1, (2, 2))
    z = torch.complex(*pairs.unbind(-1))
    radius = z.abs()
    epsilon = 1 / 25
    stationary = 2 * epsilon / (3 * epsilon + math.sqrt(9 * epsilon**2 + 8 * epsilon))
    maximum = stationary / (stationary + epsilon) * (1 - stationary)**2
    power = radius.square()
    profile = ((1 - power).clamp_min(0).square() * power / (power + epsilon) / maximum).prod(dim=-1)
    if geometry == "mixed":
        matrix = z.real.new_tensor([[1, 1], [1, -1]]) * order
    else:
        matrix = torch.eye(2, dtype=z.real.dtype) * (2 * order)
    phase = z.angle() @ matrix.mT
    slope = coefficients.unflatten(-1, (2, 2)).tanh()
    raw = torch.complex(*slope.unbind(-1))
    center = direction * 0.55 * (profile * gate)[..., None] * raw / (1 + raw.abs().square()).sqrt()
    support = (radius > 0) & (radius < 1)
    center = torch.where(support.all(dim=-1, keepdim=True), center, 0)
    quotient = 1 + center.conj() * torch.exp(1j * phase)
    step = -2 * quotient.angle() @ matrix.inverse().mT
    moved = z * torch.exp(1j * step)
    mapped = torch.stack((moved.real, moved.imag), dim=-1).flatten(-2)
    logdet = ((1 - center.abs().square()).log() - 2 * quotient.abs().log()).sum(dim=-1)
    return mapped, logdet


def primitive_check(geometry, order):
    random = torch.Generator().manual_seed(94153)
    values = 0.55 * torch.randn(1000, 4, dtype=torch.float64, generator=random)
    values[0, :2] = 0
    values[1, 2:] = 0
    values[2, :2] = torch.tensor([1, 0])
    values[3, :2] = torch.tensor([0.6, 0.8], dtype=values.dtype)
    values[4, 2:] = 1e6
    values[5, 2:] *= 1e-14
    independent = 0.65 * torch.randn(values.shape, dtype=values.dtype, generator=random)
    logits = 2 * torch.randn(values.shape, dtype=values.dtype, generator=random)
    gate = torch.rand(values.shape[:-1], dtype=values.dtype, generator=random)
    delta, det = companion_character_displacement(values, logits, gate, 1, geometry, order)
    expected, expected_det = direct_reference(values, logits, gate, geometry, order, 1)
    moved = values + delta
    reverse_delta, inverse_det = companion_character_displacement(moved, logits, gate, -1, geometry, order)
    first, first_det = companion_character_displacement(independent, logits, gate, -1, geometry, order)
    restored, restored_det = companion_character_displacement(independent + first, logits, gate, 1, geometry, order)
    result = {"reference_state_gap": float((expected - moved).abs().max()),
              "reference_det_gap": float((expected_det - det).abs().max()),
              "data_state_gap": float((delta + reverse_delta).abs().max()),
              "data_logdet_gap": float((det + inverse_det).abs().max()),
              "latent_state_gap": float((first + restored).abs().max()),
              "latent_logdet_gap": float((first_det + restored_det).abs().max())}
    assert max(result.values()) < 2e-14
    return result


def network(geometry, order, depth):
    models = [CompanionCharacterTransport(4, geometry=geometry, order=order, bands=1, heads=2, width=3,
                                          shift=level % 2).double() for level in range(depth)]
    with torch.no_grad():
        for model in models:
            model.projection.weight.normal_(0, 0.95)
            model.readout.weight.normal_(0, 0.88)
            model.base_table.normal_(0, 0.35)
    return Composition(models)


class FinalScale(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow
        self.logscale = nn.Parameter(torch.tensor([-0.15, 0.2, -0.07, 0.04], dtype=torch.float64))

    def forward(self, state):
        mapped, logdet = self.flow(state)
        return mapped * self.logscale.exp(), logdet + len(state) * self.logscale.sum()

    def inverse(self, state):
        mapped, logdet = self.flow.inverse(state * self.logscale.neg().exp())
        return mapped, logdet - len(state) * self.logscale.sum()


def main():
    torch.manual_seed(94157)
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        results = {"primitive": {}, "composed": {}, "gradients": {}, "optimized_condition": {}}
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative",
                "forward_logdet_error", "inverse_logdet_error", "logdet_closure", "inverse_jacobian_product_error")
        for geometry, order in GEOMETRIES:
            key = f"{geometry}_{order}"
            if geometry != "rotation":
                results["primitive"][key] = primitive_check(geometry, order)
            model = FinalScale(network(geometry, order, depth=2))
            state = 0.75 * torch.randn(5, 4, dtype=torch.float64)
            independent = 0.9 * torch.randn_like(state)
            results["composed"][key] = examine(model, state, independent)
            for label, direction, values in (("forward", 1, state), ("inverse", -1, independent)):
                gradient = directional_check(model, values, direction)
                assert max(gradient.values()) < 2e-7
                results["gradients"][f"{key}_{label}"] = gradient
            assert max(results["composed"][key][item] for item in keys) < 1e-10
        torch.manual_seed(94159)
        starts = [torch.randn(4, 4, dtype=torch.float64) for _ in range(2)]
        for geometry in ("mixed", "independent"):
            torch.manual_seed(94161)
            model = network(geometry, 1, depth=1)
            results["optimized_condition"][geometry] = parameter_search(model, starts, 32, True)
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
