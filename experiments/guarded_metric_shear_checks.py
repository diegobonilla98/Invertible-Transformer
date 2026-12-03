import json
import math
from pathlib import Path

import torch
from torch import nn

from experiments.recoverable_metric_receiver_checks import ReceiverFixture, ambient_and_composition, controllability, rank_defects
from src.candidates.recoverable_metric_shear import RecoverableMetricShear


OUTPUT = Path(__file__).parent / "results" / "guarded_metric_shear_checks.json"
SEED = 67323


class ZeroController(nn.Module):
    def forward(self, energies):
        return torch.zeros_like(energies[..., 0])


def tail_derivatives():
    rows = []
    for radius in (1, 10, 100, 1e4, 1e8, 1e100):
        values = torch.ones(5, 2, dtype=torch.float64)
        values[2] *= radius
        state = torch.stack((values.flatten(), torch.zeros(10, dtype=values.dtype)), dim=-1)
        direction = torch.zeros_like(state)
        direction[2, 1] = 1
        chosen = []
        for damping in (0.0, 0.1):
            module = RecoverableMetricShear(ZeroController(), envelope_damping=damping)
            _, tangent = torch.autograd.functional.jvp(lambda current: module(current)[0], state, direction)
            cross = float(tangent[4].norm())
            own, previous = (1 / (module.floor**2 + r**2) for r in (radius, 1))
            mass = own + previous
            gain = module.center * mass / (math.sqrt(2) * (mass + module.damping))
            amplitude = gain * (radius**2 * own) * previous / math.sqrt(1 + 2 * damping * (1 + radius**2))
            expected = 0.5 * radius * (amplitude / (1 + amplitude)) * abs((own - previous) / (own + previous))
            assert abs(cross - expected) / (1 + expected) < 1e-12
            chosen.append(cross)
        rows.append({"radius": radius, "unguarded_cross_derivative_norm": chosen[0], "guarded_cross_derivative_norm": chosen[1]})
    assert rows[-1]["unguarded_cross_derivative_norm"] > 1e98 and max(row["guarded_cross_derivative_norm"] for row in rows) < 1
    return rows


def dense_attention_parity():
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    results = []
    for width in (2, 5, 7):
        fixture = ReceiverFixture(width, envelope_damping=0.1)
        payload = torch.randn(4, fixture.count, dtype=torch.float64, generator=generator) * 0.12
        energy = fixture.state(payload).unflatten(-2, (-1, 2)).square().sum(dim=-1)
        energy = energy / (1 + energy)
        perturbation = torch.randn(energy.shape, dtype=energy.dtype, generator=generator)
        energy = (energy + 0.1 * fixture.controller.tag_radius * perturbation).requires_grad_(True)
        q, k, v, b = fixture.controller.factors(energy)
        q = q / (0.25 + q.square().sum(dim=-1, keepdim=True)).sqrt()
        k = k / (0.25 + k.square().sum(dim=-1, keepdim=True)).sqrt()
        kernel = 1 + fixture.controller.correlation * (q @ k.mT)
        dense = ((kernel @ v) / kernel.sum(dim=-1, keepdim=True) * b).sum(dim=-1)
        factored = fixture.controller(energy)
        probe = torch.randn(dense.shape, dtype=dense.dtype, generator=generator)
        a = torch.autograd.grad(dense, energy, probe)[0]
        e = torch.autograd.grad(factored, energy, probe)[0]
        errors = [float((dense - factored).abs().max().detach()), float((a - e).abs().max())]
        assert errors[0] < 2e-15 and errors[1] < 2e-12
        results.append({"width": width, "output_error": errors[0], "radius_feature_vjp_error": errors[1],
                        "minimum_kernel_weight": float(kernel.min().detach())})
    return results


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing guarded evidence at {OUTPUT}")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    envelope = 0.1
    result = {"device": "cpu", "envelope_damping": envelope, "analytic_tail_derivative": tail_derivatives(),
              "dense_factored_attention_parity": dense_attention_parity(),
              "guarded_receiver_ranks": [rank_defects(ReceiverFixture(width, envelope)) for width in (5, 7)],
              "guarded_routing": controllability(envelope), "both_ambient_directions": ambient_and_composition(envelope)}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
