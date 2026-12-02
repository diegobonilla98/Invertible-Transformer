import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import roots_laguerre

from src.evaluators.mathematics import jacobian, relative_error
from src.evaluators.phase_teacher import phase_forward, phase_inverse


SEED = 20261202
OUTPUT = Path(__file__).parent / "results" / "phase_teacher_checks.json"


def audit(x, independent):
    y, logdet = phase_forward(x)
    recovered, inverse_logdet = phase_inverse(y)
    arbitrary_origin, _ = phase_inverse(independent)
    recovered_output, _ = phase_forward(arbitrary_origin)
    forward_jacobian = jacobian(phase_forward, x)
    inverse_jacobian = jacobian(phase_inverse, y)
    direct_logdet = torch.linalg.slogdet(forward_jacobian)[1]
    direct_inverse_logdet = torch.linalg.slogdet(inverse_jacobian)[1]
    radii_x = x.unflatten(-1, (-1, 2)).norm(dim=-1)
    radii_y = y.unflatten(-1, (-1, 2)).norm(dim=-1)
    identity = torch.eye(forward_jacobian.shape[0], dtype=x.dtype)
    return {
        "left_roundtrip_relative": relative_error(recovered, x),
        "right_roundtrip_relative": relative_error(recovered_output, independent),
        "forward_logdet_error": float((logdet - direct_logdet).abs()),
        "inverse_logdet_error": float((inverse_logdet - direct_inverse_logdet).abs()),
        "logdet_closure": float((logdet + inverse_logdet).abs()),
        "jacobian_closure": relative_error(inverse_jacobian @ forward_jacobian, identity),
        "radii_drift_relative": relative_error(radii_y, radii_x),
    }


def concentration(block, source):
    direction = block / block.norm(dim=-1, keepdim=True).clamp_min(1e-14)
    source = source / source.norm(dim=-1, keepdim=True).clamp_min(1e-14)
    return float((source * direction).sum(dim=-1).mean())


def conditional_kl_per_pair(order, strength=1.65):
    points, weights = roots_laguerre(order)
    squared_radii = 2 * points
    squared_concentration = strength**2 * np.outer(
        squared_radii / (1 + squared_radii), squared_radii / (1 + squared_radii)**2
    )
    return float(weights @ (-np.log1p(-squared_concentration)) @ weights)


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    base = torch.randn(5, 6, dtype=torch.float64)
    zero_blocks = base.clone()
    zero_blocks[0, :2] = 0
    zero_blocks[-1, 2:4] = 0
    points = {"normal": base, "zero_blocks": zero_blocks, "zero": torch.zeros_like(base), "large": base * 40}
    checks = {
        name: audit(x, torch.randn_like(x)) for name, x in points.items()
    }
    for measurement in checks.values():
        assert max(measurement.values()) < 2e-10
    examples = torch.randn(20000, 12, 4, dtype=torch.float64)
    outputs, logdet = phase_forward(examples)
    source = examples[:, :6, :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    initial = examples[:, 6:, :].unflatten(-1, (-1, 2))
    active = outputs[:, 6:, :].unflatten(-1, (-1, 2))
    dependence = {
        "sample_count": examples.shape[0],
        "mean_phase_alignment_input": concentration(initial, source),
        "mean_phase_alignment_output": concentration(active, source),
        "output_alignment_against_independent_sources": concentration(active, source.roll(shifts=1, dims=0)),
    }
    assert abs(dependence["mean_phase_alignment_input"]) < 0.02
    assert dependence["mean_phase_alignment_output"] > 0.3
    assert abs(dependence["output_alignment_against_independent_sources"]) < 0.02
    pair_count = (examples.shape[-2] // 2) * (examples.shape[-1] // 2)
    expected_kl = conditional_kl_per_pair(128)
    gaussian_floor = {
        "order_64_nats_per_active_pair": conditional_kl_per_pair(64),
        "order_128_nats_per_active_pair": expected_kl,
        "nats_per_coordinate": expected_kl * pair_count / examples[0].numel(),
        "sample_nats_per_coordinate": float(-logdet.mean() / examples[0].numel()),
    }
    assert abs(expected_kl - gaussian_floor["order_64_nats_per_active_pair"]) < 2e-6
    assert abs(gaussian_floor["nats_per_coordinate"] - gaussian_floor["sample_nats_per_coordinate"]) < 0.002
    recorded = {"seed": SEED, "checks": checks, "dependence": dependence, "gaussian_floor": gaussian_floor}
    OUTPUT.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT, dependence, gaussian_floor)


if __name__ == "__main__":
    main()
