import json
from pathlib import Path

import numpy as np
import torch
from torch.func import jacrev

from src.candidates.overlap_cycle_phase import OverlapCyclePhase


OUTPUT = Path(__file__).parent / "results" / "overlap_cycle_exchange_checks.json"


def spectrum_checks(vertices):
    indices = np.arange(vertices)
    d = np.eye(vertices) - np.roll(np.eye(vertices), -1, axis=1)
    constant_weight = 0.5
    computed = np.linalg.eigvalsh(constant_weight * d.T @ d / 4)
    expected = np.sort(constant_weight * np.sin(np.pi * indices / vertices)**2)
    gap = abs(computed - expected).max()
    assert gap < 2e-15
    balanced = (-1.)**indices
    cancellation_rank = int(np.linalg.matrix_rank(d.T @ (balanced[:, None] * d)))
    assert cancellation_rank == vertices - 2
    return {"planes": 2 * vertices, "singular_value_gap": float(gap),
            "fraction_at_least_quarter": float((computed >= 0.25 - 1e-14).mean()),
            "smallest_positive_singular": float(computed[1]), "balanced_cancellation_rank": cancellation_rank}


@torch.no_grad()
def ambient_checks(vertices):
    model = OverlapCyclePhase(width=1, readout_scale=6.0, geometry="banked", context="local").double()
    model.project.weight.zero_()
    model.project.bias.zero_()
    model.project.weight[0, -1] = 2.0
    model.readout.weight[0, 0] = 1.0
    plane = torch.zeros(2 * vertices, 2, dtype=torch.float64)
    plane[:, 0] = 1
    derivative = jacrev(lambda x: model(x)[0])(plane)
    output, ld = model(plane)
    torch.testing.assert_close(output, plane, atol=1e-15, rtol=0)
    local = torch.linalg.svdvals(derivative[:vertices, 1, vertices:, 1])
    reverse = torch.linalg.svdvals(derivative[vertices:, 1, :vertices, 1])
    torch.testing.assert_close(local, reverse, atol=2e-15, rtol=0)
    numerical_rank = int((local > 1e-9).sum())
    assert numerical_rank == vertices - 1
    assert int((local > 0.2).sum()) >= vertices // 2
    return {"planes": 2 * vertices, "one_direction_rank": numerical_rank,
            "singulars_over_0_2": int((local > 0.2).sum()), "largest_singular": float(local[0]),
            "smallest_positive_singular": float(local[-2]), "forward_logdet": float(ld)}


def main():
    torch.set_num_threads(2)
    mathematical = [spectrum_checks(vertices) for vertices in (4, 16, 64, 256)]
    implementation = [ambient_checks(vertices) for vertices in (4, 16, 64)]
    result = {"numpy": np.__version__, "torch": torch.__version__, "math_spectra": mathematical,
              "production_cartesian_ad": implementation}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(implementation)


if __name__ == "__main__":
    main()
