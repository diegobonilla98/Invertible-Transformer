import json
from pathlib import Path

import torch

from experiments.fused_contextual_frame_guard_check import ANGLES, MARGINS
from src.candidates.companion_character_transport import companion_character_displacement
from src.candidates.rounded_torus_guard import rounded_torus_profile


OUTPUT = Path(__file__).parent / "results" / "rounded_torus_guard_checks.json"


def check(dtype, margin, radius):
    angles = torch.linspace(0.35, 1.22, ANGLES, dtype=dtype)
    basis = torch.eye(4, dtype=dtype).expand(ANGLES, 4, 4).clone()
    basis[:, 0, 0] = basis[:, 2, 2] = angles.cos()
    basis[:, 0, 2], basis[:, 2, 0] = angles.sin(), -angles.sin()
    sample = torch.zeros(ANGLES, 4, dtype=dtype)
    sample[:, 0] = radius
    parameters = torch.tensor([0.61, 0.71, -0.73, 0.79], dtype=dtype).expand(ANGLES, 4)

    def apply(state, direction):
        coordinates = (state.unsqueeze(-2) @ basis).squeeze(-2)
        active = rounded_torus_profile(coordinates, basis, margin)
        displacement, logdet = companion_character_displacement(coordinates, parameters, active, direction)
        return state + (displacement.unsqueeze(-2) @ basis.mT).squeeze(-2), logdet, active

    output, ld, active = apply(sample, 1)
    reconstructed, inverse_ld, inverse_active = apply(output, -1)
    tracked = sample.clone().requires_grad_()
    stage, logdet, activation = apply(tracked, 1)
    gradient = torch.autograd.grad(stage.sum() + logdet.sum() + activation.sum(), tracked)[0]
    score_error = None
    if dtype == torch.float64:
        selected = ANGLES // 2
        local_basis = basis[selected]

        def exact_map(state):
            coordinates = state @ local_basis
            profile = rounded_torus_profile(coordinates, local_basis, margin)
            delta, _ = companion_character_displacement(coordinates, parameters[selected], profile, 1)
            return state + delta @ local_basis.mT

        jacobian = torch.autograd.functional.jacobian(exact_map, sample[selected])
        score_error = float((torch.linalg.slogdet(jacobian).logabsdet - ld[selected]).abs())
    return {"margin": margin, "radius": radius, "active_gate_max": float(active.max()),
            "forward_max_change": float((output - sample).abs().max()),
            "roundtrip_max_error": float((reconstructed - sample).abs().max()),
            "logdet_closure_max": float((ld + inverse_ld).abs().max()),
            "recovered_gate_max_error": float((active - inverse_active).abs().max()),
            "gradient_finite": bool(gradient.isfinite().all()), "logdet_error": score_error}


def main():
    torch.set_num_threads(1)
    evidence = {str(dtype): [check(dtype, margin, radius) for margin in MARGINS for radius in (1, 0.99999, 0.9)]
                for dtype in (torch.float32, torch.float64)}
    for dtype, records in evidence.items():
        for item in records:
            assert item["gradient_finite"]
            if item["radius"] == 1:
                assert item["active_gate_max"] == item["forward_max_change"] == item["roundtrip_max_error"] == 0
        assert any(row["active_gate_max"] > 0.9 and row["forward_max_change"] > 0.01 for row in records)
        assert max(row["roundtrip_max_error"] for row in records) < (2e-6 if dtype == "torch.float32" else 1e-12)
        assert all(row["logdet_error"] is None or row["logdet_error"] < 1e-10 for row in records)
    report = {"scope": "256 analytic boundary frames from earlier thin-margin counterexample and interior replay",
              "formula": "smooth upper bound on the squared coordinate excursion, with inward padding",
              "rows": evidence}
    encoded = json.dumps(report, indent=2, allow_nan=False) + chr(10)
    if OUTPUT.exists():
        assert json.loads(OUTPUT.read_bytes()) == report
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
