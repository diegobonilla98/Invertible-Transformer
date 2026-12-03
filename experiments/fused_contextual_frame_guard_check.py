import json
import math
from pathlib import Path

import torch

from src.candidates.companion_character_transport import companion_character_displacement
from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport
from src.candidates.fused_contextual_frame import fused_contextual_prefix


ROOT = Path(__file__).parent / "results"
ANGLES = 256
MARGINS = (1 - 0.85**2, 0.001, 0.0001, 0.00001, 0.000001, 0.00000001)


def _check(dtype, margin):
    transport = ContextualCompanionFrameTransport(
        4, bands=1, heads=1, width=3, guard_inner=math.sqrt(1 - margin),
    ).to(dtype=dtype)
    angles = torch.linspace(0.35, 1.22, ANGLES, dtype=dtype)
    basis = torch.eye(4, dtype=dtype).expand(ANGLES, 4, 4).clone()
    basis[:, 0, 0] = basis[:, 2, 2] = angles.cos()
    basis[:, 0, 2], basis[:, 2, 0] = angles.sin(), -angles.sin()
    sample = torch.zeros(ANGLES, 4, dtype=dtype)
    sample[:, 0] = 1
    gate = torch.ones(ANGLES, dtype=dtype)
    frame = torch.zeros(ANGLES, 6, dtype=dtype)
    angular = torch.tensor([0.61, 0.71, -0.73, 0.79], dtype=dtype).expand(ANGLES, 4)

    def apply(state, direction):
        eligible = (state.detach().abs() <= 1).all(dim=-1, keepdim=True)
        safe = torch.where(eligible, state, 0)
        coordinates = (safe[:, None, :] @ basis).squeeze(1)
        profile = transport._angle_profile(coordinates, basis, safe.square().sum(dim=-1))
        active = profile * eligible.squeeze(-1)
        checked = fused_contextual_prefix(
            state, frame, gate, basis, transport.frame_cap, 1 - transport.guard_inner**2, transport.companion_basis.products,
        )
        torch.testing.assert_close(active, checked[1], rtol=0, atol=0)
        displacement, logdet = companion_character_displacement(coordinates, angular, active, direction)
        return state + (displacement[:, None, :] @ basis.mT).squeeze(1), logdet, active

    output, ld, active = apply(sample, 1)
    reconstructed, inverse_ld, inverse_active = apply(output, -1)
    error, row = (reconstructed - sample).abs().amax(dim=-1).max(dim=0)
    return {
        "margin": 1 - transport.guard_inner**2,
        "active_gate_max": float(active.max()),
        "active_gate_recomputation_error": float((active - inverse_active).abs().max()),
        "forward_identity_error": float((output - sample).abs().max()),
        "roundtrip_error": float(error),
        "largest_roundtrip_error_angle": float(angles[row]),
        "logdet_closure_error": float((ld + inverse_ld).abs().max()),
    }


def main():
    torch.set_num_threads(1)
    report = {
        "device": "cpu",
        "pytorch": torch.__version__,
        "exact_math": "At x=(1,0,0,0), a Givens chart in coordinates 0 and 2 has a torus maximum of 1 in both of those coordinates. Guard, displacement and logdet are exactly zero.",
        "rotation_grid": {"min_radians": 0.35, "max_radians": 1.22, "angles": ANGLES},
        "precision": {str(dtype): [_check(dtype, margin) for margin in MARGINS] for dtype in (torch.float32, torch.float64)},
    }
    assert report["precision"]["torch.float32"][0]["forward_identity_error"] < 1e-10
    assert report["precision"]["torch.float32"][2]["roundtrip_error"] > 0.03
    assert report["precision"]["torch.float64"][-1]["roundtrip_error"] > 0.03
    (ROOT / "fused_contextual_frame_guard_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
