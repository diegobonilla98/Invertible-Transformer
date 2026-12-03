import json
import math
from pathlib import Path

import torch

from src.candidates.coherent_phase_hybrid import hybrid_detail_transport


OUTPUT = Path(__file__).parent / "results" / "harmonic_annulus_closure_checks_v1.json"
RADII = (.15, .5, 1., 1.8, 4., 8.)
STEPS = (.08, .04, .02, .01, .005, .0025, .00125, .000625)
WORD = (("first_sine", 1), ("second_sine", 1), ("first_sine", -1), ("second_sine", -1),
        ("second_cosine", 1), ("first_cosine", 1), ("second_cosine", -1), ("first_cosine", -1))


def _apply_word(values, step, inverse=False):
    codes = {"first_sine": ((-step / 2, 0), 0, 0), "first_cosine": ((0, step / 2), 0, 0),
             "second_sine": ((0, 0), -step, 0), "second_cosine": ((0, 0), step, math.pi / 4)}
    total_logdet = values.new_zeros(values.shape[:-1])
    word = reversed(WORD) if inverse else WORD
    for mode, direction in word:
        center, contrast, axis = codes[mode]
        values, logdet = hybrid_detail_transport(values, values.new_tensor(0), values.new_tensor(center),
                                                  values.new_tensor(contrast), values.new_tensor(axis),
                                                  -direction if inverse else direction)
        total_logdet = total_logdet + logdet
    return values, total_logdet


def _angles_between(before, after):
    x, y = before.unbind(dim=-1)
    u, v = after.unbind(dim=-1)
    return torch.atan2(x * v - y * u, x * u + y * v)


def run():
    torch.set_num_threads(1)
    radii = torch.tensor(RADII, dtype=torch.float64)
    angles = 2 * math.pi * torch.arange(129, dtype=torch.float64) / 129 - math.pi
    r, theta = torch.meshgrid(radii, angles, indexing="ij")
    inputs = r[..., None] * torch.stack((theta.cos(), theta.sin()), dim=-1)
    strength = r.pow(3) / (1 + r.square()).pow(2.5)
    target_angle = strength * (3 * theta).sin()
    target_logdet = 3 * strength * (3 * theta).cos()
    results = []
    for step in STEPS:
        output, logdet = _apply_word(inputs, step)
        recovered, inverse_logdet = _apply_word(output, step, inverse=True)
        processed, independent_inverse_ld = _apply_word(inputs, step, inverse=True)
        closed, independent_forward_ld = _apply_word(processed, step)
        angle_error = (_angles_between(inputs, output) / step**2 - target_angle).abs()
        logdet_error = (logdet / step**2 - target_logdet).abs()
        results.append({"step": step, "maximum_scaled_angle_error": angle_error.max().item(),
                        "maximum_scaled_logdet_error": logdet_error.max().item(),
                        "maximum_scaled_angle_error_by_radius": angle_error.amax(1).tolist(),
                        "maximum_scaled_logdet_error_by_radius": logdet_error.amax(1).tolist(),
                        "maximum_radius_error": (torch.linalg.vector_norm(output, dim=-1) - r).abs().max().item(),
                        "maximum_forward_first_closure_error": (inputs - recovered).abs().max().item(),
                        "maximum_inverse_first_closure_error": (inputs - closed).abs().max().item(),
                        "maximum_logdet_cancellation_error": max((logdet + inverse_logdet).abs().max().item(),
                                                                  (independent_inverse_ld + independent_forward_ld)
                                                                  .abs().max().item())})
    for error, tolerance in (("maximum_scaled_angle_error", 2e-4), ("maximum_scaled_logdet_error", 5e-4)):
        assert results[-1][error] < tolerance
        assert all(current[error] < previous[error] for previous, current in zip(results, results[1:]))
    for error in ("maximum_radius_error", "maximum_forward_first_closure_error",
                  "maximum_inverse_first_closure_error", "maximum_logdet_cancellation_error"):
        assert max(row[error] for row in results) < 1e-13
    return {"dtype": "float64", "radii": list(RADII), "angles_per_radius": 129,
            "word_in_application_order": [[name, direction] for name, direction in WORD],
            "target_angle_per_step_squared": "a(r) b(r) sin(3 theta)",
            "target_logdet_per_step_squared": "3 a(r) b(r) cos(3 theta)",
            "results": results}


if __name__ == "__main__":
    result = run()
    encoded = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if OUTPUT.is_file():
        if OUTPUT.read_bytes() != encoded:
            raise RuntimeError(f"replayed commutator audit disagrees with {OUTPUT}")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(encoded)
    print(json.dumps(result["results"][-1], indent=2))
