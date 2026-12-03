import json
import math
from pathlib import Path

import torch

from src.candidates.large_motion import large_motion_transport
from src.candidates.signed_polar_context import _angular


OUTPUT = Path(__file__).parent / "results" / "coherent_phase_window_checks.json"
ENERGY = (.005, .02, 4., 6.)
MAX_DETAIL_SHIFT = .55


def smoothstep(t):
    t = t.clamp(0, 1)
    return t.square() * (3 - 2 * t)


def window(energy):
    low, left, right, high = ENERGY
    return smoothstep((energy - low) / (left - low)) * smoothstep((high - energy) / (high - right))


def rotate(values, angle):
    cx = values[..., 0] * angle.cos() - values[..., 1] * angle.sin()
    cy = values[..., 0] * angle.sin() + values[..., 1] * angle.cos()
    return torch.stack((cx, cy), dim=-1)


def chart(pairs, direction, guarded):
    mean, detail = pairs.unbind(dim=-2)
    energy = .5 * mean.square().sum(dim=-1)
    detail_energy = .5 * detail.square().sum(dim=-1)
    weight = window(energy) if guarded else 1
    phi = weight * 1.2 * (detail_energy / (1 + detail_energy))
    return torch.stack((rotate(mean, direction * phi), detail), dim=-2)


def signature(values):
    energy = .5 * values.square().sum(dim=-1)
    weight = window(energy)
    safe = torch.where(weight > 0, energy, 1)
    return weight[..., None] * values * (2 * safe).rsqrt()[..., None]


def mean_radius(values, gain, direction):
    energy = .5 * values.square().sum(dim=-1)
    _, left, right, _ = ENERGY
    span = .5 * (right - left)
    centered = (energy - left) / span - 1
    delta, determinant = large_motion_transport(centered, gain, direction)
    scale = (1 + span * delta / energy.clamp_min(left)).sqrt()
    return values * scale[..., None], determinant


def detail_radius(values, a, direction):
    energy = .5 * values.square().sum(dim=-1)
    if direction == -1:
        coefficient = 1 + a - energy
        root = (coefficient.square() + 4 * energy).sqrt()
        central = coefficient >= 0
        denominator = torch.where(central, coefficient + root, 1)
        source = torch.where(central, 2 * energy / denominator, .5 * (root - coefficient))
    else:
        source = energy
    scale = (1 + a / (1 + source)).pow(direction * .5)
    determinant = direction * (a / (1 + source).square()).log1p()
    return values * scale[..., None], determinant


def transport(pairs, direction, guarded=True):
    mean, detail = chart(pairs, 1, guarded).unbind(dim=-2)
    remote = signature(mean).roll(1, dims=-2)
    a = MAX_DETAIL_SHIFT * remote[..., 0]
    angular = .45 * remote
    mean, log_mean = mean_radius(mean, .45 * remote[..., 1], direction)
    if direction == 1:
        detail, log_radial = detail_radius(detail, a, direction)
        detail, log_angular = _angular(detail, angular, 1, direction)
    else:
        detail, log_angular = _angular(detail, angular, 1, direction)
        detail, log_radial = detail_radius(detail, a, direction)
    output = chart(torch.stack((mean, detail), dim=-2), -1, guarded)
    return output, (log_mean + log_radial + log_angular).sum(dim=-1)


def norm_ratio(state):
    mean, detail = state.unbind(dim=-2)
    numerator = detail.square().sum(dim=-1)
    denominator = numerator + mean.square().sum(dim=-1)
    return numerator / torch.where(denominator > 0, denominator, 1)


def audit():
    generator = torch.Generator(device="cpu").manual_seed(199321)
    rows = []
    for pair_count in (2, 4, 8, 16, 32):
        state = .8 * torch.randn(pair_count, 2, 2, dtype=torch.float64, generator=generator)
        state[0] = state.new_tensor([[1., 1.], [.7, .3]])
        state[1, 0] = state.new_tensor([.8, .6])
        state[1, 1] = 0
        if pair_count > 2:
            state[2, 0] = 0
        for direction in (1, -1):
            forward, ld = transport(state, direction)
            replay, inv_ld = transport(forward, -direction)
            jac1 = torch.func.jacfwd(lambda value: transport(value, direction)[0])(state).reshape(4*pair_count, 4*pair_count)
            jac2 = torch.func.jacfwd(lambda value: transport(value, -direction)[0])(forward).reshape(4*pair_count, 4*pair_count)
            sign, exact_ld = torch.linalg.slogdet(jac1)
            assert sign == 1
            sample = state if direction == 1 else forward
            recipient = forward if direction == 1 else state
            eta = norm_ratio(sample)
            upper = (1 + MAX_DETAIL_SHIFT) * eta / (.55 * (1 - eta) + (1 + MAX_DETAIL_SHIFT) * eta)
            assert float((norm_ratio(recipient) - upper).max()) <= 2e-15
            row = {"pairs": pair_count, "direction": direction, "state_closure": float((replay - state).abs().max()),
                   "ld_closure": float((ld + inv_ld).abs()), "full_jacobian_logdet_error": float((ld - exact_ld).abs()),
                   "inverse_jacobian_defect": float((jac2 @ jac1 - torch.eye(4*pair_count, dtype=state.dtype)).abs().max()),
                   "forward_spectral_norm": float(torch.linalg.matrix_norm(jac1, ord=2)),
                   "reverse_spectral_norm": float(torch.linalg.matrix_norm(jac2, ord=2)),
                   "invariant_error": float((signature(chart(forward, 1, True)[..., 0, :]) -
                                             signature(chart(state, 1, True)[..., 0, :])).abs().max()),
                   "unchanged_zero_detail": bool(recipient[1, 1].eq(0).all()),
                   "moving_diagonal_mean": float((recipient[1, 0] - sample[1, 0]).norm())}
            assert max(row[key] for key in ("state_closure", "ld_closure", "full_jacobian_logdet_error",
                                           "inverse_jacobian_defect", "invariant_error")) < 2e-12
            assert row["unchanged_zero_detail"] and row["moving_diagonal_mean"] > .001
            rows.append(row)
    return rows


def tail_obstruction():
    rows = []
    for radius in (2., 4., 10., 100., 1e4, 1e6):
        state = torch.tensor([[[1., 1.], [.7, .3]], [[radius, 0.], [1., 0.]]], dtype=torch.float64)
        entry = {"recipient_mean_norm": radius}
        for guarded, label in ((False, "unwindowed"), (True, "windowed")):
            jacobian = torch.func.jacfwd(lambda value: transport(value, 1, guarded)[0])(state)
            entry[f"{label}_donor_mean_to_recipient_mean"] = float(torch.linalg.matrix_norm(jacobian[1, 0, :, 0, 0, :], ord=2))
        rows.append(entry)
    assert rows[-1]["unwindowed_donor_mean_to_recipient_mean"] > 10000
    assert rows[-1]["windowed_donor_mean_to_recipient_mean"] == 0
    return rows


def run():
    torch.set_num_threads(2)
    result = {"device": "cpu", "dtype": "float64", "energy_windows": ENERGY, "checks": audit(),
              "recipient_tail_stress": tail_obstruction()}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(encoded):
            raise AssertionError(f"coherent phase test disagrees with {OUTPUT}")
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
