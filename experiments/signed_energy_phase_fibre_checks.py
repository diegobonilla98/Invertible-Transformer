import json
import math
from pathlib import Path

import torch
from torch.func import jacrev

from src.candidates.signed_energy_phase_fibre import _weighted_geometry, _weighted_remote, signed_energy_phase_fibre


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "signed_energy_phase_fibre_checks.json"


def fixture(shares, energies, angles, phases):
    share, energy, anchor, phase = (torch.as_tensor(sequence, dtype=DTYPE)
                                     for sequence in (shares, energies, angles, phases))
    other = 2 * anchor - phase
    z = torch.stack((anchor.cos(), anchor.sin()), dim=-1) * (energy * share).sqrt()[..., None]
    w = torch.stack((other.cos(), other.sin()), dim=-1) * (energy * (1 - share)).sqrt()[..., None]
    return torch.stack((z, w), dim=-2)


def dense_context_error(points):
    _, _, _, log_energy, _, h = _weighted_geometry(points)
    weights = 1 + .8 * (log_energy[:, None] - log_energy[None, :]).cos()
    weights.fill_diagonal_(0)
    weights /= weights.sum(dim=-1, keepdim=True)
    return float((weights @ h - _weighted_remote(h, log_energy, 1., .8, "signed")).abs().max())


def ambient_audit():
    cases = {
        "interior": fixture([.49, .64, .41], [1.4, 2.2, 4], [.32, -1.02, .22], [2.4, -.52, .31]),
        "radial_seams": fixture([.25, .75, .5], [2.2, 1.8, 3.18], [.72, -1.4, 1.30], [2.2, -1.52, -.31]),
        "phase_window": fixture([.08, .22, .78, .92], [.8, .3, 5, 2], [.4, -.2, .5, 1.32], [1., 2., -1., .32]),
        "axes_and_origin": fixture([0, 0, 1., .53], [0, 1.1, 1.98, 3.4], [.3, .7, -.1, .2], [.44, .6, .7, .8]),
    }
    results = {}
    for label, point in cases.items():
        rows = []
        for direction in (1, -1):
            output, ld = signed_energy_phase_fibre(point, direction)
            inverse, inverse_ld = signed_energy_phase_fibre(output, -direction)
            shape = point.shape
            jacobian = jacrev(lambda v: signed_energy_phase_fibre(v.reshape(shape), direction)[0].flatten())(point.flatten())
            inverse_jacobian = jacrev(lambda v: signed_energy_phase_fibre(v.reshape(shape), -direction)[0].flatten())(
                output.flatten())
            det_sign, autodiff = torch.linalg.slogdet(jacobian)
            assert det_sign == 1
            norm_error = (point.square().sum(dim=(-2, -1)) - output.square().sum(dim=(-2, -1))).abs().max()
            conserved = _weighted_geometry(point)[-1]
            recovered = _weighted_geometry(output)[-1]
            rows.append(torch.stack(((inverse - point).abs().max(), ((ld + inverse_ld).sum()).abs(),
                                     (ld.sum() - autodiff).abs(),
                                     (inverse_jacobian @ jacobian - torch.eye(point.numel(), dtype=DTYPE)).abs().max(),
                                     norm_error, (conserved - recovered).abs().max())))
        errors = torch.stack(rows).amax(dim=0)
        assert errors.max() < 5e-14
        names = ("closure", "logdet_closure", "full_ad_error", "jacobian_product", "pair_energy", "signed_features")
        results[label] = {key: float(value) for key, value in zip(names, errors)}
        results[label]["dense_attention_difference"] = dense_context_error(point)
        assert results[label]["dense_attention_difference"] < 1e-14
    return results


def scaled_intervention():
    state = fixture([.5, .5, .5], [1, math.exp(math.pi / 2), math.exp(math.pi)], [math.pi / 4] * 3, [0, .64, -.83])
    results = {}
    for scale in (1., 1e2, 1e4, 1e6):
        waves = scale * state
        reversed_donor = waves.clone()
        reversed_donor[0] *= -1
        output, _ = signed_energy_phase_fibre(waves, 1)
        intervention, _ = signed_energy_phase_fibre(reversed_donor, 1)
        axis_original, _ = signed_energy_phase_fibre(waves, 1, value_kind="axis")
        axis_flipped, _ = signed_energy_phase_fibre(reversed_donor, 1, value_kind="axis")
        pooled, _ = signed_energy_phase_fibre(waves, 1, affinity=0)
        pooled_flip, _ = signed_energy_phase_fibre(reversed_donor, 1, affinity=0)
        displacement = (output[1:] - intervention[1:]).reshape(2, 4).norm(dim=-1)
        pooled_displacement = (pooled[1:] - pooled_flip[1:]).reshape(2, 4).norm(dim=-1)
        q_size = waves[..., 0, :].norm(dim=-1).square() * waves[..., 1, :].norm(dim=-1)
        compact_q_magnitude = q_size / (1 + q_size.square()).sqrt()
        reduced = (axis_original[1:] - axis_flipped[1:]).abs().max()
        assert reduced == 0
        z_change = (output[1:, 0].norm(dim=-1) - intervention[1:, 0].norm(dim=-1)).abs()
        w_change = (output[1:, 1].norm(dim=-1) - intervention[1:, 1].norm(dim=-1)).abs()
        results[str(scale)] = {"query_specific_signed_remote_displacement": displacement.tolist(),
                               "query_specific_displacement_ratio": float(displacement[0] / displacement[1]),
                               "pooled_signed_remote_displacement": pooled_displacement.tolist(),
                               "axis_control_difference": float(reduced),
                               "standard_compactified_monomial_magnitude": compact_q_magnitude.tolist(),
                               "both_endpoint_radius_changes": torch.stack((z_change, w_change), dim=-1).tolist()}
    limit = results["1000000.0"]
    assert abs(limit["query_specific_displacement_ratio"] - 3) < 1e-7
    assert min(limit["query_specific_signed_remote_displacement"]) > .1
    expected_pool = limit["pooled_signed_remote_displacement"]
    assert abs(expected_pool[0] - expected_pool[1]) < 1e-7
    assert min(min(row) for row in limit["both_endpoint_radius_changes"]) > .01
    return results


def whitening_intervention():
    physical = fixture([.5, .47, .61], [1., 2., 4.], [.7, -.4, 1.21], [.44, 1.1, -.31])
    affine = torch.tensor([[2., .41], [.17, .53]], dtype=DTYPE)
    whitening = torch.linalg.inv(affine)
    white = physical @ whitening.mT
    raw_map = signed_energy_phase_fibre(physical, 1)[0] @ whitening.mT
    conjugated = signed_energy_phase_fibre(white @ affine.mT, 1)[0] @ whitening.mT
    white_map = signed_energy_phase_fibre(white, 1)[0]
    commute_error = (raw_map - white_map).norm()
    conjugation_error = (raw_map - conjugated).norm()
    assert commute_error > 1e-2 and conjugation_error < 2e-15
    return {"prewhitening_vs_residual_order_difference": float(commute_error),
            "explicit_conjugation_difference": float(conjugation_error)}


def main():
    torch.set_num_threads(1)
    result = {"ambient_fp64": ambient_audit(), "scaled_signed_intervention": scaled_intervention(),
              "whitening_intervention": whitening_intervention()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
