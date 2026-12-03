import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import roots_laguerre

from src.evaluators.radial_angle_joint_teacher import DONOR_SOFTENING, TARGET_AMPLITUDE, TARGET_BETA, angular_center, energies, inverse_energy, radial_scale, radial_slope


OUTPUT = Path(__file__).parent / "results" / "radial_angle_joint_teacher_bias.json"
BIAS = 0.16
COARSE = (64, 48, 96, 256)
REFINED = (128, 72, 160, 384)


def biased_transport(state, inverse=False):
    d, energy = energies(state).unbind(dim=-1)
    source = inverse_energy(energy, TARGET_BETA) if inverse else energy
    u = -torch.expm1(-source)
    center = angular_center(state[..., :2], d, source, TARGET_AMPLITUDE, 0., True)
    center = center + BIAS * (math.pi * u).sin().square()
    receiver = torch.complex(*state[..., 2:].unbind(-1))
    square_radius = 2 * torch.where(energy > 0, energy, 1)
    character = (receiver / square_radius.sqrt()).square().square()
    offset = center.conj() * character
    if inverse:
        offset = -offset
    angle = -0.5 * torch.atan2(offset.imag, 1 + offset.real)
    scale = radial_scale(source, TARGET_BETA)
    rotated = receiver * torch.complex(angle.cos(), angle.sin()) * (scale.rsqrt() if inverse else scale.sqrt())
    power = offset.real.square() + offset.imag.square()
    angular = torch.log1p(-power) - torch.log1p(power + 2 * offset.real)
    radial = radial_slope(source, TARGET_BETA).log()
    return torch.cat((state[..., :2], torch.stack((rotated.real, rotated.imag), dim=-1)), dim=-1), (
        angular - radial if inverse else angular + radial)


def reference_angular(phase, donor, source):
    u = -torch.expm1(-source)
    soft = donor / (DONOR_SOFTENING**2 + donor.abs().square()).sqrt()
    oscillation = torch.exp(4j * math.pi * u)
    center = (BIAS - TARGET_AMPLITUDE * soft * oscillation) * (math.pi * u).sin().square()
    power = center.abs().square()
    dot = (center.conj() * torch.exp(4j * phase)).real
    return torch.log1p(-power) - torch.log1p(power - 2 * dot)


def calibration():
    n = 257
    theta = 2 * math.pi * torch.arange(n, dtype=torch.float64) / n
    u = (torch.arange(n, dtype=torch.float64) + .5) / n
    e = -torch.log1p(-u)
    donor = torch.tensor(complex(.67, -.23), dtype=torch.complex128)
    ratio = reference_angular(theta[None], donor, e[:, None]).exp()
    average_density = ratio.mean(dim=0)
    conditional_first = (average_density * torch.exp(4j * theta)).mean()
    phase_only = donor.abs() * torch.exp(1j * theta)
    sign_blind_density = reference_angular(theta[None], phase_only[:, None], e[79]).exp().mean(dim=0)
    b0 = BIAS * (math.pi * u[79]).sin().square()
    target_blind = (1 - b0.square()) / (1 + b0.square() - 2 * b0 * (4 * theta).cos())
    base = torch.randn(19, 4, generator=torch.Generator().manual_seed(88741), dtype=torch.float64)
    special = torch.tensor([[0, 0, 0, 0], [.21, -.12, 0, 0], [0, 0, .63, -.14], [1., -2., 1e-14, -.23]], dtype=base.dtype)
    errors = []
    for state in torch.cat((base, special)):
        for inverse in (False, True):
            mapped, logdet = biased_transport(state, inverse=inverse)
            closed, reverse = biased_transport(mapped, inverse=not inverse)
            jacobian = torch.func.jacfwd(lambda value: biased_transport(value, inverse=inverse)[0])(state)
            sign, determinant = torch.linalg.slogdet(jacobian)
            assert sign == 1
            independent = state if inverse else mapped
            observed_energy = energies(independent)[1]
            source = inverse_energy(observed_energy, TARGET_BETA)
            angular = reference_angular(torch.atan2(independent[3], independent[2]),
                                        torch.complex(independent[0], independent[1]), source)
            radial = observed_energy - source - radial_slope(source, TARGET_BETA).log()
            score = logdet + energies(state)[1] - energies(mapped)[1] if inverse else (
                -logdet + energies(mapped)[1] - energies(state)[1])
            errors.append((float((closed - state).abs().max()), float((reverse + logdet).abs()),
                           float((determinant - logdet).abs()), float((angular + radial - score).abs())))
    maxima = np.max(errors, axis=0).tolist()
    result = dict(zip(("state_roundtrip", "logdet_roundtrip", "full_jacobian_logdet_error", "independent_density_error"), maxima))
    result["conditional_angular_normalization_error"] = float((ratio.mean(dim=-1) - 1).abs().max())
    result["conditional_first_character_moment_error"] = float((conditional_first - BIAS / 2).abs())
    result["sign_blind_conditional_poisson_error"] = float((sign_blind_density - target_blind).abs().max())
    assert max(result.values()) < 2e-12
    return result


def angular_marginal_floors(settings):
    num_radius, num_phase, modes, num_angle = settings
    radii, radial_weight = roots_laguerre(num_radius)
    phase = (np.arange(num_phase) + .17) * 2 * math.pi / num_phase
    w = np.sqrt(2 * radii / (DONOR_SOFTENING**2 + 2 * radii))[:, None] * np.exp(1j * phase[None])
    coefficients = np.zeros((modes, modes // 2 + 1))
    for n in range(1, modes + 1):
        for k in range(n // 2 + 1):
            coefficients[n - 1, k] = (math.comb(n, k) * BIAS**(n - k) * (math.comb(2*n, n - 2*k) / 4**n))
    donor_powers = (-TARGET_AMPLITUDE * w.ravel()[:, None])**np.arange(coefficients.shape[-1])[None]
    moments = donor_powers @ coefficients.T
    angle = (np.arange(num_angle) + .31) * 2 * math.pi / num_angle
    angular_basis = np.exp(1j * np.arange(1, modes + 1)[:, None] * angle[None])
    conditional = 1 + 2 * (moments.conj() @ angular_basis).real
    unconditional = 1 + 2 * (coefficients[:, 0] @ angular_basis).real
    assert conditional.min() > 0 and unconditional.min() > 0
    conditional_kl = (conditional * np.log(conditional)).mean(axis=-1).reshape(num_radius, num_phase)
    marginal_kl = (unconditional * np.log(unconditional)).mean()
    return {"any_angle_preserving_kl_nats": float(marginal_kl),
            "donor_copy_angle_preserving_kl_nats": float(radial_weight @ conditional_kl.mean(axis=-1)),
            "elementary_angle_floor_nats": BIAS**2 / 8}


def signed_entropy(order):
    energy, radial_weight = roots_laguerre(order)
    donor_size = np.sqrt(2 * energy / (DONOR_SOFTENING**2 + 2 * energy))
    u, u_weight = np.polynomial.legendre.leggauss(order)
    guard = np.sin(math.pi * (.5 + .5*u))**2
    c = BIAS * guard[None]
    a = TARGET_AMPLITUDE * donor_size[:, None] * guard[None]
    constant = 1 - c*c - a*a
    factor = .5 * (constant + np.sqrt(constant*constant - 4*c*c*a*a))
    weights = radial_weight[:, None] * u_weight[None] / 2
    return {"angular_relative_entropy_to_haar_nats": float((weights * -np.log(factor)).sum()),
            "phase_blind_given_radii_kl_nats": float((weights * (np.log1p(-c*c) - np.log(factor))).sum())}


def run():
    torch.set_num_threads(2)
    coarse = angular_marginal_floors(COARSE) | signed_entropy(96)
    fine = angular_marginal_floors(REFINED) | signed_entropy(192)
    fine["energy_independent_angle_given_donor_kl_nats"] = (fine["angular_relative_entropy_to_haar_nats"]
                                                          - fine["donor_copy_angle_preserving_kl_nats"])
    data = {"device": "cpu", "dtype": "float64", "bias": BIAS, "coarse_marginal_resolution": COARSE,
            "refined_marginal_resolution": REFINED, "floors": fine,
            "refinement_abs_change_nats": {key: abs(fine[key] - coarse[key]) for key in coarse},
            "audit": calibration()}
    encoded = json.dumps(data, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(encoded):
            raise AssertionError(f"radius-angle bias replay disagrees with {OUTPUT}")
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
