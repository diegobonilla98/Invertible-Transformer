import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.adaptive_hyperedge_phase_checks import audited_case
from src.evaluators.recoverable_receiver_likelihood import ReceiverLikelihoodTeacher, circle_increment, poisson_log, quotient_angles


OUTPUT = Path(__file__).parent / "results" / "recoverable_receiver_likelihood_checks.json"
SEED = 67387


def forward_inverse_and_density():
    rng = np.random.default_rng(SEED + 100)
    records = []
    for width in (2, 4):
        teacher = ReceiverLikelihoodTeacher(width)
        x, _ = teacher.sample_base(12, rng)
        raw, _ = teacher.sample_base(12, rng)
        with torch.no_grad():
            native, ld = teacher.transport(torch.from_numpy(x))
            direct, reported = teacher.direct(x)
            retrieved, ild = teacher.transport.inverse(torch.from_numpy(raw))
            exact_inverse, exact_ild = teacher.direct(raw, inverse=True)
            combined = teacher.base_log_density(x) - reported
            standalone = teacher.log_density(native.numpy())
            error = max(float(abs(native.numpy() - direct).max()), float(abs(retrieved.numpy() - exact_inverse).max()))
            det = max(float(abs(ld.numpy() - reported).max()), float(abs(ild.numpy() - exact_ild).max()))
            recovered_radial, latent = teacher.base_log_density(native.numpy()), teacher.base_log_density(x)
            density = float(abs(combined - standalone).max())
            radial = float(abs(recovered_radial - latent).max())
            assert max(error, det, density, radial) < 1e-10
            radius = np.linalg.norm(direct, axis=-1).reshape(len(direct), teacher.groups, 2)
            actual_energy = radius**2 / (1 + radius**2)
            actual_payload = np.tanh(teacher.payload_scale * (actual_energy[:, teacher.donor, 1] - 0.5))
            observed = teacher.transport.shear.controller(torch.from_numpy(actual_energy)).numpy()
            message_error = float(abs(observed[:, teacher.receiver] - actual_payload @ teacher.messages.T).max())
            assert message_error < 2e-15
        records.append({"width": width, "planes": 2 * teacher.groups, "numpy_state_max": error, "numpy_logdet_max": det,
                        "change_of_variables_density_max": density, "radius_log_density_max": radial,
                        "jittered_exact_message_error": message_error, "nonzero_volume_change": float(abs(reported).max())})
        if width == 2:
            ambient = audited_case(teacher.transport, torch.from_numpy(x[0]), torch.from_numpy(raw[0]))
            zeros = torch.from_numpy(x[1].copy())
            zeros[2] = 0
            zero_ambient = audited_case(teacher.transport, zeros, torch.from_numpy(raw[0]))
    return {"both_transports": records, "ambient_ad": ambient, "zero_plane_ambient_ad": zero_ambient}


def radial_normalizer():
    teacher = ReceiverLikelihoodTeacher(2)
    example, _ = teacher.sample_base(1, np.random.default_rng(SEED + 500))
    state = torch.from_numpy(example[0])
    nuisance = torch.from_numpy(teacher.nuisance)

    def variables(value):
        pairs = value.unflatten(-2, (-1, 2))
        power = pairs.square().sum(dim=-1)
        energy = power / (1 + power)
        angles = torch.atan2(pairs[..., 1], pairs[..., 0])
        payload = (teacher.payload_scale * (energy[teacher.donor, 1] - 0.5)).tanh()
        return torch.cat((payload, energy[nuisance], angles.flatten()))

    ambient = torch.autograd.functional.jacobian(variables, state, vectorize=True).flatten(1)
    normalizer = 2 * teacher.groups * math.log(2 * math.pi) + teacher.log_ball_volume + int(teacher.nuisance.sum()) * math.log(2 * teacher.halfwidth)
    by_jacobian = float(torch.linalg.slogdet(ambient).logabsdet) - normalizer
    expected = float(teacher.base_log_density(example)[0])
    error = abs(by_jacobian - expected)
    assert error < 1e-10
    return {"ambient_coordinates": state.numel(), "change_of_coordinates_logdensity_error": error}


def linear_pool(width):
    matrices = []
    for role in range(2):
        active = (np.arange(width) % 2 == role).astype(np.float64)
        matrices.append(np.kron(active[None], np.eye(width)))
    return np.concatenate(matrices, axis=0)


def analytic_certificate(teacher):
    low, high = (teacher.base_energy + sign * teacher.halfwidth for sign in (-1, 1))
    powers = [value / (1 - value) for value in (low, high)]
    w_low = (teacher.transport.floor**2 + 0.5 * powers[1].sum(axis=-1))**-1
    w_high = (teacher.transport.floor**2 + 0.5 * powers[0].sum(axis=-1))**-1
    ell = w_low + np.roll(w_low, 1)
    support_power = powers[1].sum(axis=-1) + np.roll(powers[1].sum(axis=-1), 1)
    soft = w_low * np.sqrt(powers[0].prod(axis=-1))
    lower_guard = ell * soft * np.roll(soft, 1) / (
        math.sqrt(2) * (ell + teacher.transport.damping) * np.sqrt(1 + teacher.transport.envelope_damping * support_power)
    )
    a = (teacher.transport.preload * lower_guard)[teacher.receiver]
    c = (teacher.transport.shear.center * lower_guard)[teacher.receiver]
    c_upper = teacher.transport.shear.center / math.sqrt(2)
    argument = (
        0.5 * np.maximum(abs(np.log(w_low / np.roll(w_high, 1))), abs(np.log(w_high / np.roll(w_low, 1))))[teacher.receiver]
        + teacher.transport.shear.metric_gain * teacher.radius * np.linalg.norm(teacher.messages, axis=-1)
    )
    delta_mean_lower = (4 / 3) * np.arctan(c / (2 * (1 + c_upper)))
    moment_derivative = a * math.cos(2 * math.asin(c_upper)) * delta_mean_lower / np.cosh(argument)**2
    lambda_lower = float(moment_derivative.min() * teacher.transport.shear.metric_gain * np.linalg.svd(teacher.messages, compute_uv=False)[-1])
    s = linear_pool(teacher.width)
    rank = int(np.linalg.matrix_rank(s))
    lower = lambda_lower**2 * (teacher.count - rank) * teacher.radius**2 / (2 * teacher.count * (teacher.count + 2))
    assert 0 < lambda_lower and 0 < lower
    return {"payload_dimensions": teacher.count, "transcript_rank": rank, "moment_lipschitz_lower": lambda_lower,
            "linear_pool_joint_expected_kl_lower_nats": lower, "guaranteed_angle_derivative_lower": float(moment_derivative.min())}


def oracle_quadrature(a, c, baseline, direction, radius, nodes):
    angle = 2 * math.pi * np.arange(nodes) / nodes
    grid, weights = np.polynomial.legendre.leggauss(nodes)
    angle_shift = circle_increment(angle, c)
    kappa = np.tanh(baseline + direction * radius * grid)
    phase = angle_shift[None] * kappa[:, None]
    density = np.exp(poisson_log(angle[None, None], a, phase[:, :, None]))
    mixed = (density * (weights[:, None, None] / 2)).sum(axis=0)
    cross = float((mixed * np.log(mixed)).mean())
    oracle_excess = -math.log1p(-a**2) - cross
    phase_disagreement = angle_shift[None] * (kappa[:, None] - np.tanh(baseline))
    point_kl = np.log1p(2 * a**2 * (1 - np.cos(phase_disagreement)) / (1 - a**2)**2)
    mean_fill = float((point_kl.mean(axis=-1) * weights).sum() / 2)
    return oracle_excess, mean_fill, float(abs(mixed.mean(axis=-1) - 1).max())


def oracle_control(teacher):
    samples = 240
    rng = np.random.default_rng(SEED + 6000)
    radii, payload = teacher.sample_radii(samples, rng)
    a, c, base = teacher.centers(radii)
    direction = np.zeros(teacher.count)
    direction[0], direction[2 * teacher.width] = 2**-0.5, -2**-0.5
    transcript = linear_pool(teacher.width)
    assert np.max(abs(transcript @ direction)) == 0
    projected = payload - (payload @ direction)[:, None] * direction
    movement = teacher.messages @ direction
    affected = np.flatnonzero(abs(movement) > 1e-14)
    assert affected.tolist() == [0, 2 * teacher.width]
    coordinates = teacher.receiver[0]
    radius = np.sqrt(np.maximum(0, teacher.radius**2 - (projected**2).sum(axis=-1)))
    speed = teacher.transport.shear.metric_gain * movement[0]
    fixed = base[:, coordinates] + teacher.transport.shear.metric_gain * (projected @ teacher.messages[0])
    preliminary, precise = [], []
    for left, right, init, spread in zip(a[:, coordinates], c[:, coordinates], fixed, radius, strict=True):
        preliminary.append(oracle_quadrature(left, right, init, speed, spread, 32))
        precise.append(oracle_quadrature(left, right, init, speed, spread, 64))
    first, second = np.asarray(preliminary), np.asarray(precise)
    gaps = second[:, 0]
    agreement = float(abs(first[:, :2] - second[:, :2]).max())
    assert gaps.min() > 0 and np.all(second[:, 1] > gaps) and np.max(second[:, 2]) < 1e-10 and agreement < 1e-8
    return {"independent_radius_disclosures": samples, "original_labeled_pool_width": int(np.linalg.matrix_rank(transcript)),
            "stronger_oracle_disclosure_width": teacher.count - 1, "affected_receiver_count": len(affected),
            "independent_receiver_kl_nats": float(gaps.mean()), "independent_receiver_kl_sample_sd": float(gaps.std(ddof=1)),
            "mean_payload_fill_kl_nats": float(second[:, 1].mean()), "minimum_receiver_kl": float(gaps.min()),
            "joint_full_payload_excess": 0.0, "oracle_mix_normalization_max_error": float(second[:, 2].max()),
            "nodes_32_vs_64_max_kl_disagreement": agreement, "per_disclosure_mix_kl": gaps.tolist()}


def normalization_and_likelihood_scale(teacher):
    rng = np.random.default_rng(SEED + 210)
    x, _ = teacher.sample_base(8192, rng)
    y, jac = teacher.direct(x)
    truth = teacher.log_density(y)
    gain = truth - teacher.base_log_density(y)
    radii = np.linalg.norm(y, axis=-1).reshape(len(y), teacher.groups, 2)
    a, _, _ = teacher.centers(radii)
    entropy = -np.log1p(-a**2).sum(axis=-1)
    error = float(abs(gain + jac).max())
    assert error < 1e-10
    assert abs(gain.mean() - entropy.mean()) < 4 * (gain - entropy).std(ddof=1) / math.sqrt(len(y))
    z = (y[:, :, 0] + 1j * y[:, :, 1]).reshape(len(y), teacher.groups, 2)
    alpha, beta = quotient_angles(np.angle(z))
    a, c, kappa = teacher.coefficients(abs(z))
    means = a * np.cos(kappa * circle_increment(beta, c))
    residual = float((np.cos(alpha) - means).mean())
    assert abs(residual) < 0.006
    return {"samples": len(x), "teacher_expected_excess_over_haar_nats": float(entropy.mean()),
            "observed_excess_over_haar_nats": float(gain.mean()), "density_logdet_max_error": error,
            "real_first_moment_residual": residual}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing receiver-likelihood evidence at {OUTPUT}")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    teacher = ReceiverLikelihoodTeacher(4)
    result = {"device": "cpu", "seed": SEED, "transport": forward_inverse_and_density(), "radial_density": radial_normalizer(),
              "certified_linear_pool_gap": analytic_certificate(teacher), "oracle_comparison": oracle_control(teacher),
              "normalized_teacher_checks": normalization_and_likelihood_scale(teacher)}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
