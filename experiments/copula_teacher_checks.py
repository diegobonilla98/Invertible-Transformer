import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from src.evaluators.copula_teacher import (
    COMPANION_BOUND, INNER_RADIUS, ORDER, OUTER_RADIUS, TAU, TRUE_CENTER, apply_teacher, conditional_log_ratio,
)


OUTPUT = Path(__file__).parent / "results" / "copula_teacher_checks.json"
DFLOAT = torch.float64
SEEDS = (91967, 91969, 91997)
TRAINING_COUNT = 16384
HELD_COUNT = 8192
FITTED_CAP = 0.7
TRUE_COMPLEX = complex(*TRUE_CENTER)


def gaussian_nodes(left, right, nodes):
    p, w = np.polynomial.legendre.leggauss(nodes)
    span = 0.5 * (right - left)
    return left + span * (p + 1), w * span


def standard_nodes(bound, nodes):
    x, w = gaussian_nodes(-bound, bound, nodes)
    mass = 2 * ndtr(bound) - 1
    return x, (w / math.sqrt(2 * math.pi)) * np.exp(-x**2 / 2) / mass, mass


def taper(power):
    t = np.clip((power - INNER_RADIUS**2) / (OUTER_RADIUS**2 - INNER_RADIUS**2), 0, 1)
    return (1 - t)**3 * (1 + 3 * t + 6 * t**2)


def radial_factor(power):
    return taper(power) * (power / (TAU**2 + power))**(ORDER // 2)


def complex_factor(real, imaginary):
    power = real**2 + imaginary**2
    return taper(power) * ((real + 1j * imaginary) / np.sqrt(TAU**2 + power))**ORDER


def ratio(z):
    power = z.real**2 + z.imag**2
    return (1 - power) / (1 - 2 * z.real + power)


def circle_relative_kl(a, b):
    return np.log(abs(1 - b.conjugate() * a)**2) - np.log1p(-abs(a)**2) - np.log1p(-abs(b)**2)


def radial_nodes(nodes):
    grids = [gaussian_nodes(left, right, nodes) for left, right in ((0, INNER_RADIUS), (INNER_RADIUS, OUTER_RADIUS))]
    r, weights = (np.concatenate(tuple(k)) for k in zip(*grids, strict=True))
    return radial_factor(r**2), weights * r * np.exp(-r**2 / 2)


def sign_kl(correlation):
    return ((1 + correlation) * np.log1p(correlation) + (1 - correlation) * np.log1p(-correlation)) / 2


def sign_oracle():
    radius, weight = radial_nodes(128)
    amplitude = abs(TRUE_COMPLEX) * radius
    average = float(weight @ amplitude)
    uniform_floor = 4 * average**2 / (9 * math.pi**2)
    central_mass = (2 * ndtr(COMPANION_BOUND) - 1)**2
    harmonic = np.arange(1, 41)
    harmonic_means = (weight[:, None] * amplitude[:, None]**harmonic[None, :]).sum(axis=0)
    phase = 2 * math.pi * np.arange(256) / 256
    angle = np.linspace(0.03, math.pi - 0.03, 501)
    phi = math.pi / 2 + angle[:, None] / 2
    Fourier = -(2 / (3 * math.pi)) * np.exp(-1j * ORDER * phi * harmonic) * np.sin(
        3 * angle[:, None] * harmonic
    ) / harmonic
    correlations = 1 - 2 * angle[:, None] / math.pi + 2 * (
        (Fourier * harmonic_means) @ np.exp(1j * harmonic[:, None] * phase)
    ).real
    rows = sign_kl(correlations).mean(axis=-1)
    assert rows.min() >= uniform_floor
    middle = len(angle) // 2
    positive = correlations[middle] / central_mass
    return {"radial_mean_amplitude": average, "affine_gaussian_exact_kl": float(-weight @ np.log1p(-amplitude**2)),
            "uniform_fixed_linear_product_sign_kl_lower": uniform_floor,
            "inside_guard_base_probability": central_mass,
            "uniform_fixed_orthogonal_guarded_sign_kl_lower": uniform_floor / central_mass,
            "minimum_grid_fixed_linear_sign_kl": float(rows.min()),
            "minimum_grid_angle_radians": float(angle[rows.argmin()]),
            "orthogonal_guarded_sign_kl_oracle": float(central_mass * sign_kl(positive).mean()),
            "maximum_guarded_sign_correlation": float(abs(positive).max())}


def product_oracle(bound, nodes, context_length):
    x, w, mass = standard_nodes(bound, nodes)
    phase = 2 * math.pi * np.arange(context_length) / context_length
    prototype = np.conj(TRUE_COMPLEX) * complex_factor(x[:, None], x[None, :])
    point_weight = w[:, None] * w[None, :]
    ratio_variation, normalization, moment_errors = [], [], []
    second = w @ x**2
    for angle in phase:
        physical_ratio = ratio(prototype * np.exp(-1j * angle))
        pair = physical_ratio * point_weight
        left, right = physical_ratio @ w, physical_ratio.T @ w
        ratio_variation.append(float((pair * np.log(physical_ratio / (left[:, None] * right[None, :]))).sum()))
        normalization.append(abs(pair.sum() - 1))
        moment_errors.append(max(abs(pair.sum(axis=1) @ x), abs(pair.sum(axis=0) @ x),
                                 abs(pair.sum(axis=1) @ (x**2) - second), abs(pair.sum(axis=0) @ (x**2) - second),
                                 abs(x @ pair @ x)))
    return {"mask_radius": bound, "cartesian_nodes_per_axis": nodes, "context_angles": context_length,
            "conditional_product_joint_kl": float(np.mean(ratio_variation) * mass**2),
            "conditional_product_context_min": float(np.min(ratio_variation) * mass**2),
            "conditional_product_context_max": float(np.max(ratio_variation) * mass**2),
            "normalization_error_max": float(max(normalization)), "gaussian_moment_error_max": float(max(moment_errors))}


def draw(count, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, 3, generator=generator, dtype=DFLOAT)


def teacher_checks():
    rng = torch.Generator().manual_seed(92033)
    random = torch.randn(22, 3, generator=rng, dtype=DFLOAT)
    independent = torch.randn(22, 3, generator=rng, dtype=DFLOAT)
    random[0, 1:] = 0
    random[1, 1:] = torch.tensor([INNER_RADIUS, 0], dtype=DFLOAT)
    random[2, 1:] = torch.tensor([OUTER_RADIUS, 0], dtype=DFLOAT)
    random[3, 1:] = torch.tensor([4.0, -3.0], dtype=DFLOAT)
    mapped, ld = apply_teacher(random)
    restored, ild = apply_teacher(mapped, direction=-1)
    inv, logdet = apply_teacher(independent, direction=-1)
    closure, back = apply_teacher(inv)
    selected = torch.cat((random[:6], independent[:4]), dim=0)
    determinants, inverse_determinants, products = [], [], []
    for given in selected:
        after, logd = apply_teacher(given)
        j = torch.autograd.functional.jacobian(lambda v: apply_teacher(v)[0], given)
        _, ilogd = apply_teacher(after, direction=-1)
        ji = torch.autograd.functional.jacobian(lambda v: apply_teacher(v, direction=-1)[0], after)
        determinants.append(float(abs(torch.linalg.slogdet(j).logabsdet - logd)))
        inverse_determinants.append(float(abs(torch.linalg.slogdet(ji).logabsdet - ilogd)))
        products.append(float(abs(ji @ j - torch.eye(3, dtype=DFLOAT)).max()))
    errors = {
        "forward_inverse": float(abs(random - restored).max()), "inverse_forward_independent": float(abs(independent - closure).max()),
        "logdet_closure_max": max(float(abs(ld + ild).max()), float(abs(logdet + back).max())),
        "full_xyz_ad_logdet": max(determinants), "full_xyz_ad_inverse_logdet": max(inverse_determinants),
        "full_xyz_ad_inverse_product": max(products), "standalone_log_density": float(abs(conditional_log_ratio(mapped) + ld).max()),
        "radial_invariance": float(abs(random[:, 1:].norm(dim=-1) - mapped[:, 1:].norm(dim=-1)).max()),
        "outside_guard_identity": float(abs(random[2:4] - mapped[2:4]).max()),
    }
    assert max(errors.values()) < 2e-14 and torch.equal(random[:, 0], mapped[:, 0])
    return errors


def sample_features(states):
    donor, real, imaginary = states.T
    base = complex_factor(real, imaginary) * np.exp(-2j * math.pi * ndtr(donor))
    return np.stack((base.real, base.imag), axis=-1)


def constrained_parameters(coords):
    divisor = math.sqrt(1 + coords @ coords)
    center = FITTED_CAP * coords / divisor
    derivative = (FITTED_CAP / divisor) * (np.eye(2) - (np.outer(coords, coords) / divisor**2))
    return center, derivative


def fit_objective(coords, features):
    center, frame = constrained_parameters(coords)
    radial_power = (features**2).sum(axis=-1)
    power = (center @ center) * radial_power
    denominator = 1 - 2 * (features @ center) + power
    objective = np.log(denominator) - np.log1p(-power)
    covariance = 2 * radial_power[:, None] * center
    derivative = covariance / (1 - power[:, None]) + (covariance - 2 * features) / denominator[:, None]
    return float(objective.mean()), frame.T @ derivative.mean(axis=0)


def guarded_product_held_excess(states, nodes=128):
    cartesian, w, _ = standard_nodes(COMPANION_BOUND, nodes)
    inside = (abs(states[:, 1:]) < COMPANION_BOUND).all(axis=-1)
    scores = np.zeros(len(states))
    for batch in np.array_split(np.flatnonzero(inside), 24):
        x, y = states[batch, 1:].T
        phase = np.conj(TRUE_COMPLEX) * np.exp(-2j * math.pi * ndtr(states[batch, 0]))
        density = ratio(phase * complex_factor(x, y))
        first = ratio(phase[:, None] * complex_factor(x[:, None], cartesian[None, :])) @ w
        second = ratio(phase[:, None] * complex_factor(cartesian[None, :], y[:, None])) @ w
        scores[batch] = np.log(density / (first * second))
    return float(scores.mean()), float(scores.std(ddof=1) / math.sqrt(len(scores)))


def learnability(seed):
    train, _ = apply_teacher(draw(TRAINING_COUNT, seed))
    held, _ = apply_teacher(draw(HELD_COUNT, seed + 100000))
    train_array, held_array = train.numpy(), held.numpy()
    features = sample_features(train_array)
    starting = np.zeros(2)
    check_at = np.array([0.3, -0.5])
    direction = np.array([0.5, 0.4])
    step = 1e-5
    discrete = (fit_objective(check_at + step * direction, features)[0]
                - fit_objective(check_at - step * direction, features)[0]) / (2 * step)
    derivative_error = abs(discrete - fit_objective(check_at, features)[1] @ direction)
    assert derivative_error < 2e-10
    report = minimize(fit_objective, starting, args=(features,), jac=True, method="BFGS",
                      options={"gtol": 1e-8, "maxiter": 60})
    assert report.success
    recovered, _ = constrained_parameters(report.x)
    estimate = complex(*recovered)
    radius, weight = radial_nodes(96)
    trained_kl = float(weight @ circle_relative_kl(TRUE_COMPLEX * radius, estimate * radius))
    latent = conditional_log_ratio(held)
    observed = latent - conditional_log_ratio(held, center=recovered)
    native_gain, gain_se = guarded_product_held_excess(held_array)
    return {"training_seed": seed, "held_seed": seed + 100000, "optimizer_success": bool(report.success),
            "derivative_directional_error": derivative_error, "learned_center": recovered.tolist(),
            "learned_joint_exact_r_integral_kl": trained_kl, "learned_joint_held_gain_error": float(observed.mean()),
            "learned_joint_held_gain_error_se": float(observed.std() / math.sqrt(len(held))),
            "guarded_product_held_excess": native_gain, "guarded_product_held_excess_se": gain_se,
            "affine_gaussian_held_excess": float(latent.mean()),
            "affine_gaussian_held_excess_se": float(latent.std() / math.sqrt(len(held)))}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing copula teacher evidence at {OUTPUT}")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        signs = sign_oracle()
        oracle = [
            product_oracle(bound, nodes, angles) for bound in (COMPANION_BOUND, 8.0)
            for nodes, angles in ((112, 48), (176, 88))
        ]
        results = [learnability(seed) for seed in SEEDS]
    evidence = {"device": "cpu", "teacher_center": TRUE_CENTER, "guarded_inner_cube": COMPANION_BOUND,
                "training_n": TRAINING_COUNT, "held_n": HELD_COUNT, "teacher_fp64": teacher_checks(),
                "sign_separation": signs, "conditional_product_oracles": oracle, "joint_fit_trials": results}
    OUTPUT.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
