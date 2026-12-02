import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from src.evaluators.phase_graph_teacher import PhaseGraphTeacher


OUTPUT = Path(__file__).parent / "results" / "phase_graph_teacher_checks.json"
SEED = 77631
TEACHER_ANGLE = 0.63
LENGTHS = (8, 16, 64)
COUNT = 16384


def scalar_reference(teacher, state, direction):
    values = state[..., 0] + 1j * state[..., 1]
    result = values.copy()
    energy = abs(values)**2 / (1 + abs(values)**2)
    score = np.tanh(teacher.score_gain * (energy.mean(axis=-1) - teacher.score_center))
    phase_ld = np.zeros_like(score)
    for i, j in teacher.pair_indices(values.shape[-1]).tolist():
        guard = 16 * energy[..., i] * (1 - energy[..., i]) * energy[..., j] * (1 - energy[..., j])
        b = teacher.strength * guard * score * np.exp(1j * teacher.angle)
        phase = np.angle(values[..., i]) - np.angle(values[..., j])
        term = 1 + direction * np.conj(b) * np.exp(2j * phase)
        offset = -np.angle(term) / 2
        result[..., i] = values[..., i] * np.exp(1j * offset)
        result[..., j] = values[..., j] * np.exp(-1j * offset)
        phase_ld += np.log1p(-abs(b)**2) - 2 * np.log(abs(term))
    return np.stack((result.real, result.imag), axis=-1), phase_ld


def scalar_gaussian_base(teacher, inputs):
    count = inputs.shape[-2]
    energy = np.square(inputs).sum(axis=(-2, -1))
    first, second = (-energy / (2 * scale**2) - count * np.log(2 * np.pi * scale**2) for scale in teacher.scales)
    return np.logaddexp(first, second) - np.log(2)


def jacobian(transform, state):
    raw = torch.autograd.functional.jacobian(lambda source: transform(source)[0], state, vectorize=True)
    return raw.reshape(state.numel(), state.numel())


def audit_jacobian(teacher, x, independent_y):
    y, logdet = teacher.forward(x)
    recovered, inverse_logdet = teacher.inverse(y)
    independent_x, backward_logdet = teacher.inverse(independent_y)
    recovered_y, independent_forward_logdet = teacher.forward(independent_x)
    jf = jacobian(teacher.forward, x)
    ji = jacobian(teacher.inverse, y)
    j_independent = jacobian(teacher.inverse, independent_y)
    det_f, det_i, det_ext = (torch.linalg.slogdet(matrix) for matrix in (jf, ji, j_independent))
    assert det_f.sign == det_i.sign == det_ext.sign == 1
    result = {
        "forward_inverse_max_absolute": float((recovered - x).abs().max()),
        "independent_inverse_forward_max_absolute": float((recovered_y - independent_y).abs().max()),
        "forward_logdet_error": float((logdet - det_f.logabsdet).abs()),
        "inverse_logdet_error": float((inverse_logdet - det_i.logabsdet).abs()),
        "independent_inverse_logdet_error": float((backward_logdet - det_ext.logabsdet).abs()),
        "logdet_closure": float(max((logdet + inverse_logdet).abs(), (backward_logdet + independent_forward_logdet).abs())),
        "ambient_jacobian_product_error": float((ji @ jf - torch.eye(x.numel(), dtype=x.dtype)).abs().max()),
    }
    assert max(result.values()) < 2e-12
    result["minimum_singular_value"] = float(torch.linalg.svdvals(jf).min())
    result["maximum_singular_value"] = float(torch.linalg.svdvals(jf).max())
    return result


def audit_reference(teacher):
    x = teacher.sample_base(72, 16, SEED + 3)
    y = teacher.sample_base(72, 16, SEED + 4)
    rows = {}
    for direction, state, transform in ((1, x, teacher.forward), (-1, y, teacher.inverse)):
        expected, expected_ld = scalar_reference(teacher, state.numpy(), direction)
        measured, ld = transform(state)
        rows[str(direction)] = {"state_error": float(np.max(np.abs(expected - measured.numpy()))),
                                "logdet_error": float(np.max(np.abs(expected_ld - ld.numpy())))}
        assert max(rows[str(direction)].values()) < 2e-12
    x_prime, inverse_ld = teacher.inverse(y)
    full = teacher.log_prob(y).numpy()
    reference = scalar_gaussian_base(teacher, x_prime.numpy()) + inverse_ld.numpy()
    rows["full_density_error"] = float(np.max(np.abs(full - reference)))
    rows["direct_phase_density_error"] = float((teacher.phase_log_prob(y) - inverse_ld).abs().max())
    assert rows["full_density_error"] < 2e-12 and rows["direct_phase_density_error"] < 2e-12
    return rows


def conditional_moments(teacher, radii, points=512, rotation_points=11):
    delta = (torch.arange(points, dtype=radii.dtype) + .21) * (2 * math.pi / points)
    rotation = (torch.arange(rotation_points, dtype=radii.dtype) + .17) * (2 * math.pi / rotation_points)
    delta, rotation = torch.meshgrid(delta, rotation, indexing="ij")
    left = delta + rotation
    right = rotation
    indices = teacher.pair_indices(radii.numel())
    angle = left.new_zeros((*left.shape, radii.numel()))
    angle[..., indices[:, 0]] = left[..., None]
    angle[..., indices[:, 1]] = right[..., None]
    x = radii[None, None, :, None] * torch.stack((angle.cos(), angle.sin()), dim=-1)
    mapped, _ = teacher.forward(x)
    unit = torch.complex(mapped[..., 0], mapped[..., 1]) / radii
    relative = unit[..., indices[:, 0]] * unit[..., indices[:, 1]].conj()
    target_moment = teacher.amplitudes(x)[0, 0, :]
    phase_moments = [float(unit.pow(k).mean(dim=(0, 1)).abs().max()) for k in (1, 2, 3, 4)]
    relative_residual = float((relative.square().mean(dim=(0, 1)) - target_moment).abs().max())
    assert max(phase_moments) < 2e-12 and relative_residual < 2e-12
    return {"radius_scale_count": int(radii.numel()), "score": float(teacher.regime_score(x)[0, 0]),
            "max_single_plane_moments": phase_moments, "relative_second_moment_error": relative_residual}


def audit_static_kl(teacher, radii, points=8192):
    state = torch.stack((radii, torch.zeros_like(radii)), dim=-1)
    target = teacher.amplitudes(state).numpy()
    coefficient = (-0.19 + .28j)
    energy = radii.numpy() ** 2 / (1 + radii.numpy() ** 2)
    guard = 4 * energy * (1 - energy)
    pairs = teacher.pair_indices(len(radii)).numpy()
    reference = coefficient * guard[pairs[:, 0]] * guard[pairs[:, 1]]
    phi = np.exp(4j * np.pi * (np.arange(points) + .19) / points)[:, None]
    p = (1 - abs(target)**2) / abs(1 - phi * target.conj())**2
    q = (1 - abs(reference)**2) / abs(1 - phi * reference.conj())**2
    quadrature = float((p * (np.log(p) - np.log(q))).mean(axis=0).sum())
    formula = float(teacher.analytic_static_kl(state, coefficient))
    assert abs(formula - quadrature) < 2e-12
    uniform = float(teacher.analytic_static_kl(state))
    assert abs(uniform - float(teacher.analytic_product_kl(state))) < 2e-12
    return {"quadrature": quadrature, "formula": formula, "product": uniform,
            "scores": float(teacher.regime_score(state))}


def no_context_pair_floor(teacher, tokens, count, seed):
    random = np.random.default_rng(seed)
    scales = np.asarray(teacher.scales)
    modes = random.integers(0, 2, size=count)
    local = scales[modes, None] * random.rayleigh(size=(count, 2))
    t_local = local**2 / (1 + local**2)
    guard = 16 * np.prod(t_local * (1 - t_local), axis=-1)
    logits = -((local**2).sum(axis=-1)[:, None] / (2 * scales**2)) - 4 * np.log(scales)
    posterior = np.exp(logits[:, 1] - np.logaddexp(logits[:, 0], logits[:, 1]))
    alternate_modes = (random.random((2, count)) < posterior).astype(np.int64)
    remote = scales[alternate_modes, None] * random.rayleigh(size=(2, count, tokens - 2))
    t_remote_sum = (remote**2 / (1 + remote**2)).sum(axis=-1)
    statistic = (t_local.sum(axis=-1) + t_remote_sum) / tokens
    coefficient = teacher.strength * guard * np.tanh(teacher.score_gain * (statistic - teacher.score_center))
    values = (coefficient[0] - coefficient[1])**2 / 8
    return {"product_pair_local_radius_floor_nats_per_plane": float(values.mean()),
            "monte_carlo_standard_error": float(values.std(ddof=1) / math.sqrt(count)), "duplicate_radius_completions": count}


def audit_population(teacher, tokens):
    y = teacher.sample(COUNT, tokens, SEED + 302 + tokens)
    score = teacher.regime_score(y)
    observed = teacher.phase_log_prob(y) / tokens
    direct_expectation = teacher.analytic_product_kl(y) / tokens
    discrepancy = observed - direct_expectation
    standard_error = float(discrepancy.std() / math.sqrt(COUNT))
    assert abs(float(discrepancy.mean())) < 5 * standard_error
    axis = np.exp(1j * teacher.angle)

    def static_loss(coefficient):
        return float(teacher.analytic_static_kl(y, coefficient * axis).mean()) / tokens

    grid = np.linspace(-0.9, 0.9, 37)
    losses = [static_loss(coefficient) for coefficient in grid]
    index = int(np.argmin(losses))
    assert 0 < index < len(grid) - 1
    optimum = minimize_scalar(static_loss, method="bounded", bounds=(grid[index - 1], grid[index + 1]))
    assert optimum.success
    return {"tokens": tokens, "samples": COUNT, "observed_truth_gain_nats_per_plane": float(observed.mean()),
            "product_floor_nats_per_plane": float(direct_expectation.mean()), "observed_minus_expected_se": standard_error,
            "negative_score_fraction": float((score < 0).double().mean()),
            "best_scanned_static_coefficient": float(optimum.x), "best_scanned_static_gap_nats_per_plane": float(optimum.fun),
            "local_radius_only_pair_bound": no_context_pair_floor(teacher, tokens, 2 * COUNT, SEED + 654 + tokens)}


def main():
    torch.set_num_threads(2)
    teacher = PhaseGraphTeacher(angle=TEACHER_ANGLE)
    x = teacher.sample_base(1, 8, SEED)[0]
    y = teacher.sample_base(1, 8, SEED + 1)[0]
    special = x.clone()
    special[0] = 0
    special[4] = torch.tensor([1e160, -1e160], dtype=torch.float64)
    special[5] = torch.tensor([1e-160, 1e-160], dtype=torch.float64)
    radii = torch.linspace(0.35, 0.55, 8, dtype=torch.float64)
    result = {"seed": SEED, "device": "cpu", "dtype": "float64", "torch": str(torch.__version__),
              "teacher": {"angle": TEACHER_ANGLE, "stride": teacher.stride, "strength": teacher.strength},
              "jacobians": {"normal": audit_jacobian(teacher, x, y), "zeros_and_extremes": audit_jacobian(teacher, special, y)},
              "scalar_reference": audit_reference(teacher),
              "conditional_moments": [conditional_moments(teacher, radii), conditional_moments(teacher, 3 * radii)],
              "static_kl": [audit_static_kl(teacher, radii), audit_static_kl(teacher, 3 * radii)],
              "population": [audit_population(teacher, tokens) for tokens in LENGTHS]}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
