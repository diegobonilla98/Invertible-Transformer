import json
import math
from pathlib import Path

import numpy as np
import torch

from src.candidates.mixed_companion_harmonic import DEFAULT_CHARACTERS, mixed_companion_harmonic_displacement


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "mixed_score_screen_audit.json"
COMPANIONS = 7
DESIGN = 4096
CALIBRATION = 8192
HELD = 8192
AMPLITUDE = 0.55
DELTA = 0.025


def orientations(generator):
    matrices = torch.randn((8, 4, 4), dtype=DTYPE, generator=generator)
    frames, r = torch.linalg.qr(matrices)
    frames = frames * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)
    frames[..., 0] *= torch.linalg.det(frames).unsqueeze(-1)
    frames[0] = torch.eye(4, dtype=DTYPE)
    return frames


def companion_characters(values):
    planes = values.unflatten(-1, (2, 2))
    radius_square = planes.square().sum(dim=-1)
    taper = ((1 - radius_square) / (1 - 0.8**2)).clamp(0, 1)
    guard = (taper.square() * (3 - 2 * taper)).prod(dim=-1)
    unit_real, unit_imag = (planes * (radius_square + .12**2).rsqrt()[..., None]).unbind(-1)
    points = torch.complex(unit_real, unit_imag)
    u, v = points.unbind(-1)
    return guard[..., None] * torch.stack([u.pow(m) * v.pow(n) for m, n in DEFAULT_CHARACTERS], dim=-1)


def sample(count, generator, true_frame, *, with_signal):
    context = torch.randint(0, 2, (count,), generator=generator)
    state = torch.randn((count, COMPANIONS, 4), dtype=DTYPE, generator=generator) * .43
    if with_signal:
        coefficients = torch.tensor([[2.1, -0.75, -1.6, 1.8], [-1.4, 1.55, 1.9, -1.1]], dtype=DTYPE)
        raw = coefficients[context, None, :].expand(-1, COMPANIONS, -1)
        gate = torch.ones_like(state[..., 0])
        delta, _ = mixed_companion_harmonic_displacement(state, raw, gate, 1)
        state = state + delta
    return state @ true_frame, context


def fit_direction(phase, context):
    means = []
    fisher = []
    for level in (0, 1):
        subset = phase[context == level]
        means.append(2 * subset.mean(dim=(0, 1)))
        fisher.append(2 * subset.abs().square().mean(dim=(0, 1)))
    scores = torch.stack(means)
    information = torch.stack(fisher)
    damping = .0005
    direction = scores / (information + damping)
    cap = direction.abs().sum(dim=-1).max()
    direction = direction * (AMPLITUDE / cap.clamp_min(torch.finfo(DTYPE).tiny))
    merit = .25 * (scores.abs().square() / (information + damping)).sum()
    return direction, float(merit), scores, information


def ratio(contrast, step):
    adjusted = step * contrast
    amplitude_square = adjusted.abs().square()
    return torch.log1p(-amplitude_square) - torch.log1p(-2 * adjusted.real + amplitude_square)


def remainder(cap):
    return 2 * cap**3 / (3 * (1 - cap)) + .5 * cap**4 / (1 - cap**2)


def empirical_radius(samples, width):
    log_factor = math.log(4 / DELTA)
    sample_count = len(samples)
    variance = float(samples.var(unbiased=True))
    return math.sqrt(2 * variance * log_factor / sample_count) + 7 * width * log_factor / (3 * (sample_count - 1))


def cluster_stack(phase, context, direction):
    return (direction[context, None, :].conj() * phase).sum(dim=-1)


def family_screen(frames, design, calendar, held, shifted=None):
    source, design_context = design
    results = []
    for frame in frames:
        phase = companion_characters(source @ frame.mT)
        results.append(fit_direction(phase, design_context))
    chosen = max(range(len(frames)), key=lambda index: results[index][1])
    direction, merit, _, information = results[chosen]
    metrics = {}
    for label, (state, context) in (("design", design), ("calibration", calendar), ("held", held)):
        phase = companion_characters(state @ frames[chosen].mT)
        metrics[label] = cluster_stack(phase, context, direction)
    calibration = metrics["calibration"]
    cluster_score = 2 * calibration.real.mean(dim=-1)
    cluster_curvature = 2 * calibration.imag.square().mean(dim=-1)
    radius = math.sqrt(math.log(2 / DELTA) / (2 * len(calibration)))
    score_mean = float(cluster_score.mean())
    curvature_mean = float(cluster_curvature.mean())
    lower_score = score_mean - empirical_radius(cluster_score, 4 * AMPLITUDE)
    upper_curvature = curvature_mean + empirical_radius(cluster_curvature, 2 * AMPLITUDE**2)
    proposals = torch.linspace(0, .75, 181, dtype=DTYPE)
    bounds = proposals * lower_score - proposals.square() * upper_curvature - remainder(proposals * AMPLITUDE)
    winner = int(bounds.argmax())
    step = float(proposals[winner])
    protected_predictor = lambda z: ratio(z, step).mean(dim=-1)
    held_observed = protected_predictor(metrics["held"])
    result = {"selected_fixed_rotation": chosen, "selection_training_fisher_merit": merit,
              "candidate_merits": [result[1] for result in results],
              "design_mean_score": float(2 * metrics["design"].real.mean()),
              "calibration_mean_score": score_mean, "calibration_score_lower": lower_score,
              "calibration_hoeffding_score_lower": score_mean - 4 * AMPLITUDE * radius,
              "calibration_quadratic_penalty": curvature_mean,
              "calibration_penalty_upper": upper_curvature,
              "calibration_hoeffding_penalty_upper": curvature_mean + 2 * AMPLITUDE**2 * radius,
              "calibration_cluster_score_variance": float(cluster_score.var()),
              "mean_conditional_null_fisher_component": float(information.mean()),
              "locked_step": step, "calibration_population_log_gain_lower": float(bounds[winner]),
              "calibration_exact_log_gain": float(protected_predictor(calibration).mean()),
              "held_exact_log_gain": float(held_observed.mean()),
              "held_cluster_standard_error": float(held_observed.std() / math.sqrt(len(held_observed)))}
    center = step * direction / (.5 * .74)
    desired = center / (1 - center.abs().square()).sqrt()
    components = torch.stack((desired.real, desired.imag), dim=-1)
    assert components.abs().max() < 1
    raw = components.atanh().flatten(-2)
    held_states, held_context = held
    chart = held_states @ frames[chosen].mT
    gate = torch.ones_like(chart[..., 0])
    _, checked = mixed_companion_harmonic_displacement(chart, raw[held_context, None, :], gate, -1)
    replay_error = float((checked - ratio(metrics["held"], step)).abs().max())
    assert replay_error < 2e-14
    hold_margin = 4 * math.atanh(step * AMPLITUDE) * math.sqrt(math.log(1 / DELTA) / (2 * len(held_states)))
    result["held_production_initializer_ratio_max_abs_error"] = replay_error
    result["held_mean_lower_from_calibration_and_held_concentration"] = float(bounds[winner]) - hold_margin
    result["selected_rotation_matrix"] = frames[chosen].tolist()
    result["raw_initializer_by_context"] = raw.tolist()
    if shifted is not None:
        shifted_values, shifted_context = shifted
        phase = companion_characters(shifted_values @ frames[chosen].mT)
        shifted_ratio = protected_predictor(cluster_stack(phase, shifted_context, direction))
        result["shifted_held_log_gain_same_locked_step"] = float(shifted_ratio.mean())
    return result


def endpoint_comparison(generator):
    n = 65536
    group = torch.tensor([.44, .10, .45, -.06], dtype=DTYPE)
    deviation = torch.tensor([.155, .19, .145, .18], dtype=DTYPE)
    samples = group + deviation * torch.randn((n, 4), dtype=DTYPE, generator=generator)
    phase = companion_characters(samples)
    coefficients = (.27 + 0.0j) * torch.ones(2, dtype=phase.dtype)
    contrast = (phase * coefficients.conj()).sum(dim=-1)
    drift = torch.stack((-samples[:, 1], samples[:, 0], -samples[:, 3], samples[:, 2]), dim=-1)
    velocity = -(2 / 7) * contrast.imag[:, None] * drift
    score_logdet_only = 2 * contrast.real
    score_full = score_logdet_only + (velocity * (samples - group) / deviation.square()).sum(dim=-1)
    assert float(score_logdet_only.mean()) > .05
    error_bar = float(score_full.std() / math.sqrt(n))
    assert abs(float(score_full.mean())) < 8 * error_bar
    step = .2
    angle = (-2 / 7) * torch.atan2(-step * contrast.imag, 1 - step * contrast.real)
    a, b, c, d = samples.unbind(dim=-1)
    cosine, sine = angle.cos(), angle.sin()
    inverse = torch.stack((cosine*a - sine*b, sine*a + cosine*b, cosine*c - sine*d, sine*c + cosine*d), dim=-1)
    gaussian_increment = -.5 * (((inverse - group) / deviation).square() -
                                ((samples - group) / deviation).square()).sum(dim=-1)
    angular_gain = ratio(contrast, step)
    true_gain = angular_gain + gaussian_increment
    assert float(angular_gain.mean()) > .01 and float(true_gain.mean()) < -.005
    return {"draws": n, "logdet_only_first_derivative": float(score_logdet_only.mean()),
            "correct_full_likelihood_first_derivative": float(score_full.mean()),
            "full_first_derivative_standard_error": error_bar,
            "trial_step": step, "logdet_only_finite_gain": float(angular_gain.mean()),
            "correct_full_likelihood_finite_gain": float(true_gain.mean())}


def two_channel_detection(generator):
    results = {}
    degrees = torch.tensor(DEFAULT_CHARACTERS)
    for mode in ("interference", "independent"):
        state = torch.randn((93, 4), dtype=DTYPE, generator=generator) * .42
        raw = torch.zeros(4, dtype=DTYPE)
        variation = torch.tensor([.15, -.4, .26, .37], dtype=DTYPE)
        gate = torch.ones_like(state[..., 0])
        softened = companion_characters(state)
        center = .5 * .74 * torch.complex(variation[::2], variation[1::2])
        contrast = (softened * center.conj()).sum(dim=-1)
        measured = torch.func.jvp(lambda parameter: mixed_companion_harmonic_displacement(
            state, parameter, gate, -1, mode=mode)[1], (raw,), (variation,))[1]
        maximum = float((measured - 2 * contrast.real).abs().max())
        assert maximum < 3e-15
        results[mode] = {"independent_zero_score_formula_error": maximum, "characters": degrees.tolist()}
    return results


def alternative_control_capacity():
    variance = .43**2
    internal, weights = np.polynomial.legendre.leggauss(68)
    squared_radius = torch.from_numpy((1 + internal) / 2)
    radial_weights = torch.from_numpy(weights / 2) * (-squared_radius / (2 * variance)).exp() / (2 * variance)
    radius = squared_radius.sqrt()
    taper = ((1 - squared_radius) / (1 - .8**2)).clamp(0, 1)
    guard = taper.square() * (3 - 2 * taper)
    softened = radius / (squared_radius + .12**2).sqrt()
    coefficients = torch.tensor([[2.5, -1.7], [-2.1, 1.3]], dtype=DTYPE).tanh()
    coefficients /= (1 + coefficients.square().sum(dim=-1, keepdim=True)).sqrt()
    centers = .5 * .74 * torch.complex(*coefficients.unbind(-1))
    first_factor = guard * softened.pow(2)
    second_factor = guard * softened.pow(5)
    first = centers[0] * first_factor[:, None] * second_factor[None, :]
    second = centers[1] * (guard * softened.pow(3))[:, None] * (guard * softened.pow(4))[None, :]
    weight = radial_weights[:, None] * radial_weights[None, :]
    c = 1 - first.abs().square() - second.abs().square()
    angular_given_radius = -(weight * (.5 * (c + (c.square() - 4 * (first * second).abs().square()).sqrt())).log()).sum()
    reverse_covariance = centers[0].abs() * (radial_weights * (squared_radius / (2 * variance)) * first_factor).sum()
    reverse_covariance = reverse_covariance * second_factor
    reverse_gaussian_gain = -.5 * (radial_weights * torch.log1p(-reverse_covariance.square())).sum()
    phase = 2 * math.pi * torch.arange(64, dtype=DTYPE) / 64
    q, u = torch.meshgrid(torch.exp(1j * phase), torch.exp(1j * phase), indexing="ij")
    angular_density = torch.full_like(q.real, 1 - float(weight.sum()))
    for amplitudes, mass in zip(torch.stack((first.flatten(), second.flatten()), dim=1).split(64),
                                weight.flatten().split(64), strict=True):
        x = amplitudes[:, 0, None, None].conj() * q + amplitudes[:, 1, None, None].conj() * u
        angular_density += (mass[:, None, None] * (1 - x.abs().square()) / (1 - x).abs().square()).sum(dim=0)
    assert abs(float(angular_density.mean()) - 1) < 3e-13
    angular_marginal = (angular_density * angular_density.log()).mean()
    assert angular_given_radius > angular_marginal > reverse_gaussian_gain > 0
    return {"radial_quadrature_nodes_per_plane": len(radius), "angular_quadrature_nodes_per_character": len(phase),
            "exact_angular_oracle_gain_quadrature": float(angular_given_radius),
            "linear_gaussian_or_uniform_gate_radius_only_gain": 0.0,
            "gaussian_plane1_to_plane2_coupling_gain": 0.0,
            "gaussian_plane2_to_plane1_coupling_gain_quadrature": float(reverse_gaussian_gain),
            "arbitrary_phase_aware_radial_only_gain_upper_quadrature": float(angular_given_radius - angular_marginal),
            "arbitrary_phase_aware_radial_only_residual_floor_quadrature": float(angular_marginal)}


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(41037)
    frames = orientations(generator)
    signal = [sample(n, generator, frames[3], with_signal=True) for n in (DESIGN, CALIBRATION, HELD)]
    null = [sample(n, generator, frames[3], with_signal=False) for n in (DESIGN, CALIBRATION, HELD)]
    fitted = family_screen(frames, *signal, shifted=null[-1])
    null_fitted = family_screen(frames, *null)
    assert fitted["selected_fixed_rotation"] == 3 and fitted["calibration_population_log_gain_lower"] > 0
    assert fitted["held_exact_log_gain"] > 0 and fitted["shifted_held_log_gain_same_locked_step"] < 0
    assert null_fitted["design_mean_score"] > 0 and null_fitted["locked_step"] == 0
    results = {"scope": "synthetic input clusters with a planted frame among fixed training candidates",
               "design_clusters": DESIGN, "calibration_clusters": CALIBRATION, "held_clusters": HELD,
               "companions_per_cluster": COMPANIONS, "directional_alpha_cap": AMPLITUDE,
               "calibration_one_sided_family_error": DELTA,
               "synthetic_positive_control": fitted, "phase_null_control": null_fitted,
               "noncentral_gaussian_endpoint_control": endpoint_comparison(generator),
               "first_order_geometry_comparison": two_channel_detection(generator),
               "exact_guarded_teacher_alternative_controls": alternative_control_capacity()}
    OUTPUT.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
