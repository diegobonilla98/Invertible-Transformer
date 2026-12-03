import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from torch import nn

from src.evaluators.mixed_harmonic_teacher import AXIS, INNER_RADIUS, MAGNITUDE, OUTER_RADIUS, TAU, angular_features, apply_angular_map, apply_teacher, radial_taper, receiver_planes, teacher_center, teacher_log_ratio


OUTPUT = Path(__file__).parent / "results" / "mixed_harmonic_teacher_checks.json"
SEEDS = (152891, 152923, 152947)
FAMILIES = ("mixed", "opposing", "separate")
TRAINING_COUNT = 16384
HELD_COUNT = 12288
EPOCHS = 13
BATCH = 256
WIDTH = 16
CAP = 0.79
LEARNING_RATE = 0.004


class RawDonorCenter(nn.Module):
    def __init__(self, family):
        super().__init__()
        self.heads = 2 if family == "separate" else 1
        self.input = nn.Linear(1, WIDTH)
        self.hidden = nn.Linear(WIDTH, WIDTH)
        self.output = nn.Linear(WIDTH, 2 * self.heads)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, donor):
        hidden = self.hidden(self.input(donor[..., None]).tanh()).tanh()
        raw = self.output(hidden).unflatten(-1, (self.heads, 2))
        return CAP * raw * (1 + raw.square().sum(dim=-1, keepdim=True)).rsqrt()


def draw(count, seed):
    return torch.randn(count, 5, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


def model_log_ratio(center, features):
    power = center.square().sum(dim=-1) * features.square().sum(dim=-1)
    cross = (center * features).sum(dim=-1)
    return (torch.log1p(-power) - torch.log1p(power - 2 * cross)).sum(dim=-1)


def energy_quadrature(resolution):
    node, weight = np.polynomial.legendre.leggauss(resolution)
    fraction = (1 + node) / 2
    all_mixed, all_separate, all_weight = [], [], []
    for left, right in ((0, INNER_RADIUS**2), (INNER_RADIUS**2, OUTER_RADIUS**2)):
        total = (right + left + (right - left) * node) / 2
        powers = total[:, None, None] * np.stack((fraction, 1 - fraction), axis=-1)[None]
        soft = powers / (TAU**2 + powers)
        t = np.clip((total - INNER_RADIUS**2) / (OUTER_RADIUS**2 - INNER_RADIUS**2), 0, 1)
        taper = (1 - t)**3 * (1 + 3 * t + 6 * t**2)
        all_mixed.append(taper[:, None] * soft.prod(axis=-1))
        all_separate.append(taper[:, None, None] * soft)
        density = total * np.exp(-total / 2) / 4
        all_weight.append((right - left) * weight[:, None] * weight[None, :] * density[:, None] / 4)
    return tuple(np.concatenate(values) for values in (all_mixed, all_separate, all_weight))


def population_kl(model, family, donor_resolution, energy_resolution):
    donor, probability = np.polynomial.hermite.hermgauss(donor_resolution)
    donor *= math.sqrt(2)
    probability /= math.sqrt(math.pi)
    mixed, separate, weight = energy_quadrature(energy_resolution)
    center = model(torch.from_numpy(donor)).detach().numpy()
    estimated = center[..., 0] + 1j * center[..., 1]
    target = MAGNITUDE * np.exp(1j * (AXIS + 2 * math.pi * ndtr(donor)))
    a = target[:, None, None] * mixed
    target_factor = 1 - np.abs(a)**2
    if family == "mixed":
        b = estimated[:, :1, None] * mixed
        model_factor = 1 - np.abs(b)**2
        divergence = np.log1p(np.abs(a - b)**2 / (target_factor * model_factor))
    elif family == "opposing":
        b = estimated[:, :1, None] * mixed
        divergence = -np.log(target_factor) - np.log1p(-np.abs(b)**2)
    else:
        b = estimated[:, None, None, :] * separate
        divergence = -np.log(target_factor) - np.log1p(-np.abs(b)**2).sum(axis=-1)
    return float((probability[:, None, None] * weight * divergence).sum())


def mean_se(vector):
    return float(vector.mean()), float(vector.std() / math.sqrt(vector.numel()))


def fit(train, held, seed, family):
    torch.manual_seed(seed + 50000)
    model = RawDonorCenter(family)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train = train.float()
    features = torch.view_as_real(angular_features(train, family).resolve_conj())
    generator = torch.Generator().manual_seed(seed + 200000)
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 3:
            optimizer.param_groups[0]["lr"] *= 0.4
        for index in torch.randperm(len(train), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = -model_log_ratio(model(train[index, 0]), features[index]).mean()
            loss.backward()
            optimizer.step()
    model = model.double().eval()
    feature = torch.view_as_real(angular_features(held, family).resolve_conj())
    truth = teacher_log_ratio(held)
    with torch.no_grad():
        center = model(held[..., 0])
        fitted = model_log_ratio(center, feature)
        center_complex = torch.view_as_complex(center)
        base, inverse_logdet = apply_angular_map(held, center_complex, family, inverse=True)
        recovered, forward_logdet = apply_angular_map(base, center_complex, family)
        gap, gap_se = mean_se(truth - fitted)
        first = population_kl(model, family, 64, 40)
        refined = population_kl(model, family, 128, 72)
    result = {"family": family, "parameters": sum(p.numel() for p in model.parameters()),
              "held_excess_nats": gap, "held_excess_nats_se": gap_se,
              "population_excess_nats_quadrature": refined, "quadrature_disagreement_nats": abs(first - refined),
              "held_inverse_minus_likelihood_max": float((inverse_logdet - fitted).abs().max()),
              "held_fitted_state_closure_max": float((recovered - held).abs().max()),
              "held_fitted_logdet_closure_max": float((forward_logdet + inverse_logdet).abs().max())}
    if family == "mixed":
        true_center = teacher_center(held[..., 0])
        result["held_center_rmse"] = float((center_complex[..., 0] - true_center).abs().square().mean().sqrt())
    assert result["held_inverse_minus_likelihood_max"] < 2e-13
    assert result["held_fitted_state_closure_max"] < 2e-13
    assert result["held_fitted_logdet_closure_max"] < 2e-13
    return result


def trial(seed):
    train = apply_teacher(draw(TRAINING_COUNT, seed))[0]
    held = apply_teacher(draw(HELD_COUNT, seed + 100000))[0]
    oracle_gap, oracle_se = mean_se(teacher_log_ratio(held))
    return {"seed": seed, "held_seed": seed + 100000, "haar_held_excess_nats": oracle_gap,
            "haar_held_excess_nats_se": oracle_se, "models": [fit(train, held, seed, f) for f in FAMILIES]}


def closure_audit():
    sample = draw(20, 76191)
    special = torch.tensor([[0.7, 0, 0, 0, 0], [1.4, 0, 0, 1.8, 0.2], [-0.5, 1.4, 0, 0, 0],
                            [0.2, 1e-120, -1e-120, 0.7, 0.8], [0.3, 10, 4, 1, 2]], dtype=sample.dtype)
    edges = torch.tensor([[0.83, 0.6 * radius, 0, 0.8 * radius, 0]
                          for radius in (INNER_RADIUS, OUTER_RADIUS)], dtype=sample.dtype)
    sample = torch.cat((sample, special, edges))
    state_errors, determinant_errors, jac_product_errors, density_errors, spectra = [], [], [], [], []
    for inverse in (False, True):
        for state in sample:
            out, logdet = apply_teacher(state, inverse)
            recovered, inverse_logdet = apply_teacher(out, not inverse)
            j1 = torch.func.jacfwd(lambda value: apply_teacher(value, inverse)[0])(state)
            j2 = torch.func.jacfwd(lambda value: apply_teacher(value, not inverse)[0])(out)
            state_errors.append(float((recovered - state).abs().max()))
            determinant_errors.extend((float((torch.linalg.slogdet(j1)[1] - logdet).abs()),
                                       float((logdet + inverse_logdet).abs())))
            jac_product_errors.append(float((j2 @ j1 - torch.eye(5, dtype=state.dtype)).abs().max()))
            density_errors.append(float((teacher_log_ratio(state if inverse else out) +
                                         (-1 if inverse else 1) * logdet).abs()))
            spectrum = torch.linalg.svdvals(j1)
            spectra.append((float(spectrum.min()), float(spectrum.max())))
    true_tail, tail_logdet = apply_teacher(special[-1])
    result = {"transport_points": 2 * len(sample), "max_state_closure": max(state_errors),
              "max_full_logdet_discrepancy_or_closure": max(determinant_errors),
              "max_inverse_jacobian_product_defect": max(jac_product_errors),
              "max_independent_density_disagreement": max(density_errors),
              "minimum_sampled_singular_value": min(pair[0] for pair in spectra),
              "maximum_sampled_singular_value": max(pair[1] for pair in spectra),
              "outside_guard_exact_identity": bool(torch.equal(true_tail, special[-1]) and tail_logdet == 0)}
    assert max(max(state_errors), max(determinant_errors), max(jac_product_errors), max(density_errors)) < 2e-13
    assert result["outside_guard_exact_identity"]
    return result


def angle_calibration():
    grid_size = 192
    theta = torch.arange(grid_size, dtype=torch.float64) * (2 * math.pi / grid_size)
    first, second = torch.meshgrid(theta, theta, indexing="ij")
    angles = torch.stack((first, second), dim=-1)
    unit = torch.complex(angles.cos(), angles.sin())
    character = (unit[..., 0] * unit[..., 1]).square()
    wrong = (unit[..., 0] * unit[..., 1].conj()).square()
    moment_errors, marginal_errors, entropy_errors, quartic_errors = [], [], [], []
    for donor in (-2.0, -0.2, 0.3, 1.4):
        for radii in ((0.7, 1.1), (1.4, 1.4), (0.1, 2.7), (1.7, 2.3), (0.0, 1.8)):
            radial = torch.tensor(radii, dtype=theta.dtype)
            plane = unit * radial
            coords = torch.view_as_real(plane).flatten(-2)
            values = torch.cat((torch.full_like(first[..., None], donor), coords), dim=-1)
            ratio = teacher_log_ratio(values)
            density = ratio.exp()
            powers = radial.square()
            amplitude = teacher_center(torch.tensor(donor, dtype=theta.dtype)) * radial_taper(powers.sum()) * (
                powers / (TAU**2 + powers)).prod()
            marginal_errors.extend(float((density.mean(dim=axis) - 1).abs().max()) for axis in (0, 1))
            moment_errors.extend(float(((density * character.pow(order)).mean() - amplitude.pow(order)).abs())
                                 for order in (1, 2, 3))
            moment_errors.append(float((density * wrong).mean().abs()))
            entropy_errors.append(float(((density * ratio).mean() + torch.log1p(-amplitude.abs().square())).abs()))
            direction = torch.tensor([0.3, -0.6, 0.25, 0.49], dtype=theta.dtype)
            projection_fourth = (coords @ direction).pow(4)
            evaluation = ((density - 1) * projection_fourth).mean()
            t = torch.view_as_complex(direction.reshape(2, 2))
            expected = 0.75 * (t.prod().square().conj() * amplitude).real * powers.prod()
            quartic_errors.append(float((evaluation - expected).abs()))
    maxima = tuple(max(x) for x in (marginal_errors, moment_errors, entropy_errors, quartic_errors))
    assert max(maxima) < 2e-13, maxima
    return dict(zip(("max_conditional_plane_marginal_error", "max_character_moment_error",
                     "max_angular_entropy_error", "max_quartic_projection_error"), maxima))


def oracle_floor(resolution):
    mixed, _, weight = energy_quadrature(resolution)
    amplitude = MAGNITUDE * mixed
    return {"radially_integrated_exact_formula_nats": float((-np.log1p(-amplitude**2) * weight).sum()),
            "radially_integrated_donor_aligned_character_amplitude": float((amplitude * weight).sum())}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing mixed teacher evidence at {OUTPUT}")
    torch.set_num_threads(2)
    oracle = oracle_floor(144)
    oracle["quadrature_disagreement_nats"] = abs(oracle["radially_integrated_exact_formula_nats"] -
                                                  oracle_floor(72)["radially_integrated_exact_formula_nats"])
    data = {"device": "cpu", "dtype_audit": "float64", "dtype_training": "float32",
            "teacher_character": [2, 2], "opposing_character": [2, -2], "separate_harmonic": 2,
            "teacher_magnitude": MAGNITUDE, "softening": TAU, "inner_radius": INNER_RADIUS,
            "outer_radius": OUTER_RADIUS, "width": WIDTH, "epochs": EPOCHS, "batch": BATCH,
            "initial_learning_rate": LEARNING_RATE, "training_count": TRAINING_COUNT, "held_count": HELD_COUNT,
            "haar_product_and_gaussian_population_oracle": oracle, "closure_audit": closure_audit(),
            "angle_calibration": angle_calibration(), "fits": []}
    for seed in SEEDS:
        data["fits"].append(trial(seed))
        print(f"Finished mixed teacher fits for {seed}", flush=True)
    oracle_gap = oracle["radially_integrated_exact_formula_nats"]
    for row in data["fits"]:
        mixed, opposing, separate = row["models"]
        assert mixed["population_excess_nats_quadrature"] < oracle_gap / 10
        assert min(opposing["population_excess_nats_quadrature"],
                   separate["population_excess_nats_quadrature"]) >= oracle_gap - 1e-8
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
