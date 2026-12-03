import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import i0e, i1e
from torch import nn


OUTPUT = Path(__file__).parent / "results" / "coherent_relative_circula_v1.json"
STRENGTH = np.array([.7, 1.2, 1.7, 2.2])
HEADING = np.array([-1.10, -.25, .80, 1.65])
RADII = np.array([[.75, 1.35], [1., 1.15], [1.25, .90], [1.50, 1.05]])
EDGE_MAGNITUDE = np.array([.24, .34, .41, .47])
SEEDS = (4711, 4721, 4729)
TRAIN, TEST, UPDATES, BATCH = 8192, 8192, 500, 256
GRID = 4096
DENSITY_ARMS = ("marginal", "relative_one", "relative_two")


def angular_step(unit, center, order, direction):
    offset = direction * center * unit.conj().pow(order)
    squared = offset.real.square() + offset.imag.square()
    angle = (2 / order) * torch.atan2(offset.imag, 1 + offset.real)
    logdet = torch.log1p(-squared) - torch.log1p(2 * offset.real + squared)
    return angle, logdet


def relative_step(pair, center, rate, order, direction):
    angle, logdet = angular_step(pair[..., 0] * pair[..., 1].conj(), center, order, direction)
    rotation = torch.stack((angle * rate, -angle * (1 - rate)), dim=-1)
    return pair * torch.polar(torch.ones_like(rotation), rotation), logdet


class AngleModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.logits = nn.Parameter(torch.zeros((len(STRENGTH), 1 if mode in ("relative_one", "triangular") else 2, 2),
                                                dtype=torch.float64))

    def controls(self, labels):
        logits = self.logits[labels]
        return torch.view_as_complex(.74 * logits / (1 + logits.square().sum(-1, keepdim=True)).sqrt())

    def transform(self, pair, labels, rate, direction):
        center = self.controls(labels)
        if self.mode == "marginal":
            angle, logdet = angular_step(pair, center, 1, direction)
            return pair * torch.polar(torch.ones_like(angle), angle), logdet.sum(-1)
        if self.mode != "relative_two":
            return relative_step(pair, center[:, 0], rate, 1, direction)
        orders = (2, 1) if direction == 1 else (1, 2)
        logdet = pair.real.new_zeros(len(pair))
        for order in orders:
            pair, slope = relative_step(pair, center[:, order - 1], rate, order, direction)
            logdet = logdet + slope
        return pair, logdet


def radii_rates(labels):
    radii = torch.from_numpy(RADII)[labels]
    weights = (1 + radii.square()).sqrt()
    return radii, weights[..., 1] / weights.sum(-1)


def input_cases(seed, count, density):
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.arange(count) % len(STRENGTH))
    right = rng.uniform(-np.pi, np.pi, count)
    delta = (rng.vonmises(HEADING[labels], STRENGTH[labels]) if density else
             rng.uniform(-np.pi, np.pi, count))
    pair = np.exp(1j * np.column_stack((right + delta, right)))
    return torch.from_numpy(pair), torch.from_numpy(labels)


def analytic_teacher(pair, labels, direction):
    unit, group = pair.numpy(), labels.numpy()
    radii = RADII[group]
    rate = np.sqrt(1 + radii[:, 1] ** 2) / np.sqrt(1 + radii ** 2).sum(axis=-1)
    relative = unit[:, 0] * unit[:, 1].conj()
    center = EDGE_MAGNITUDE[group] * np.exp(1j * HEADING[group])
    change = 2 * np.angle(1 + direction * center * relative.conj())
    return torch.from_numpy(unit * np.exp(1j * np.column_stack((rate * change, (rate - 1) * change))))


def fit_model(model, seed, pair, labels, rate, radii, target):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.035)
    for _ in range(UPDATES):
        batch = torch.randint(len(pair), (BATCH,), generator=generator)
        if target is None:
            _, ld = model.transform(pair[batch], labels[batch], rate[batch], -1)
            loss = -ld.mean()
        else:
            prediction, _ = model.transform(pair[batch], labels[batch], rate[batch], 1)
            loss = ((prediction - target[batch]).abs().square() * radii[batch].square()).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def output_density(model, pair, labels, rate):
    _, ld = model.transform(pair, labels, rate, -1)
    return ld


def population(model):
    theta = torch.arange(GRID, dtype=torch.float64) * (2 * math.pi / GRID)
    labels = torch.arange(len(STRENGTH)).repeat_interleave(GRID)
    _, rate = radii_rates(labels)
    left = torch.polar(torch.ones_like(theta), theta)
    pair = torch.stack((left, torch.ones_like(left)), dim=-1).repeat(len(STRENGTH), 1)
    log_truth = STRENGTH[:, None] * np.cos(theta.numpy()[None, :] - HEADING[:, None])
    log_truth -= (np.log(i0e(STRENGTH)) + STRENGTH)[:, None]
    truth = np.exp(log_truth)
    if model.mode == "marginal":
        center = model.controls(labels)
        _, ld = angular_step(left.repeat(len(STRENGTH))[:, None], center, 1, -1)
        expected_log_score = ld.reshape(len(STRENGTH), GRID, 2).mean((1, 2)).detach().numpy() * 2
    else:
        log_score = output_density(model, pair, labels, rate).detach().numpy().reshape(len(STRENGTH), GRID)
        expected_log_score = (truth * log_score).mean(axis=-1)
    return (truth * log_truth).mean(axis=-1) - expected_log_score


def closure(model, pair, labels, rate):
    fixed, ld = model.transform(pair, labels, rate, 1)
    recovered, ild = model.transform(fixed, labels, rate, -1)
    decoded, other = model.transform(pair.flip(0), labels, rate, -1)
    reencoded, reverse = model.transform(decoded, labels, rate, 1)
    return {"left": float((recovered - pair).abs().max()), "right": float((reencoded - pair.flip(0)).abs().max()),
            "logdet_closure": max(float((ld + ild).abs().max()), float((other + reverse).abs().max()))}


def conditional_fit(seed):
    train, labels = input_cases(seed, TRAIN, density=True)
    test, test_labels = input_cases(seed + 71113, TEST, density=True)
    radii, rate = radii_rates(labels)
    _, test_rate = radii_rates(test_labels)
    log_truth = torch.from_numpy(STRENGTH)[test_labels] * torch.cos(
        torch.angle(test[:, 0] * test[:, 1].conj()) - torch.from_numpy(HEADING)[test_labels])
    log_truth -= torch.from_numpy(np.log(i0e(STRENGTH)) + STRENGTH)[test_labels]
    result = {}
    for arm in DENSITY_ARMS:
        model = AngleModel(arm)
        fit_model(model, seed + 3013, train, labels, rate, radii, target=None)
        with torch.no_grad():
            excess = log_truth - output_density(model, test, test_labels, test_rate)
            result[arm] = {
                "parameters": model.logits.numel(), "held_excess_per_pair": float(excess.mean()),
                "held_excess_se": float(excess.std() / math.sqrt(TEST)),
                "population_excess_by_context": population(model).tolist(),
                "controls_by_context": torch.view_as_real(model.controls(torch.arange(len(STRENGTH)))).tolist(),
                "closure": closure(model, test[:64], test_labels[:64], test_rate[:64]),
            }
    return result


def supervised_fit(seed):
    train, labels = input_cases(seed + 378, TRAIN, density=False)
    test, test_labels = input_cases(seed + 9331, TEST, density=False)
    independent, independent_labels = input_cases(seed + 3381, TEST, density=False)
    target = analytic_teacher(train, labels, 1)
    target_test = analytic_teacher(test, test_labels, 1)
    inverse_test = analytic_teacher(independent, independent_labels, -1)
    radii, rate = radii_rates(labels)
    test_radii, test_rate = radii_rates(test_labels)
    inverse_radii, inverse_rate = radii_rates(independent_labels)
    scores = {}
    for arm in ("relative_one", "triangular"):
        model = AngleModel(arm)
        train_rate = rate if arm == "relative_one" else torch.ones_like(rate)
        fit_model(model, seed + 181, train, labels, train_rate, radii, target)
        with torch.no_grad():
            values, _ = model.transform(test, test_labels, test_rate if arm == "relative_one" else
                                         torch.ones_like(test_rate), 1)
            latent, _ = model.transform(independent, independent_labels, inverse_rate if arm == "relative_one" else
                                         torch.ones_like(inverse_rate), -1)
            scores[arm] = {
                "parameters": model.logits.numel(),
                "held_forward_nmse": float(((values - target_test).abs().square() * test_radii.square()).sum() /
                                           test_radii.square().sum()),
                "independent_inverse_nmse": float(((latent - inverse_test).abs().square() * inverse_radii.square()).sum() /
                                                  inverse_radii.square().sum()),
            }
    tri_rate = torch.ones_like(test_rate)
    probe = AngleModel("relative_one")
    with torch.no_grad():
        probe.logits.copy_(torch.from_numpy(np.column_stack((np.cos(HEADING), np.sin(HEADING))))[:, None, :])
        balanced = output_density(probe, test, test_labels, test_rate)
        triangular = output_density(probe, test, test_labels, tri_rate)
    return {"models": scores, "same_parameter_density_gap": float((balanced - triangular).abs().max()),
            "forward_nmse_floor_from_preserved_endpoint": float(
                ((test[:, 1] - target_test[:, 1]).abs().square() * test_radii[:, 1].square()).sum() /
                test_radii.square().sum())}


def main():
    torch.set_num_threads(1)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    floor = STRENGTH * i1e(STRENGTH) / i0e(STRENGTH) - np.log(i0e(STRENGTH)) - STRENGTH
    result = {
        "scope": "discrete observed contexts and positive detail radii; angular densities relative to Haar",
        "train": TRAIN, "test": TEST, "updates": UPDATES, "batch": BATCH, "population_grid": GRID,
        "context": {"concentration": STRENGTH.tolist(), "heading": HEADING.tolist(), "radii": RADII.tolist(),
                    "supervised_center_magnitude": EDGE_MAGNITUDE.tolist()},
        "best_possible_product_excess_by_context": floor.tolist(),
        "seeds": {seed: {"density": conditional_fit(seed), "known_map": supervised_fit(seed)} for seed in SEEDS},
    }
    payload = json.dumps(result, indent=2, allow_nan=False)
    OUTPUT.write_text(payload + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
