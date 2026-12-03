import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import hyp2f1

from experiments.adaptive_hyperedge_phase_checks import audited_case
from src.candidates.pair_metric_cycle_phase import PairMetricCyclePhase
from src.evaluators.complementary_pair_recovery import RecoveredGivensPairChart, fit_global_givens_angle, givens_chart, recover_complementary_pairs
from src.evaluators.mathematics import directional_check


OUTPUT = Path(__file__).parent / "results" / "complementary_pair_recovery_checks.json"
SEEDS = (6637, 6661, 6673)
LENGTHS = (16, 64, 256, 512)
SAMPLES = (256, 2048, 8192)
CHART_ANGLE = 0.31


class IndependentPairTeacher:
    def __init__(self, planes, seed, noncoincident=False):
        generator = np.random.default_rng(seed)
        self.planes = planes
        self.axes = generator.uniform(-math.pi, math.pi, size=(2, planes // 2))
        self.destination = generator.permutation(planes)
        while noncoincident and self.raw_givens_collision():
            self.destination = generator.permutation(planes)

    def raw_givens_collision(self):
        groups = self.destination.reshape(-1, 2) // 2
        return bool(np.any(groups[:, 0] == groups[:, 1]))

    def sample(self, count, seed, active=True, kurtotic=False):
        generator = np.random.default_rng(seed)
        shape = count, self.planes // 2, 2
        if kurtotic:
            radii = np.where(generator.random(shape) < 0.18, 1.95, 0.55) * np.exp(generator.normal(0, 0.15, shape))
        else:
            radii = np.exp(generator.normal(0, 0.35, shape))
        theta = generator.uniform(-math.pi, math.pi, shape)
        if active:
            theta = self.phase_map(theta, radii)
        phase = np.stack((radii * np.cos(theta), radii * np.sin(theta)), axis=-1).reshape(count, self.planes, 2)
        return torch.from_numpy(phase[:, np.argsort(self.destination), :]).float()

    def phase_map(self, theta, radii):
        plus, minus = np.moveaxis(theta, -1, 0)
        pair_sum = plus + minus
        prior_difference = np.roll(plus - minus, 1, axis=-1)
        energies = radii**2 / (1 + radii**2)
        compact = energies.mean(axis=-1)
        earlier = np.roll(compact, 1, axis=-1)
        magnitude = (radii / np.sqrt(0.17**2 + radii**2)).prod(axis=-1)
        magnitude = magnitude * np.roll(magnitude, 1, axis=-1)
        common_energy = 0.5 * (energies.mean(axis=(-2, -1), keepdims=False) - 0.5)[:, None]
        left_center = (0.32 + 0.04 * (compact - earlier)) * magnitude * np.exp(1j * (self.axes[0] + 0.20 * (compact - earlier)))
        right_center = (0.60 + 0.035 * np.sin(math.pi * (compact - earlier))) * magnitude * np.exp(1j * (self.axes[1] + 0.25 * common_energy))
        first = -2 * np.angle(1 + left_center.conj() * np.exp(1j * (pair_sum + prior_difference)))
        second = -2 * np.angle(1 + right_center.conj() * np.exp(1j * (pair_sum - prior_difference)))
        neighbor = np.roll(first, -1, axis=-1)
        w = (0.21**2 + 0.55 * radii[..., 0]**2 + 0.45 * radii[..., 1]**2)**-1.10
        adjoint = second / (2 * (w + np.roll(w, 1, axis=-1)))
        adjacent = np.roll(adjoint, -1, axis=-1)
        return theta + 0.25 * np.stack((first + neighbor, first - neighbor), axis=-1) + w[..., None] * np.stack(
            (adjoint - adjacent, adjoint + adjacent), axis=-1)


def chart_quality(record, truth):
    ordered = torch.as_tensor(truth).unflatten(-1, (-1, 2))
    expected = ordered.sort(dim=-1).values
    estimated = record["matching"].sort(dim=-1).values
    matched = (expected[:, None] == estimated[None]).all(-1).any(-1)
    if record["layout"] is None:
        exact = False
    else:
        layout = record["layout"].unflatten(-1, (-1, 2))
        exact = any(torch.equal(layout.roll(offset, dims=0), ordered) for offset in range(len(ordered)))
    scores = {key: record[key] for key in ("pair_score_gap", "cycle_score_gap", "lane_score_gap") if key in record}
    return {"pair_recall": float(matched.double().mean()), "exact_directed_signed_layout_up_to_rotation": exact, **scores}


def empirical_radius_recall(states, truth):
    statistic = states.square().sum(dim=-1).log().double()
    correlation = torch.corrcoef(statistic.mT).abs()
    upper = torch.triu_indices(len(truth), len(truth), offset=1)
    selected = correlation[tuple(upper)].topk(len(truth) // 2).indices
    matching = upper[:, selected].mT
    return chart_quality({"matching": matching, "layout": None}, truth)["pair_recall"]


def blinded_recovery():
    rows = []
    for seed, planes in itertools.product(SEEDS, LENGTHS):
        teacher = IndependentPairTeacher(planes, seed + planes)
        for count in SAMPLES:
            states = teacher.sample(count, seed + 10090 + count)
            started = time.perf_counter()
            inferred = recover_complementary_pairs(states)
            elapsed = time.perf_counter() - started
            metrics = chart_quality(inferred, teacher.destination)
            rows.append({"seed": seed, "planes": planes, "calibration_states": count, "fit_seconds": elapsed,
                         "radius_only_pair_recall": empirical_radius_recall(states, teacher.destination), **metrics})
        held = teacher.sample(2048, seed + 50003, active=False)
        null_result = chart_quality(recover_complementary_pairs(held), teacher.destination)
        rows.append({"seed": seed, "planes": planes, "calibration_states": 2048, "haar_null": True, **null_result})
    for row in rows:
        if row["calibration_states"] == max(SAMPLES):
            assert row["exact_directed_signed_layout_up_to_rotation"]
    return rows


def in_lattice(vector):
    plus, minus = vector[:, 0], vector[:, 1]
    if ((plus + minus) % 2).any():
        return False
    x = (plus + minus) // 2
    y = np.roll((plus - minus) // 2, 1)
    return not bool(((x - y) % 2).any())


def lattice_and_integral():
    checked = 0
    for groups in (3, 4, 8):
        for p, q in itertools.combinations(range(2 * groups), 2):
            for first, last in itertools.product((-2, -1, 1, 2), repeat=2):
                vector = np.zeros(2 * groups, dtype=np.int64)
                vector[p], vector[q] = first, last
                expected = p // 2 == q // 2 and abs(first) == abs(last) == 2
                assert in_lattice(vector.reshape(groups, 2)) == expected
                checked += 1
        for a, b in itertools.product(range(groups), repeat=2):
            for sign in (-1, 1):
                vector = np.zeros((groups, 2), dtype=np.int64)
                vector[a] += (1, 1)
                vector[b] += (sign, -sign)
                assert in_lattice(vector) == (a == (b + 1) % groups)
                checked += 1
    theta = 2 * math.pi * np.arange(16384) / 16384
    uniform = np.exp(1j * theta)
    errors = []
    for c, t in itertools.product((0.05, 0.35, 0.7, 0.92), (0.01, 0.3, 1.0, 1.4, 1.99)):
        delta = -2 * np.angle(1 + c * uniform)
        integral = (uniform * np.exp(1j * t * delta)).mean()
        formula = t * c * hyp2f1(1 - t, t, 2, c**2)
        assert formula >= t * c * (1 - c**2) - 2e-15
        errors.append(float(abs(integral - formula)))
    assert max(errors) < 1e-14
    return {"integer_support_tests": checked, "quadrature_identity_max_error": max(errors)}


def learned_givens_chart():
    rows = []
    for seed in SEEDS:
        teacher = IndependentPairTeacher(128, seed + 1093, noncoincident=True)
        pilot = givens_chart(teacher.sample(8192, seed + 5000, kurtotic=True), CHART_ANGLE)
        inferred_angle, moment = fit_global_givens_angle(pilot)
        observations = givens_chart(teacher.sample(6144, seed + 8000, kurtotic=True), CHART_ANGLE)
        raw = chart_quality(recover_complementary_pairs(observations), teacher.destination)
        corrected = recover_complementary_pairs(givens_chart(observations, -inferred_angle))
        recovered = chart_quality(corrected, teacher.destination)
        held = givens_chart(teacher.sample(2048, seed + 12000, kurtotic=True), CHART_ANGLE)
        residual_angle, _ = fit_global_givens_angle(givens_chart(held, -inferred_angle))
        angle_error = float((inferred_angle - CHART_ANGLE).abs())
        assert angle_error < 0.03 and recovered["exact_directed_signed_layout_up_to_rotation"]
        rows.append({"seed": seed, "angle": float(inferred_angle), "angle_error_radians": angle_error,
                     "independent_residual_radians": float(residual_angle), "signed_kurtosis_moment_magnitude": float(moment),
                     "raw_layout": raw, "corrected_layout": recovered})
    teacher = IndependentPairTeacher(8, 66737, noncoincident=True)
    pilot = givens_chart(teacher.sample(8192, 4977, kurtotic=True), CHART_ANGLE)
    angle, _ = fit_global_givens_angle(pilot)
    layout = recover_complementary_pairs(givens_chart(pilot, -angle))["layout"]
    assert layout is not None
    module = RecoveredGivensPairChart(PairMetricCyclePhase(width=4), layout, angle).double()
    with torch.no_grad():
        module.layer.readout.bias.fill_(0.42)
        module.layer.readout.weight.normal_(0, 0.4)
    x, y = (torch.randn(8, 2, dtype=torch.float64) for _ in range(2))
    ambient = audited_case(module, x, y)
    derivatives = [directional_check(module, sample, direction) for sample, direction in ((x, 1), (y, -1))]
    assert max(error for trial in derivatives for error in trial.values()) < 2e-7
    return {"blind_angle_trials": rows, "trainable_chart_ambient": ambient, "input_and_chart_parameter_derivatives": derivatives}


def no_identifiability_witness():
    first = np.array(((0, 1), (4, 5), (2, 3)))
    second = np.array(((0, 2), (4, 5), (1, 3)))

    def active_row(pairs):
        result = np.zeros(6, dtype=np.int64)
        result[pairs[0]] = (1, 1)
        result[pairs[-1]] = (1, -1)
        return result

    a, b = active_row(first), active_row(second)
    assert not np.array_equal(first, second) and np.array_equal(a, b)
    return {"different_partitions": [first.tolist(), second.tolist()], "common_active_frequency": a.tolist(),
            "center": 0.44, "exact_density_equality_from_one_active_row": True}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing pair-discovery evidence at {OUTPUT}")
    torch.manual_seed(64293)
    torch.set_num_threads(2)
    output = {"device": "cpu", "torch": torch.__version__, "known_planes": True, "known_bank_partition": False,
              "layout_trials": blinded_recovery(), "lattice_and_integral": lattice_and_integral(),
              "near_permutation_chart": learned_givens_chart(), "ambiguity_witness": no_identifiability_witness()}
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
