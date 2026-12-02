import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar

from experiments.stage_e_radial_topology import CONFIG, make_teacher


OUTPUT = Path(__file__).parent / "results" / "radial_topology_moment_checks.json"
QUANTILE = 0.22
THRESHOLD_GRID = 81


def describe(data):
    values = data.double()
    radius_square = values.square().sum(dim=-1)
    phase = torch.complex(values[..., 0], values[..., 1])
    safe_square = torch.where(radius_square > 0, radius_square, 1)
    phase_squared = phase.square() / safe_square
    invariant_energy = radius_square / (1 + radius_square)
    guard = 4 * invariant_energy / (1 + radius_square)
    return invariant_energy.mean(dim=-1), guard, phase_squared


def matching_from_bins(statistic, guard, phase_squared, positive):
    if positive:
        selected = statistic >= statistic.quantile(1 - QUANTILE)
    else:
        selected = statistic <= statistic.quantile(QUANTILE)
    samples = guard[selected] * phase_squared[selected]
    normalized = guard[selected].square()
    effective = (normalized.T @ normalized).sqrt().clamp_min(1e-12)
    weighted_cross = (samples.T @ samples.conj()).abs() / effective
    pairs = [(float(weighted_cross[i, j]), i, j) for i in range(len(weighted_cross)) for j in range(i + 1, len(weighted_cross))]
    available = set(range(len(weighted_cross)))
    matching = []
    for _, i, j in sorted(pairs, key=lambda record: (-record[0], record[1], record[2])):
        if i in available and j in available:
            matching.append((i, j))
            available.difference_update((i, j))
    assert not available
    return tuple(sorted(matching)), weighted_cross


def phase_features(data, matchings):
    statistic, guard, phase_squared = describe(data)
    features = []
    for matching in matchings:
        edge = torch.tensor(matching, dtype=torch.int64)
        i, j = edge[:, 0], edge[:, 1]
        features.append((guard[:, i] * guard[:, j], phase_squared[:, i] * phase_squared[:, j].conj()))
    return statistic, features


def profile_weights(statistic, threshold):
    delta = statistic - threshold
    square = delta.square()
    guard = square / (CONFIG["collar"]**2 + square)
    lower = torch.where(delta <= 0, guard, 0)
    upper = torch.where(delta > 0, guard, 0)
    return lower[:, None], upper[:, None]


def estimate_coefficients(descriptors, threshold):
    statistic, pairs = descriptors
    results = []
    for weight, (guard, phase) in zip(profile_weights(statistic, threshold), pairs):
        scale = guard * weight
        estimate = (scale * phase).sum() / scale.square().sum().clamp_min(1e-12)
        results.append(estimate * (0.97 / estimate.abs().clamp_min(0.97)))
    return tuple(results)


def log_profile(descriptors, threshold, coefficients):
    statistic, pairs = descriptors
    terms = []
    for weight, amplitude, (guard, phase) in zip(profile_weights(statistic, threshold), coefficients, pairs):
        b = amplitude * guard * weight
        numerator = torch.log1p(-b.abs().square())
        denominator = 2 * (1 - b.conj() * phase).abs().log()
        terms.append((numerator - denominator).sum(dim=-1))
    return terms[0] + terms[1]


def identify_threshold(train, selection):
    t = train[0]
    low, high = float(t.quantile(.10)), float(t.quantile(.90))
    grid = np.linspace(low, high, THRESHOLD_GRID)

    def objective(threshold):
        coefficients = estimate_coefficients(train, threshold)
        return -float(log_profile(selection, threshold, coefficients).mean())

    index = min(range(len(grid)), key=lambda index: objective(grid[index]))
    first, last = grid[max(index - 1, 0)], grid[min(index + 1, len(grid) - 1)]
    best = minimize_scalar(objective, bounds=(first, last), method="bounded")
    assert best.success
    return float(best.x), estimate_coefficients(train, best.x)


def report_matchings(teacher, matchings, scores, tokens):
    reports = []
    for inferred, matrix, branch in zip(matchings, scores, teacher.branches):
        actual = set(map(tuple, branch.pair_indices(tokens).tolist()))
        found = set(inferred)
        active = [float(matrix[i, j]) for i, j in actual]
        inactive = [float(matrix[i, j]) for i in range(tokens) for j in range(i + 1, tokens) if (i, j) not in actual]
        reports.append({"true_edges": len(actual), "correct": len(actual & found), "inferred_edges": [list(edge) for edge in inferred],
                        "minimum_true_edge_score": min(active), "maximum_wrong_edge_score": max(inactive)})
    return reports


def tile_matchings(matchings, period, tokens):
    assert tokens % period == 0
    return tuple(tuple((i + offset, j + offset) for offset in range(0, tokens, period) for i, j in branch)
                 for branch in matchings)


def evaluate(teacher, observations, matchings, threshold, coefficients):
    descriptors = phase_features(observations, matchings)
    truth = teacher.route(observations)
    estimate = descriptors[0] > threshold
    phase_gain = log_profile(descriptors, threshold, coefficients)
    exact = teacher.phase_log_prob(observations).double()
    tokens = observations.shape[-2]
    gap = (exact - phase_gain) / tokens
    return {"threshold_route_accuracy": float((truth == estimate).double().mean()), "gap_to_oracle_nats_per_plane": float(gap.mean()),
            "gap_standard_error": float(gap.std() / math.sqrt(len(gap))), "fit_gain_nats_per_plane": float(phase_gain.mean() / tokens),
            "teacher_gain_nats_per_plane": float(exact.mean() / tokens)}


def run_seed(seed):
    teacher = make_teacher(seed)
    period = CONFIG["train_tokens"]
    fit = teacher.sample(CONFIG["train_examples"], period, seed + 4087)
    calibration = teacher.sample(CONFIG["selection_examples"], period, seed + 5077)
    start = time.perf_counter()
    descriptors = describe(fit)
    detected = [matching_from_bins(*descriptors, positive=positive) for positive in (False, True)]
    matchings, scores = zip(*detected)
    threshold, coefficients = identify_threshold(phase_features(fit, matchings), phase_features(calibration, matchings))
    elapsed = time.perf_counter() - start
    selected = report_matchings(teacher, matchings, scores, period)
    assessments = {}
    for tokens in (period, CONFIG["transfer_tokens"]):
        test = teacher.sample(CONFIG["held_examples"], tokens, seed + 7013 + tokens)
        assessments[str(tokens)] = evaluate(teacher, test, tile_matchings(matchings, period, tokens), threshold, coefficients)
    return {"seed": seed, "teacher_levels": list(teacher.levels), "teacher_threshold": teacher.threshold,
            "estimated_threshold": threshold, "fitting_seconds": elapsed,
            "estimated_amplitudes": [[float(item.real), float(item.imag)] for item in coefficients],
            "inferred_matchings": selected, "heldout": assessments}


def main():
    torch.set_num_threads(2)
    rows = [run_seed(seed) for seed in CONFIG["seeds"]]
    result = {"source": "stage_e_radial_topology", "base_train_config": CONFIG, "quantile": QUANTILE, "threshold_grid": THRESHOLD_GRID,
              "device": "cpu", "torch": str(torch.__version__), "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
