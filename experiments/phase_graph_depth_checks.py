import json
import math
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).parent / "results" / "phase_graph_depth_checks.json"
SEED = 64099
PHASE_SAMPLES = 131072
GRID = 64
SEED_GAIN = 0.53
RELAY_GAIN = 0.61


def expand(vertices, matching):
    support = set(vertices)
    for i, j in matching:
        if i in vertices or j in vertices:
            support.update((i, j))
    return support


def support_after(vertices, schedule):
    support = set(vertices)
    for matching in schedule:
        support = expand(support, matching)
    return support


def backward_cone(vertex, schedule):
    return support_after({vertex}, reversed(schedule))


def suffix_terms(schedule, active_stages):
    return [support_after(set(edge), schedule[time + 1:])
            for time in active_stages for edge in schedule[time]]


def center_schedule(distance):
    left = (distance - 1) // 2
    right = left + 1
    schedule = [((left, right),)]
    while left or right < distance:
        edges = []
        if left:
            edges.append((left - 1, left))
            left -= 1
        if right < distance:
            edges.append((right, right + 1))
            right += 1
        schedule.append(tuple(edges))
    return schedule


def random_matching(rng, size):
    order = rng.permutation(size)
    edges = [int(i) for i in order if i < size - 1]
    taken = set()
    matching = []
    for i in edges:
        if i not in taken and i + 1 not in taken and rng.random() < 0.7:
            matching.append((i, i + 1))
            taken.update((i, i + 1))
    return tuple(matching)


def audit_schedules(rng):
    evaluated = 0
    for size in (6, 9, 17, 33):
        for depth in (1, 2, 3, 5, 8):
            for _ in range(12):
                schedule = [random_matching(rng, size) for _ in range(depth)]
                cones = [backward_cone(vertex, schedule) for vertex in range(size)]
                for i, cone in enumerate(cones):
                    for j in range(i + 2 * depth, size):
                        assert not cone & cones[j]
                        evaluated += 1
                assert all(len(support) <= 2**depth and max(support) - min(support) <= 2 * depth - 1
                           for support in suffix_terms(schedule, range(depth)))
    sharp = []
    for distance in range(1, 49):
        schedule = center_schedule(distance)
        depth = len(schedule)
        assert depth == distance // 2 + 1
        assert not backward_cone(0, schedule[:-1]) & backward_cone(distance, schedule[:-1])
        common = backward_cone(0, schedule) & backward_cone(distance, schedule)
        assert common
        sharp.append({"distance": distance, "earliest_depth": depth, "shared_ancestors": sorted(common)})
    schedule = [((1, 2),), ((0, 1), (2, 3))]
    assert backward_cone(0, schedule) & backward_cone(3, schedule)
    phase_factors = suffix_terms(schedule, [1])
    assert not any({0, 3} <= support for support in phase_factors)
    return {"disjoint_cones_checked": evaluated, "sharp_depth": sharp,
            "late_volume_factors": [sorted(support) for support in phase_factors]}


def relative_edge(first, second, gain):
    offset = 1 + gain * first.conj() * second
    factor = offset / abs(offset)
    return first * factor, second * factor.conj()


def audit_propagation(rng):
    grid = np.exp(2j * np.pi * np.arange(16384) / 16384)
    moment = np.mean((grid + RELAY_GAIN) / abs(1 + RELAY_GAIN * grid))
    assert abs(moment.imag) < 1e-14 and 0 < moment.real < 2 / math.pi
    carrier = np.exp(1j * np.linspace(-np.pi, np.pi, 17))[:, None]
    _, recipient_right = relative_edge(carrier, grid[None, :], RELAY_GAIN)
    recipient_left, _ = relative_edge(grid[None, :], carrier, RELAY_GAIN)
    expected = moment.real * carrier[:, 0]
    right_error = float(np.max(abs(recipient_right.mean(1) - expected)))
    left_error = float(np.max(abs(recipient_left.mean(1) - expected)))
    assert max(right_error, left_error) < 1e-13
    rows = []
    for distance in range(1, 7):
        schedule = center_schedule(distance)
        state = np.exp(2j * np.pi * rng.random((PHASE_SAMPLES, distance + 1)))
        for layer, matching in enumerate(schedule):
            gain = RELAY_GAIN if layer else SEED_GAIN
            for i, j in matching:
                state[:, i], state[:, j] = relative_edge(state[:, i], state[:, j], gain)
        values = (state[:, 0] * state[:, -1].conj()).real
        observed = values.mean()
        predicted = SEED_GAIN * moment.real ** (distance - 1)
        standard_error = values.std(ddof=1) / math.sqrt(PHASE_SAMPLES)
        assert abs(observed - predicted) < 5 * standard_error
        rows.append({"distance": distance, "depth": len(schedule), "predicted_relative_moment": predicted,
                     "observed_relative_moment": observed, "sample_standard_error": standard_error})
    return {"relay_gain": RELAY_GAIN, "relay_conditional_multiplier": float(moment.real),
            "right_relay_quadrature_error": right_error, "left_relay_quadrature_error": left_error,
            "samples_per_distance": PHASE_SAMPLES, "cases": rows}


def wrapped(phase, parameter):
    return (1 - abs(parameter)**2) / abs(1 - parameter.conjugate() * phase)**2


def audit_population():
    unit = np.exp(2j * np.pi * (np.arange(GRID) + 0.19) / GRID)
    first, second, third = unit[:, None, None], unit[None, :, None], unit[None, None, :]
    parameter = 0.47 + 0.24j
    target = wrapped(first * second.conj() * third, parameter)
    floor = -math.log1p(-abs(parameter)**2)
    assert abs(target.mean() - 1) < 1e-13
    assert all(float(np.max(abs(target.mean(axis=dim) - 1))) < 1e-13 for dim in range(3))
    rows = []
    for candidate in (1, wrapped(first * second.conj(), 0.39) * wrapped(third, 0.28),
                      wrapped(first * second.conj(), 0.33) * wrapped(second * third, -0.41j)):
        if not isinstance(candidate, int):
            assert abs(candidate.mean() - 1) < 1e-13
        model_penalty = float(-np.log(candidate).mean())
        target_kl = float((target * (np.log(target) - np.log(candidate))).mean())
        assert abs(target_kl - floor - model_penalty) < 1e-12
        rows.append({"target_kl": target_kl, "analytic_floor": floor, "haar_to_model_kl": model_penalty,
                     "decomposition_error": abs(target_kl - floor - model_penalty)})
    return {"dimension": 3, "points_per_phase": GRID, "rows": rows}


def main():
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "numpy": np.__version__, "schedules": audit_schedules(rng),
              "propagation": audit_propagation(rng), "population": audit_population()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
