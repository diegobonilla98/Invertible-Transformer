import json
import math
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).parent / "results" / "phase_initialization_checks.json"
AMPLITUDES = (0.16, 0.08, 0.04, 0.02, 0.01)


def angular_log_density(theta, layers, amplitude):
    preimage, score = theta.copy(), np.zeros(theta.shape[:-1])
    for i, j, axis in reversed(layers):
        relative = preimage[..., i] - preimage[..., j]
        coefficient = amplitude * np.exp(1j * axis)
        factor = 1 - np.conj(coefficient) * np.exp(1j * relative)
        phase = -np.angle(factor)
        preimage[..., i] += phase
        preimage[..., j] -= phase
        score += np.log1p(-amplitude**2) - 2 * np.log(abs(factor))
    return score


def measure(distance, points):
    grid = (np.arange(points) + 0.173) * (2 * np.pi / points)
    angles = np.stack(np.meshgrid(*([grid] * (distance + 1)), indexing="ij"), axis=-1)
    pairs = [(i, i + 1, 0.3 + i * 0.27) for i in range(distance)]
    layers = pairs + list(reversed(pairs[:-1]))
    target_center = 0.46 * np.exp(0.39j)
    weights = (1 - abs(target_center)**2) / abs(1 - np.conj(target_center) * np.exp(1j * (angles[..., 0] - angles[..., -1])))**2
    weights /= weights.mean()
    rows = []
    for amplitude in AMPLITUDES:
        log_prob = angular_log_density(angles, layers, amplitude)
        signal = float(((weights - 1) * log_prob).mean())
        cost = float(-log_prob.mean())
        rows.append({"amplitude": amplitude, "target_signal": signal, "uniform_kl_cost": cost})
    for previous, item in zip(rows, rows[1:]):
        item["effective_signal_order"] = math.log2(abs(previous["target_signal"] / item["target_signal"]))
        item["effective_uniform_cost_order"] = math.log2(previous["uniform_kl_cost"] / item["uniform_kl_cost"])
    assert abs(rows[-1]["effective_signal_order"] - distance) < 0.15
    assert abs(rows[-1]["effective_uniform_cost_order"] - 2) < 0.15
    empty_slice = [edge for edge in layers if edge[0] != 0]
    removed = float(((weights - 1) * angular_log_density(angles, empty_slice, 0.2)).mean())
    assert abs(removed) < 1e-10
    return {"distance": distance, "nodes_per_angle": points, "removed_edge_signal": removed, "rows": rows}


def main():
    cases = [measure(distance, 24) for distance in (2, 3)]
    audit = {"numpy": np.__version__, "cases": cases}
    OUTPUT.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
