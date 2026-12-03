import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.copula_teacher_checks import complex_factor, radial_nodes, ratio, standard_nodes, taper
from src.evaluators.copula_teacher import COMPANION_BOUND, OUTER_RADIUS, TAU, TRUE_CENTER


OUTPUT = Path(__file__).parent / "results" / "copula_teacher_quadrature.json"
RADIAL_INTERVALS = 1024
CASES = ((112, 48), (176, 88), (224, 120))
COEFFICIENT = complex(*TRUE_CENTER)


def radial_enclosed_average():
    points = np.linspace(0, OUTER_RADIUS, RADIAL_INTERVALS + 1)
    squared = points**2
    mass = np.exp(-0.5 * squared[:-1]) - np.exp(-0.5 * squared[1:])
    increasing = (squared / (TAU**2 + squared))**3
    decreasing = taper(squared)
    lower = abs(COEFFICIENT) * increasing[:-1] * decreasing[1:]
    upper = abs(COEFFICIENT) * increasing[1:] * decreasing[:-1]
    return {
        "radial_intervals": RADIAL_INTERVALS,
        "mean_amplitude_interval": [float(mass @ lower), float(mass @ upper)],
        "affine_excess_interval_nats": [float(-mass @ np.log1p(-lower**2)), float(-mass @ np.log1p(-upper**2))],
        "uniform_fixed_linear_kl_floor_from_lower_radial_sum": float(4 * (mass @ lower)**2 / (9 * math.pi**2)),
    }


def oracle_on_exact_tails(nodes, contexts):
    x, w, mass = standard_nodes(COMPANION_BOUND, nodes)
    radius, p = radial_nodes(128)
    exact_excess = -float(p @ np.log1p(-(abs(COEFFICIENT) * radius)**2))
    phase = 2 * math.pi * np.arange(contexts) / contexts
    proto = np.conj(COEFFICIENT) * complex_factor(x[:, None], x[None, :])
    direct, guarded, full, flaws = [], [], [], []
    for angle in phase:
        physical_ratio = ratio(proto * np.exp(-1j * angle))
        first, second = physical_ratio @ w, physical_ratio.T @ w
        exact_outside_first = 1 - mass + mass * first
        exact_outside_second = 1 - mass + mass * second
        marginal_gain_inside = w @ (first * np.log(first) + second * np.log(second))
        marginal_gain_full = w @ (exact_outside_first * np.log(exact_outside_first)
                                  + exact_outside_second * np.log(exact_outside_second))
        base = w[:, None] * w[None, :]
        direct.append(float(mass**2 * (base * physical_ratio * np.log(
            physical_ratio / (first[:, None] * second[None, :])
        )).sum()))
        guarded.append(exact_excess - mass**2 * marginal_gain_inside)
        full.append(exact_excess - mass * marginal_gain_full)
        flaws.append(abs(w @ first - 1))
    return {"nodes": nodes, "context_angles": contexts,
            "axis_aligned_full_product_oracle_nats": float(np.mean(full)),
            "axis_aligned_guarded_product_oracle_nats": float(np.mean(guarded)),
            "guarded_product_direct_integral_nats": float(np.mean(direct)),
            "maximum_conditional_guarded_product_discrepancy_nats": float(np.max(abs(np.asarray(direct) - guarded))),
            "conditional_guarded_product_minimum_at_grid_angles": float(np.min(guarded)),
            "conditional_guarded_product_maximum_at_grid_angles": float(np.max(guarded)),
            "central_square_normalization_max": float(max(flaws))}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing refined copula evidence at {OUTPUT}")
    with threadpool_limits(limits=2):
        refinements = [oracle_on_exact_tails(*case) for case in CASES]
    evidence = {"device": "cpu", "scope": "exact Gaussian tail integration and Cartesian/context grid refinements",
                "radial_comparison_sums": radial_enclosed_average(), "refinements": refinements}
    OUTPUT.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
