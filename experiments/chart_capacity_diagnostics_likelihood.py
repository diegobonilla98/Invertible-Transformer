import hashlib
import json
from pathlib import Path

import torch

from experiments.chart_capacity_diagnostics import ARMS, BATCH, HELD, JITTER, LOG_UNITS, SEEDS, geometry, load_models
from experiments.stage_d_fashion import CACHE, FILES
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


OUTPUT = Path(__file__).parent / "results" / "chart_capacity_diagnostics_likelihood.json"
ITERATIONS = 128


def chart_weights(coordinate, inner, gate, active, bins, maximum):
    p = bins * (0.5 + 0.5 * coordinate / inner)
    relative = p[..., None] - torch.arange(1, bins, dtype=coordinate.dtype)
    h = (1 - relative.abs()).clamp_min(0)
    integral = torch.where(relative < 0, 0.5 * (1 + relative).clamp(0, 1).square(),
                           1 - 0.5 * (1 - relative).clamp(0, 1).square())
    multiplier = 0.5 * maximum * gate[..., None] * active
    slope = multiplier[..., None] * (h - h.mean(dim=-1, keepdim=True))
    move = multiplier[..., None] * (2 * inner / bins)[..., None] * (integral - integral.mean(dim=-1, keepdim=True))
    return move, slope


def coefficients(point, deployed, movable, slopes, dimensions, factor):
    change = (movable * point).sum(dim=-1)
    slope = 1 + (slopes * point).sum(dim=-1)
    radii, fisher = deployed[..., :2], deployed[..., 2]
    deltas, dc = change[..., :2], change[..., 2]
    gaussian = -0.5 * (2 * radii).exp() * (2 * deltas).expm1() / factor**2
    log_cosh = torch.log1p(2 * (0.5 * dc).sinh().square() + fisher.tanh() * dc.sinh())
    density_score = torch.cat((gaussian + dimensions * deltas, (-(dimensions - 1) * log_cosh)[..., None]), dim=-1)
    deriv_r = dimensions - (2 * (radii + deltas)).exp() / factor**2
    deriv_c = -(dimensions - 1) * (fisher + dc).tanh()
    derivative = torch.cat((deriv_r, deriv_c[..., None]), dim=-1)
    return density_score + slope.log(), movable * derivative[..., None] + slopes / slope[..., None]


def score_interval(coordinate, inner, move, slope, dimensions, factor):
    curvature_a = 2 * (2 * inner[:2]).exp() / factor**2
    curvature = torch.cat((curvature_a, coordinate.new_tensor([dimensions - 1])))
    lipschitz = curvature * move.square().sum(dim=-1)
    lipschitz += slope.square().sum(dim=-1) / (1 - slope.abs().sum(dim=-1)).square()
    step = lipschitz.clamp_min(1e-14).reciprocal()
    point = torch.zeros_like(move)
    for _ in range(ITERATIONS):
        _, tangent = coefficients(point, coordinate, move, slope, dimensions, factor)
        point = (point + step[..., None] * tangent).clamp(-1, 1)
    score, tangent = coefficients(point, coordinate, move, slope, dimensions, factor)
    gap = (tangent.abs() - tangent * point).sum(dim=-1)
    return score.sum(dim=(-1, -2, -3)), (score + gap).sum(dim=(-1, -2, -3))


def audit_seed(seed, data):
    models, (mean, sd) = load_models(seed)
    direct, _ = models[ARMS[0]]
    dense, _ = models[ARMS[1]]
    x, _ = preprocess(data[HELD], torch.Generator().manual_seed(JITTER), mean, sd)
    results = {name: [] for name in ("score_lower", "score_upper", "relaxed_lower", "relaxed_upper", "actual",
                                     "dense_mixer_on_same_states")}
    with torch.no_grad():
        for batch in x.split(BATCH):
            state = batch
            for block in direct.layers[:-1]:
                state = block(state)[0]
            local = direct.layers[-1]
            pre = local.features(state)[0]
            post, ld = local.mixer(pre)
            compare, cld = dense.layers[-1].mixer(pre)
            actual = -0.5 * (post.double().square() - pre.double().square()).sum(dim=(-1, -2)) + ld.double()
            counterfactual = -0.5 * (compare.double().square() - pre.double().square()).sum(dim=(-1, -2)) + cld.double()
            _, pairs, coords, gate, _, inner, active = geometry(local.mixer, pre.double())
            rescaled = local.mixer.fibre
            bins, deviation = rescaled.fibre.flow.bins, rescaled.fibre.flow.max_deviation
            a, b = chart_weights(coords, inner, gate, active, bins, deviation)
            lower, upper = score_interval(coords, inner, a, b, pairs.shape[-1], rescaled.factor)
            c, d = chart_weights(coords, inner, torch.ones_like(gate), active, bins, 0.98)
            lower_alt, upper_alt = score_interval(coords, inner, c, d, pairs.shape[-1], rescaled.factor)
            assert float((actual - upper).max()) < 2e-6
            assert float((upper - upper_alt).max()) < 1e-4
            for label, recorded in zip(results, (lower, upper, lower_alt, upper_alt, actual, counterfactual), strict=True):
                results[label].append(recorded)
    means = {label: float(torch.cat(values).mean() / LOG_UNITS) for label, values in results.items()}
    return {"seed": seed, "bpd_gain": means, "upper_minus_actual_gain_bpd": means["score_upper"] - means["actual"],
            "max_nats_certificate_interval_width": float((torch.cat(results["score_upper"])
                                                         - torch.cat(results["score_lower"])).max()),
            "max_nats_relaxed_interval_width": float((torch.cat(results["relaxed_upper"])
                                                     - torch.cat(results["relaxed_lower"])).max())}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing chart likelihood evidence at {OUTPUT}")
    torch.set_num_threads(2)
    filename = "train-images-idx3-ubyte.gz"
    path = CACHE / filename
    assert path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == FILES[filename]
    training, _, split_hash = load_split("cpu")
    data = {"device": "cpu", "scope": "final Gaussian-base chart on frozen pre-mixer states, official training split only",
            "split_sha256": split_hash, "held": [HELD.start, HELD.stop], "iterations": ITERATIONS,
            "trials": [audit_seed(seed, training) for seed in SEEDS]}
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
