import hashlib
import json
from pathlib import Path

import torch

from experiments.anchor_likelihood_ceiling import ARMS, chart, chart_weights, group_sum, objective, stage_factors
from experiments.chart_capacity_diagnostics import BATCH, CALIBRATION, HELD, JITTER, LOG_UNITS, SEEDS
from experiments.stage_d_fashion import CACHE, FILES
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


OUTPUT = Path(__file__).parent / "results" / "anchor_likelihood_ceiling_shared.json"
SHARED_CALIBRATION = slice(CALIBRATION.start, CALIBRATION.start + 384)
ITERATIONS = 64


def collect(model, inputs):
    packed = [[], [], [], []]
    for batch in inputs.split(BATCH):
        state = batch
        for layer in model.layers[:-1]:
            state = layer(state)[0]
        last = model.layers[-1]
        last_state = last.features(state)[0].double()
        coords, limits, gate, active, original, unit, factor = stage_factors(last.mixer, last_state)
        move, slope = chart_weights(coords, limits, torch.ones_like(coords[..., 0]), gate * active,
                                    unit.bins, unit.max_deviation)
        for previous, local in zip(packed, (coords, move, slope, original), strict=True):
            previous.append(local)
    return tuple(torch.cat(items) for items in packed), unit.band_width, factor


def share_static_tables(coords, move, slope, width, factor):
    upper_a = coords[..., :1] + move[..., :1, :].abs().sum(dim=-1)
    radial = 2 * width * (2 * upper_a).exp() / factor**2
    curvature_a = torch.cat((radial, torch.full_like(coords[..., 1:], factor**-2)), dim=-1)
    curvature = curvature_a * move.square().sum(dim=-1) + slope.square().sum(dim=-1) / (
        1 - slope.abs().sum(dim=-1)
    ).square()
    step = curvature.mean(dim=0).clamp_min(1e-14).reciprocal()
    point = torch.zeros_like(move[:1])
    for _ in range(ITERATIONS):
        _, tangent = objective(point, coords, move, slope, width, factor)
        point = (point + step[..., None] * tangent.mean(dim=0)).clamp(-1 + 1e-8, 1 - 1e-8)
    score, tangent = objective(point, coords, move, slope, width, factor)
    population_tangent = tangent.mean(dim=0)
    gap = (population_tangent.abs() - population_tangent * point).sum()
    return point, float(group_sum(score).mean() / LOG_UNITS), float(gap / LOG_UNITS)


def audit_seed(study, name, masked, seed, train):
    model, mean, scale, digest = chart(study, name, seed)
    cal, _ = preprocess(train[SHARED_CALIBRATION], torch.Generator().manual_seed(JITTER + 1), mean, scale)
    test, _ = preprocess(train[HELD], torch.Generator().manual_seed(JITTER), mean, scale)
    fit, width, factor = collect(model, cal)
    held, _, _ = collect(model, test)
    params, cal_gain, dual_gap = share_static_tables(*fit[:3], width, factor)
    active_scores, _ = objective(params, *held[:3], width, factor)
    actual, _ = objective(held[3], *held[:3], width, factor)
    axes = torch.arange(active_scores.shape[-1])
    subset = (axes == 0) | ((axes - 1) % width < masked)
    return {"arm": name, "seed": seed, "checkpoint_sha256": digest, "calibration_score_bpd": cal_gain,
            "calibration_certificate_width_bpd": dual_gap,
            "held_static_table_score_bpd": float(group_sum(active_scores).mean() / LOG_UNITS),
            "held_static_table_masked_score_bpd": float(group_sum(active_scores * subset).mean() / LOG_UNITS),
            "held_existing_controller_score_bpd": float(group_sum(actual).mean() / LOG_UNITS),
            "held_paired_static_minus_existing_se_bpd": float(
                group_sum(active_scores - actual).std() / len(test)**0.5 / LOG_UNITS
            )}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing shared table evidence at {OUTPUT}")
    torch.set_num_threads(2)
    filename = "train-images-idx3-ubyte.gz"
    path = CACHE / filename
    assert path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == FILES[filename]
    train, _, split_hash = load_split("cpu")
    trials = []
    with torch.no_grad():
        for study, name, masked in ARMS:
            for seed in SEEDS:
                row = audit_seed(study, name, masked, seed, train)
                trials.append(row)
                print(f"{name} {seed} held static {row['held_static_table_score_bpd']:.6f}", flush=True)
    result = {"device": "cpu", "scope": "position-specific constant tables on frozen upstream states, training-only partitions",
              "panel_calibration": [SHARED_CALIBRATION.start, SHARED_CALIBRATION.stop],
              "panel_held": [HELD.start, HELD.stop], "split_sha256": split_hash,
              "projected_gradient_steps": ITERATIONS, "trials": trials}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
