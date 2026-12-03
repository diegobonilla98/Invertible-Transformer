import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import betainc, gammainc

from experiments import stage_d_rotating_carrier_fit as study
from experiments.stage_d_fashion import CACHE, FILES
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


OUTPUT = Path(__file__).parent / "results" / "chart_capacity_diagnostics.json"
ARMS = ("dense_chart_t1", "dense_coupling")
SEEDS = (8123, 8147, 8161)
CALIBRATION = slice(15000, 15768)
HELD = slice(20000, 20768)
JITTER = 88101
BATCH = 64
DIMENSION = 784
LOG_UNITS = DIMENSION * math.log(2)


def load_models(seed):
    results = {}
    normalizers = None
    for arm in ARMS:
        path = study.OUTPUT / f"wall_time_{arm}_{seed}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["seed"] == seed and saved["name"] == arm and saved["budget"] == "wall_time"
        norm = saved["logit_mean"], saved["logit_std"]
        if normalizers is not None:
            assert all(torch.equal(a, b) for a, b in zip(norm, normalizers, strict=True))
        normalizers = norm
        model = study.build(arm, "native").eval().requires_grad_(False)
        model.load_state_dict(saved["model"])
        results[arm] = model, hashlib.sha256(path.read_bytes()).hexdigest()
    return results, normalizers


def geometry(lattice, x):
    chart = lattice.fibre
    unit = chart.fibre
    flow = unit.flow
    shifted, pairs = flow._pair_layout(unit._split(lattice._chart(x) * chart.factor))
    coordinates, guard, regular, inner = flow._coordinates(pairs)
    active = (guard[..., None] > 0) & (coordinates.abs() < inner)
    return shifted, pairs, coordinates, guard, regular, inner, active


def frame(pairs):
    x, y = pairs.unbind(dim=-2)
    small = torch.finfo(pairs.dtype).tiny
    norm_x = x.norm(dim=-1, keepdim=True)
    u = x / norm_x.clamp_min(small)
    perpendicular = y - (y * u).sum(-1, keepdim=True) * u
    norm_v = perpendicular.norm(dim=-1, keepdim=True)
    v = perpendicular / norm_v.clamp_min(small)
    return u, v, ((norm_x > 1e-10) & (norm_v > 1e-10)).squeeze(-1)


def squared(entries):
    return entries.square().sum()


def inner_product(a, b):
    return (a * b).sum(dim=-1)


def numerical_quantiles(vector):
    return torch.quantile(vector.double(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()


def trace(model, data):
    value = data.detach().requires_grad_()
    local_inputs, local_outputs, ld = [], [], []
    feature_contribution = value.new_zeros(len(value))
    for level in model.layers:
        value, base_change = level.features(value)
        feature_contribution = feature_contribution + base_change
        local_inputs.append(value)
        value, change = level.mixer(value)
        local_outputs.append(value)
        ld.append(change)
    base_score = -0.5 * (value.square() + math.log(2 * math.pi)).sum(dim=(-1, -2))
    total = base_score + feature_contribution + torch.stack(ld).sum(dim=0)
    grads = torch.autograd.grad(total.sum(), local_outputs)
    states = [(a.detach(), b.detach(), c.detach(), g.detach()) for a, b, c, g in zip(
        local_inputs, local_outputs, ld, grads, strict=True
    )]
    return states, total.detach()


def tangent_energy(lattice, data, grad):
    _, pairs, _, gate, _, _, active = geometry(lattice, data)
    work = lattice.fibre.fibre
    _, g = work.flow._pair_layout(work._split(lattice._chart(grad)))
    g1, g2 = g.unbind(dim=-2)
    u, v, _ = frame(pairs)
    normal = pairs[..., 1, :].norm(dim=-1, keepdim=True)
    w = pairs[..., 1, :] / normal.clamp_min(1e-30)
    rho = inner_product(w, u)
    orth = inner_product(w, v)
    v_corr = orth[..., None] * u - rho[..., None] * v
    gains = torch.stack((inner_product(g1, u), inner_product(g2, w), inner_product(g2, v_corr)), dim=-1).square()
    gate_gains = torch.where(active, gains, 0)
    return gate, active, gate_gains


def free_table_radius(coordinates, inner, gate, active, bins, deviation):
    p = bins * (0.5 + 0.5 * coordinates / inner)
    relative = p[..., None] - torch.arange(1, bins, dtype=coordinates.dtype)
    left = 0.5 * (1 + relative).clamp(0, 1).square()
    right = 1 - 0.5 * (1 - relative).clamp(0, 1).square()
    integrated = torch.where(relative < 0, left, right)
    centered = integrated - integrated.mean(dim=-1, keepdim=True)
    bound = (deviation / bins) * inner * gate[..., None] * centered.abs().sum(dim=-1)
    return torch.where(active, bound, 0)


def arc_error(target, first_score, second_cos, second_sin, low, high):
    low_a, low_b, low_c = low.unbind(-1)
    high_a, high_b, high_c = high.unbind(-1)
    radius1 = torch.maximum(low_a.exp(), torch.minimum(high_a.exp(), first_score))
    dots = torch.maximum(second_cos * low_c.tanh() + second_sin / low_c.cosh(),
                         second_cos * high_c.tanh() + second_sin / high_c.cosh())
    length = torch.hypot(second_cos, second_sin)
    cosine = second_cos / length.clamp_min(1e-30)
    interior = (second_sin >= 0) & (cosine >= low_c.tanh()) & (cosine <= high_c.tanh())
    max_dot = torch.maximum(dots, torch.where(interior, length, -torch.inf))
    radius2 = torch.maximum(low_b.exp(), torch.minimum(high_b.exp(), max_dot))
    error1 = target[..., 0, :].square().sum(dim=-1) + radius1.square() - 2 * radius1 * first_score
    error2 = target[..., 1, :].square().sum(dim=-1) + radius2.square() - 2 * radius2 * max_dot
    return (error1 + error2).clamp_min(0)


def oracle(lattice, data, target):
    unit = lattice.fibre.fibre
    source_shift, source, t, guard, _, inner, active = geometry(lattice, data.double())
    target_shift, goal, *_ = geometry(lattice, target.double())
    u, v, usable = frame(source)
    y1, y2 = goal.unbind(dim=-2)
    first_u, first_v = inner_product(y1, u), inner_product(y1, v)
    second_u, second_v = inner_product(y2, u), inner_product(y2, v)
    zero_shift_error = (goal - source).square().sum(dim=(-1, -2))
    target_energy = goal.square().sum(dim=(-1, -2))
    span = target_energy - first_u.square() - first_v.square() - second_u.square() - second_v.square()
    frame_only = target_energy - first_u.clamp_min(0).square() - second_u.square() - second_v.clamp_min(0).square()
    low, high = torch.where(active, -inner, t), torch.where(active, inner, t)
    interval_only = arc_error(goal, first_u, second_u, second_v, low, high)
    budget = free_table_radius(t, inner, guard, active, unit.flow.bins, unit.flow.max_deviation)
    free_splines = arc_error(goal, first_u, second_u, second_v, t - budget, t + budget)
    on_guard = guard > 0
    any_movement = torch.where(on_guard, interval_only, zero_shift_error)
    free_splines = torch.where(on_guard, free_splines, zero_shift_error)
    span = torch.where(usable, span.clamp_min(0), 0)
    frame_only = torch.where(usable, frame_only.clamp_min(0), 0)
    assert float((frame_only - any_movement).max()) < 2e-10
    assert float((any_movement - free_splines).max()) < 2e-10
    assert float((free_splines - zero_shift_error).max()) < 2e-10
    unpaired = squared(source_shift[..., 2 * source.shape[-3]:, :] - target_shift[..., 2 * source.shape[-3]:, :])
    named = {
        "target_displacement_energy": zero_shift_error.sum() + unpaired,
        "outside_pair_span": span.sum() + unpaired,
        "fixed_triangular_frame": frame_only.sum() + unpaired,
        "fixed_frame_and_activity_intervals": any_movement.sum() + unpaired,
        "fixed_frame_intervals_and_free_spline_cap": free_splines.sum() + unpaired,
    }
    return {name: float(value) for name, value in named.items()}


def normalized_counts(items, denominator):
    return {key: value / denominator for key, value in items.items()}


def trace_metrics(layer, row, direct):
    source, target, ld, gradient = row
    move = target - source
    energy = float(squared(source))
    shift_energy = float(squared(move))
    sigma = float(squared(gradient))
    rows = {
        "movement_energy": shift_energy,
        "input_energy": energy,
        "gradient_energy": sigma,
        "base_energy_delta_nats": float((-0.5 * (target.square() - source.square())).sum()),
        "logdet_nats": float(ld.sum()),
    }
    if direct:
        guard, active, room = tangent_energy(layer, target, gradient)
        rows["available_gradient_energy"] = float(room.sum())
        rows["correlation_gradient_energy"] = float(room[..., 2].sum())
        rows["live_guards"] = float((guard > 0).sum())
        rows["guards_total"] = guard.numel()
        rows["active_dimensions"] = float(active.sum())
        rows["ambient_dimensions"] = source.numel()
        totals = active.sum(dim=(0, 1, 2))
        for label, amount in zip(("active_a", "active_b", "active_c"), totals, strict=True):
            rows[label] = float(amount)
    else:
        rows["available_gradient_energy"] = float(squared(gradient[..., layer.split:]))
    return rows


def append_stats(old, observed):
    for key, value in observed.items():
        old[key] = old.get(key, 0.0) + value


def summarize(stats, direct, count):
    base, ld = stats["base_energy_delta_nats"], stats["logdet_nats"]
    result = {
        "relative_rms_movement": math.sqrt(stats["movement_energy"] / stats["input_energy"]),
        "available_suffix_state_gradient_fraction": stats["available_gradient_energy"] / stats["gradient_energy"],
        "local_base_score_delta_bpd": base / (LOG_UNITS * count),
        "local_logdet_delta_bpd": ld / (LOG_UNITS * count),
        "local_single_step_gaussian_score_delta_bpd": (base + ld) / (LOG_UNITS * count),
    }
    if direct:
        count_guard = stats["guards_total"]
        result.update(
            live_guard_fraction=stats["live_guards"] / count_guard,
            active_ambient_fraction=stats["active_dimensions"] / stats["ambient_dimensions"],
            active_per_coord=[stats[k] / count_guard for k in ("active_a", "active_b", "active_c")],
            correlation_suffix_energy_fraction=stats["correlation_gradient_energy"] / stats["gradient_energy"],
        )
    return result


def fingerprint(lattice, state):
    chart = lattice.fibre
    _, pairs, _, _, _, inner, _ = geometry(lattice, state.double())
    x, y = pairs.unbind(dim=-2)
    a, b = x.norm(dim=-1), y.norm(dim=-1)
    denominator = (a * b).clamp_min(1e-30)
    rho = (x * y).sum(dim=-1) / denominator
    d = x.shape[-1]
    boundary = math.exp(float(inner[0]))
    f0 = float(gammainc(d / 2, (1 / boundary / chart.factor)**2 / 2))
    f1 = float(gammainc(d / 2, (boundary / chart.factor)**2 / 2))
    r = math.tanh(float(inner[2]))
    beta = (d - 1) / 2
    fc0 = float(betainc(beta, beta, (1 - r) / 2))
    fc1 = float(betainc(beta, beta, (1 + r) / 2))
    assert inner[0] == inner[1]
    radii = torch.stack((a, b), dim=-1)
    return {
        "row1_sign": ((x >= 0).long().flatten(1), [0.5, 0.5]),
        "tails_log_norms": (
            (radii.ge(1 / boundary).long() + radii.gt(boundary).long()).flatten(1),
            [f0, f1 - f0, 1 - f1],
        ),
        "tails_fisher_correlation": (
            (rho.ge(-r).long() + rho.gt(r).long()).flatten(1),
            [fc0, fc1 - fc0, 1 - fc1],
        ),
    }


def score_witness(calibration, held):
    scores = {}
    for key, (x, probs) in calibration.items():
        reference = torch.tensor(probs, dtype=torch.float64)
        observed = torch.nn.functional.one_hot(x, num_classes=len(probs)).sum(dim=0)
        model = (observed + 32 * reference) / (len(x) + 32)
        log_ratio = (model / reference).log()
        target = held[key][0]
        scores[key] = log_ratio.expand(len(target), -1, -1).gather(-1, target[..., None]).squeeze(-1).sum(dim=-1)
    scores["joint_test"] = torch.stack(tuple(scores.values())).sum(0)
    return {
        label: {"bpd": float(values.mean() / LOG_UNITS),
                "conditional_image_sampling_se_bpd": float(values.std() / math.sqrt(len(values)) / LOG_UNITS)}
        for label, values in scores.items()
    }


def collect_fingerprints(model, chart, samples):
    before, after = {}, {}
    with torch.no_grad():
        for batch in samples.split(BATCH):
            x = batch
            for block in model.layers[:-1]:
                x, _ = block(x)
            x, _ = model.layers[-1].features(x)
            y, _ = model.layers[-1].mixer(x)
            for splits, state in ((before, x), (after, y)):
                for fam, (labels, prior) in fingerprint(chart, state).items():
                    if fam not in splits:
                        splits[fam] = [], prior
                    splits[fam][0].append(labels)
    return tuple({fam: (torch.cat(vals), prior) for fam, (vals, prior) in split.items()} for split in (before, after))


def run_seed(seed, train):
    saved, (mean, sd) = load_models(seed)
    models = {arm: model for arm, (model, _) in saved.items()}
    direct, coupling = (models[arm] for arm in ARMS)
    chart = direct.layers[-1].mixer
    held, correction = preprocess(train[HELD], torch.Generator().manual_seed(JITTER), mean, sd)
    cal, _ = preprocess(train[CALIBRATION], torch.Generator().manual_seed(JITTER + 1), mean, sd)
    total_count = len(held)
    evidence = {arm: [{} for _ in range(4)] for arm in ARMS}
    oracles = {arm: [{} for _ in range(4)] for arm in ARMS}
    scores = {arm: [] for arm in ARMS}
    for values, corr in zip(held.split(BATCH), correction.split(BATCH), strict=True):
        state = {}
        for arm in ARMS:
            out, score = trace(models[arm], values)
            state[arm] = out
            scores[arm].append(8 - (score + corr).double() / LOG_UNITS)
            for i, row in enumerate(out):
                stats = trace_metrics(models[arm].layers[i].mixer, row, arm == ARMS[0])
                append_stats(evidence[arm][i], stats)
        with torch.no_grad():
            for i, layer in enumerate(direct.layers):
                src_native, native_goal = state[ARMS[1]][i][:2]
                src_cross = state[ARMS[0]][i][0]
                cross_goal = coupling.layers[i].mixer(src_cross)[0]
                append_stats(oracles[ARMS[1]][i], oracle(layer.mixer, src_native, native_goal))
                append_stats(oracles[ARMS[0]][i], oracle(layer.mixer, src_cross, cross_goal))
    latent_scores = {}
    for arm in ARMS:
        train_pre, train_post = collect_fingerprints(models[arm], chart, cal)
        held_pre, held_post = collect_fingerprints(models[arm], chart, held)
        mismatches = {fam: int((held_pre[fam][0] != held_post[fam][0]).sum()) for fam in held_pre}
        if arm == ARMS[0]:
            assert max(mismatches.values()) == 0
        latent_scores[arm] = {"fitted_before_mixer": score_witness(train_pre, held_pre),
                              "fitted_after_mixer": score_witness(train_post, held_post),
                              "mismatches_pre_post": mismatches}
    return {
        "seed": seed,
        "checkpoints": {arm: saved[arm][1] for arm in ARMS},
        "diagnostic_bpd": {arm: float(torch.cat(values).mean()) for arm, values in scores.items()},
        "fit_layers": {arm: [summarize(row, arm == ARMS[0], total_count) for row in rows] for arm, rows in evidence.items()},
        "frozen_dense_step_geometry_oracle": {
            "dense_layer_on_dense_premixer_path": [normalized_counts(r, r["target_displacement_energy"]) for r in oracles[ARMS[1]]],
            "same_dense_layer_on_triangular_premixer_path": [normalized_counts(r, r["target_displacement_energy"]) for r in oracles[ARMS[0]]],
        },
        "final_mixer_invariant_witness": latent_scores,
    }


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing chart evidence at {OUTPUT}")
    torch.set_num_threads(2)
    data_name = "train-images-idx3-ubyte.gz"
    archive = CACHE / data_name
    assert archive.is_file() and hashlib.md5(archive.read_bytes()).hexdigest() == FILES[data_name]
    train, _, split_sha = load_split("cpu")
    trials = []
    for seed in SEEDS:
        trials.append(run_seed(seed, train))
        print(f"Finished CPU chart audit for {seed}", flush=True)
    evidence = {"device": "cpu", "scope": "official training data only, archived matched-wall-time checkpoints",
                "dataset_archive_md5": FILES[data_name], "split_sha256": split_sha, "dequantization_seed": JITTER,
                "calibration": [CALIBRATION.start, CALIBRATION.stop], "held": [HELD.start, HELD.stop], "trials": trials}
    OUTPUT.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
