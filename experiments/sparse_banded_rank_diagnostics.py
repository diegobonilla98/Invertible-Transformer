import json

import numpy as np
import torch

from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from experiments import stage_d_sparse_banded_fit as study
from experiments import stage_d_triangular_banded_fit as frames


OUTPUT = study.OUTPUT / "rank_diagnostics.json"
SAMPLE_COUNT = 8
INDEX_SEED = 84437
IMAGE_NOISE_SEED = 84439
STEP = 0.0004
PLANE_STARTS = (0, 4, 8, 12)


def probes(chart, input_state, angles):
    features = input_state.shape[-1]
    shift = chart.fibre.flow.shift
    rolled = (input_state * chart.factor).roll(-shift, dims=-2)
    pairs = rolled.shape[-2] // 2
    donors = pairs // 2
    n = len(angles)
    rotated = rolled.expand(n, -1, -1).clone()
    variants = []
    for pair in range(donors):
        for plane in PLANE_STARTS:
            variants.append((2 * pair, plane))
    for case, (row, column) in enumerate(variants):
        cosine, sine = angles[case].cos(), angles[case].sin()
        strip = rotated[case, row:row + 2, column:column + 2]
        a, b = strip.unbind(dim=-1)
        rotated[case, row:row + 2, column:column + 2] = torch.stack((a * cosine - b * sine, a * sine + b * cosine), dim=-1)
    tiled = rotated[:, :2 * pairs].reshape(n, pairs, 2, chart.fibre.bands, features // chart.fibre.bands)
    tiled = tiled.transpose(-3, -2)
    original = rolled[:2 * pairs].reshape(pairs, 2, chart.fibre.bands, features // chart.fibre.bands).transpose(-3, -2)
    gram_gap = float(((tiled @ tiled.mT - original @ original.mT).abs() / (1 + (original @ original.mT).abs())).max())
    mapped, _ = chart.fibre(rotated.roll(shift, dims=-2))
    changed = mapped.roll(-shift, dims=-2)[:, 2 * donors:2 * pairs] / chart.factor
    return changed.flatten(start_dim=1).mT, gram_gap


def differential(chart, state):
    count = (state.shape[-2] // 2 // 2) * len(PLANE_STARTS)
    angles = torch.full((count,), STEP, dtype=state.dtype)
    plus, plus_guard = probes(chart, state, angles)
    minus, minus_guard = probes(chart, state, -angles)
    accurate, fine_plus = probes(chart, state, 0.5 * angles)
    symmetric, fine_minus = probes(chart, state, -0.5 * angles)
    coarse = (plus - minus) / (2 * STEP)
    fine = (accurate - symmetric) / STEP
    values = torch.linalg.svdvals(fine)
    error = float(torch.linalg.matrix_norm(fine - coarse, ord=2))
    scale = float(values[0])
    total = float(values.square().sum())
    tolerance = max(scale * 1e-3, 10 * error, 1e-12)
    closure = max(plus_guard, minus_guard, fine_plus, fine_minus)
    assert closure < 1e-11
    return {"largest_singular": scale, "cross_donor_frobenius": total**0.5,
            "stable_rank": total / (scale * scale) if scale > 1e-11 else 0.0,
            "resolved_rank": int((values > tolerance).sum()), "relative_threshold": 0.001,
            "estimate_discrepancy_op_norm": error, "effective_absolute_threshold": tolerance,
            "guard_gram_relative_error": closure, "singular_values": values.tolist()}


@torch.no_grad()
def trace(model, images, zero_check):
    current = images
    results = []
    for level, layer in enumerate(model.layers):
        current, _ = layer.features(current)
        lattice = layer.mixer
        chart = lattice.fibre
        ordered = lattice._chart(current)
        guard, active = chart.fibre.pair_guards(ordered * chart.factor)
        result, ld = lattice(current)
        audits = [differential(chart, row) for row in ordered]
        ablation = []
        if zero_check:
            module = chart.fibre.flow.readout
            parameters = module.weight.detach().clone()
            module.weight.zero_()
            ablation.append(differential(chart, ordered[0]))
            module.weight.copy_(parameters)
            assert ablation[0]["cross_donor_frobenius"] < 1e-10
        results.append({"level": level, "bands": chart.fibre.bands, "width": chart.fibre.flow.width,
                        "mean_guard": float(guard.mean()), "fraction_positive_guard": float((guard > 0).double().mean()),
                        "inner_chart_occupancy": active.double().mean(dim=(0, 1, 2)).tolist(),
                        "relative_pair_movement": float((result - current).norm() / current.norm()),
                        "mean_abs_logdet_per_coordinate": float(ld.abs().mean() / study.DIMENSION),
                        "cross_pair": audits, "zero_readout_check": ablation})
        current = result
    return results


@torch.no_grad()
def run(study_path, models, factory):
    torch.set_num_threads(2)
    training = json.loads((study_path / "config.json").read_text(encoding="utf-8"))
    _, dev, digest = load_split("cpu")
    assert digest == training["split_sha256"]
    rng = torch.Generator(device="cpu").manual_seed(INDEX_SEED)
    indices = torch.randperm(len(dev), generator=rng)[:SAMPLE_COUNT]
    output = {"indices": indices.tolist(), "seeds": list(study.SEEDS), "image_noise_seed": IMAGE_NOISE_SEED,
              "state_dtype": "float64", "magnitudes": [STEP, 0.5 * STEP],
              "donor_plane_starts": list(PLANE_STARTS),
              "scope": "Complete donor-pair rotations preserve per-band Grams; receiver pairs are untouched in input",
              "rows": []}
    for budget in study.BUDGETS:
        for name in models:
            for seed in study.SEEDS:
                weights = torch.load(study_path / f"{budget}_{name}_{seed}.pt", map_location="cpu", weights_only=True)
                assert (weights["name"], weights["budget"], weights["seed"]) == (name, budget, seed)
                model = factory(name, "native").double().eval()
                model.load_state_dict(weights["model"])
                random = torch.Generator(device="cpu").manual_seed(IMAGE_NOISE_SEED)
                state = preprocess(dev[indices], random, weights["logit_mean"], weights["logit_std"])[0].double()
                layers = trace(model, state, seed == study.SEEDS[0])
                output["rows"].append({"name": name, "budget": budget, "seed": seed, "layers": layers})
                print(budget, name, seed, [round(np.mean([row["stable_rank"] for row in layer["cross_pair"]]), 2)
                                           for layer in layers], flush=True)
    study.write(study_path / "rank_diagnostics.json", output)


def main():
    if not OUTPUT.exists():
        run(study.OUTPUT, study.sparse.SCHEDULES, study.build)
    if (frames.OUTPUT / "summary.json").exists() and not (frames.OUTPUT / "rank_diagnostics.json").exists():
        run(frames.OUTPUT, frames.MODELS[:-1], frames.build)


if __name__ == "__main__":
    main()
