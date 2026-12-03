import json

import torch

from experiments import anchor_capacity_image_diagnostics as audit
from experiments import stage_d_companion_characters as fit
from experiments import stage_d_sparse_banded_fit as study
from experiments.ball_companion_image_diagnostics import extra_columns
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


COUNT = 128
IMAGE_SEED = 98213
NOISE_SEED = 98227


def describe(layer, state):
    part = layer.mixer.fibre.fibre
    _, pairs = part._layout(layer.mixer._chart(state))
    _, _, coordinates, gate, signature = part._chart(pairs)
    tables, parameters = part._parameters_at(signature)
    change, _ = part.spline_builder(coordinates, tables, gate[..., None, None], 1, part.max_deviation, 1)
    companion = coordinates[..., 1:] + change[..., 1:, 0]
    displacement, logdet = part._companion_action(companion, parameters, gate, 1)
    moved = companion + displacement
    radii = companion.unflatten(-1, (2, 2)).square().sum(dim=-1)
    moved_radii = moved.unflatten(-1, (2, 2)).square().sum(dim=-1)
    return {
        "euclidean_ball_fraction": float(((radii.sum(dim=-1) < 1) & (gate > 0)).double().mean()),
        "two_disk_fraction": float(((radii < 1).all(dim=-1) & (gate > 0)).double().mean()),
        "mean_change": float(displacement.norm(dim=-1).mean()),
        "mean_abs_local_logdet": float(logdet.abs().mean()),
        "mean_sum_local_logdet": float(logdet.sum(dim=(-1, -2)).mean()),
        "max_plane_squared_radius_gap": float((moved_radii - radii).abs().max()),
    }


@torch.no_grad()
def trace(model, data):
    full_score = audit.bits_per_dimension(*model(data))
    state = data
    rows = []
    for level, layer in enumerate(model.layers):
        state, _ = layer.features(state)
        row = describe(layer, state)
        state, _ = layer.mixer(state)
        coefficients = extra_columns(layer)
        saved = coefficients.clone()
        coefficients.zero_()
        bypass = audit.bits_per_dimension(*model(data))
        coefficients.copy_(saved)
        row.update({"level": level, "bypass_minus_full_bpd": float(bypass - full_score)})
        rows.append(row)
    for layer in model.layers:
        extra_columns(layer).zero_()
    all_dropped = audit.bits_per_dimension(*model(data)) - full_score
    return rows, float(all_dropped)


def run(output, names, model_factory):
    torch.set_num_threads(2)
    _, development, digest = load_split("cpu")
    config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    assert digest == config["split_sha256"]
    rng = torch.Generator(device="cpu").manual_seed(IMAGE_SEED)
    selected = torch.randperm(len(development), generator=rng)[:COUNT]
    rows = []
    for name in names:
        for budget in config["budgets"]:
            for seed in config["seeds"]:
                checkpoint = output / f"{budget}_{name}_{seed}.pt"
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model = model_factory(name, "native").double().eval()
                model.load_state_dict(weights["model"])
                noise = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
                data = preprocess(development[selected], noise, weights["logit_mean"], weights["logit_std"])[0].double()
                layers, penalty = trace(model, data)
                rows.append({"name": name, "budget": budget, "seed": seed, "layers": layers,
                             "all_bypass_minus_full_bpd": penalty})
    result = {"scope": "same 128 development images with seeded fresh uniform noise and fixed-weight FP64 replay",
              "selected_development_indices": selected.tolist(), "index_seed": IMAGE_SEED, "noise_seed": NOISE_SEED,
              "rows": rows}
    study.write(output / "character_interventions.json", result)


def main():
    run(fit.OUTPUT, fit.CANDIDATES, fit.build)


if __name__ == "__main__":
    main()
