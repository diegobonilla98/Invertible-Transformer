import json

import torch

from experiments import anchor_capacity_image_diagnostics as audit
from experiments import stage_d_ball_companion_fit as fit
from experiments import stage_d_fourth_norm_companion_fit as shells
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


COUNT = 256
INDEX_SEED = 94231
NOISE_SEED = 94243


def extra_columns(layer):
    part = layer.mixer.fibre.fibre
    columns = part.readout.weight.reshape(part.bands, part.scalar_channels + part.band_width, -1)
    return columns[:, part.scalar_channels:, :]


def describe(layer, state):
    part = layer.mixer.fibre.fibre
    _, pairs = part._layout(layer.mixer._chart(state))
    _, _, coordinates, gate, signature = part._chart(pairs)
    tables, parameters = part._parameters_at(signature)
    change, _ = part.spline_builder(coordinates, tables, gate[..., None, None], 1, part.max_deviation, 1)
    companion = coordinates[..., 1:] + change[..., 1:, 0]
    displacement, logdet = part._companion_action(companion, parameters, gate, 1)
    positive = gate > 0
    ball = (companion.square().sum(dim=-1) < 1) & positive
    shell = (companion.square().square().sum(dim=-1) < 1) & positive
    cube = (companion.abs() < 1).all(dim=-1) & positive
    extra_norm = displacement.norm(dim=-1)
    scalar_norm = change[..., 1:, 0].norm(dim=-1)
    return {
        "ball_fraction": float(ball.double().mean()), "fourth_ball_fraction": float(shell.double().mean()),
        "cube_fraction": float(cube.double().mean()),
        "mean_gate": float(gate.mean()), "extra_motion_per_band": float(extra_norm.mean()),
        "extra_motion_inside_ball": float(extra_norm[ball].mean()) if ball.any() else 0.0,
        "scalar_motion_per_band": float(scalar_norm.mean()),
        "extra_local_abs_logdet": float(logdet.abs().mean()),
        "extra_total_signed_logdet": float(logdet.sum(dim=(-1, -2)).mean()),
        "extra_euclidean_squared_norm_drift": float(((companion + displacement).square().sum(dim=-1)
                                                      - companion.square().sum(dim=-1)).abs().max()),
        "extra_fourth_power_drift": float(((companion + displacement).square().square().sum(dim=-1)
                                          - companion.square().square().sum(dim=-1)).abs().max()),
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
        logdet_dropped = audit.bits_per_dimension(*model(data)) - full_score
        coefficients.copy_(saved)
        row.update({"level": level, "bypass_minus_full_bpd": float(logdet_dropped)})
        rows.append(row)
    for layer in model.layers:
        extra_columns(layer).zero_()
    all_dropped = audit.bits_per_dimension(*model(data)) - full_score
    return rows, float(all_dropped)


def run(study_module, names, development, digest):
    config = json.loads((study_module.OUTPUT / "config.json").read_text(encoding="utf-8"))
    assert digest == config["split_sha256"]
    rng = torch.Generator(device="cpu").manual_seed(INDEX_SEED)
    selected = torch.randperm(len(development), generator=rng)[:COUNT]
    rows = []
    for name in names:
        for budget in config["budgets"]:
            for seed in config["seeds"]:
                checkpoint = study_module.OUTPUT / f"{budget}_{name}_{seed}.pt"
                weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
                model = study_module.build(name, "native").double().eval()
                model.load_state_dict(weights["model"])
                noise = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
                source = preprocess(development[selected], noise, weights["logit_mean"], weights["logit_std"])[0].double()
                levels, penalty = trace(model, source)
                rows.append({"name": name, "budget": budget, "seed": seed, "layers": levels,
                             "all_bypass_minus_full_bpd": penalty})
    result = {"scope": "same 256 development images, fixed per-fit FP64 replay, independently seeded uniform noise",
              "selected_development_indices": selected.tolist(), "index_seed": INDEX_SEED, "noise_seed": NOISE_SEED,
              "rows": rows}
    study.write(study_module.OUTPUT / "joint_interventions.json", result)


def main():
    torch.set_num_threads(3)
    _, development, digest = load_split("cpu")
    for module, names in ((fit, fit.CANDIDATES), (shells, ("ball_angular", "fourth_norm"))):
        if (module.OUTPUT / "summary.json").exists():
            run(module, names, development, digest)


if __name__ == "__main__":
    main()
