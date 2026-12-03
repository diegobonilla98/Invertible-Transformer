import json

import torch

from experiments import anchor_capacity_image_diagnostics as audit
from experiments import stage_d_mnist_compactified_companion as fit
from experiments import stage_d_mnist_companion_frames as digits
from experiments import stage_d_sparse_banded_fit as study
from experiments.mnist_companion_frame_interventions import COUNT, INDEX_SEED, NOISE_SEED
from experiments.stage_d_mnist import preprocess


@torch.no_grad()
def trace(model, data):
    first = model.layers[0]
    mixer = first.mixer
    part = mixer.fibre.fibre
    prepared, _ = first.features(data)
    _, pairs = part._layout(mixer._chart(prepared))
    _, _, coordinates, gate, signature = part._chart(pairs)
    tables, parameters = part._parameters_at(signature)
    change, _ = part.spline_builder(coordinates, tables, gate[..., None, None], 1, part.max_deviation, 1)
    companion = coordinates[..., 1:] + change[..., 1:, 0]
    motion, local_logdet = part._companion_action(companion, parameters, gate, 1)
    radius = companion.norm(dim=-1)
    moved = companion + motion
    moved_radius = moved.norm(dim=-1)
    angle = companion / radius.clamp_min(1e-14)[..., None]
    moved_angle = moved / moved_radius.clamp_min(1e-14)[..., None]
    valid_angles = (radius > 1e-9) & (moved_radius > 1e-9)
    full = audit.bits_per_dimension(*model(data))
    coefficients = part.readout.weight.reshape(part.bands, -1, part.readout.in_features)
    coefficients[:, part.scalar_channels:].zero_()
    bypass = audit.bits_per_dimension(*model(data))
    return {"mean_coordinate_motion": float(motion.norm(dim=-1).mean()),
            "mean_abs_radius_change": float((moved_radius - radius).abs().mean()),
            "mean_angle_chord_change": float((moved_angle - angle).norm(dim=-1)[valid_angles].mean()),
            "mean_abs_local_logdet": float(local_logdet.abs().mean()),
            "unit_euclidean_ball_fraction": float(((radius < 1) & (gate > 0)).double().mean()),
            "first_branch_bypass_minus_full_bpd": float(bypass - full)}


def main():
    torch.set_num_threads(3)
    _, development, digest = digits.split_images()
    config = json.loads((fit.OUTPUT / "config.json").read_bytes())
    assert digest == config["split_sha256"]
    rng = torch.Generator(device="cpu").manual_seed(INDEX_SEED)
    selected = torch.randperm(len(development), generator=rng)[:COUNT]
    records = []
    for seed in config["seeds"]:
        for arm in fit.NAMES:
            for budget in config["budgets"]:
                path = fit.OUTPUT / f"{budget}_{arm}_{seed}.pt"
                weights = torch.load(path, map_location="cpu", weights_only=True)
                model = fit.build(arm, "native").double().eval()
                model.load_state_dict(weights["model"])
                noise = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
                data, _ = preprocess(development[selected], noise, weights["logit_mean"], weights["logit_std"])
                records.append({"arm": arm, "seed": seed, "budget": budget, **trace(model, data.double())})
    result = {"scope": "first-branch interventions, 256 development images, fresh fixed noise and FP64 score",
              "selected_development_indices": selected.tolist(), "index_seed": INDEX_SEED, "noise_seed": NOISE_SEED,
              "rows": records}
    study.write(fit.OUTPUT / "companion_interventions.json", result)


if __name__ == "__main__":
    main()
