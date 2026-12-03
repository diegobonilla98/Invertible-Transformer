import json

import torch

from experiments import anchor_capacity_image_diagnostics as audit
from experiments import stage_d_mnist_companion_frames as fit
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_mnist import preprocess


COUNT = 256
INDEX_SEED = 88031
NOISE_SEED = 88037


def describe(layer, state, arm):
    part = layer.mixer.fibre.fibre
    _, pairs = part._layout(layer.mixer._chart(state))
    _, _, coordinates, gate, signature = part._chart(pairs)
    tables, parameters = part._parameters_at(signature)
    change, _ = part.spline_builder(coordinates, tables, gate[..., None, None], 1, part.max_deviation, 1)
    companion = coordinates[..., 1:] + change[..., 1:, 0]
    displacement, logdet = part._companion_action(companion, parameters, gate, 1)
    eligible = (companion.abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, companion, 0)
    radius = safe.square().sum(dim=-1)
    static = part.companion_basis(safe)
    basis = part._contextual_basis(parameters[..., 4:]) if arm == "contextual_torus" else static
    rotated = (safe.unsqueeze(-2) @ basis).squeeze(-2)
    profile = part._angle_profile(rotated, basis, radius) * gate * eligible.squeeze(-1)
    movable = profile > 0
    outside = movable & (radius > 1)
    change_norm = displacement.norm(dim=-1)
    result = {"mean_frame_deviation_from_core": float((basis - static).norm(dim=(-1, -2)).mean()),
              "active_torus_fraction": float(movable.double().mean()),
              "active_outside_sphere_fraction": float(outside.double().mean()),
              "mean_angle_coordinate_motion": float(change_norm.mean()),
              "max_angle_coordinate_motion": float(change_norm.max()),
              "mean_outside_sphere_motion": float((change_norm * outside).mean()),
              "mean_angle_abs_logdet": float(logdet.abs().mean())}
    if arm == "contextual_torus":
        replacement = torch.cat((parameters[..., :4], parameters[..., 4:].roll(parameters.shape[-2] // 2, dims=-2)), dim=-1)
        changed, changed_logdet = part._companion_action(companion, replacement, gate, 1)
        result.update({"mean_frame_only_phase_redirection_state": float((displacement - changed).norm(dim=-1).mean()),
                       "mean_frame_only_phase_redirection_logdet": float((logdet - changed_logdet).abs().mean())})
    return result


@torch.no_grad()
def trace(model, data, arm):
    first = model.layers[0]
    part = first.mixer.fibre.fibre
    conditioned, _ = first.features(data)
    details = describe(first, conditioned, arm)
    full = audit.bits_per_dimension(*model(data))
    coefficients = part.readout.weight.reshape(part.bands, -1, part.readout.in_features)
    if arm in ("center_matched", "contextual_torus"):
        coefficients[:, part.scalar_channels + 4:].zero_()
        details["additional_readout_bypass_minus_full_bpd"] = float(audit.bits_per_dimension(*model(data)) - full)
    coefficients[:, part.scalar_channels:].zero_()
    details["all_angle_bypass_minus_full_bpd"] = float(audit.bits_per_dimension(*model(data)) - full)
    return details


def main():
    torch.set_num_threads(3)
    _, development, digest = fit.split_images()
    config = json.loads((fit.OUTPUT / "config.json").read_bytes())
    assert digest == config["split_sha256"]
    rng = torch.Generator(device="cpu").manual_seed(INDEX_SEED)
    selected = torch.randperm(len(development), generator=rng)[:COUNT]
    records = []
    for seed in config["seeds"]:
        for arm in fit.CANDIDATES:
            for budget in config["budgets"]:
                path = fit.OUTPUT / f"{budget}_{arm}_{seed}.pt"
                weights = torch.load(path, map_location="cpu", weights_only=True)
                model = fit.build(arm, "native").double().eval()
                model.load_state_dict(weights["model"])
                noise = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
                data, _ = preprocess(development[selected], noise, weights["logit_mean"], weights["logit_std"])
                records.append({"arm": arm, "seed": seed, "budget": budget, **trace(model, data.double(), arm)})
    result = {"scope": "fitted readout interventions with fresh dequantization on fixed 256 development images",
              "selected_development_indices": selected.tolist(), "index_seed": INDEX_SEED, "noise_seed": NOISE_SEED,
              "rows": records}
    study.write(fit.OUTPUT / "frame_interventions.json", result)


if __name__ == "__main__":
    main()
