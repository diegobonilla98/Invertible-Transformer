import json

import numpy as np
import torch

from experiments import anchor_capacity_image_diagnostics as audit
from experiments import stage_d_adaptive_companion_planes as fit
from experiments import stage_d_sparse_banded_fit as study
from experiments.ball_companion_image_diagnostics import extra_columns
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from src.evaluators.mixed_plane_recovery import plane_error


COUNT = 128
IMAGE_SEED = 51991
NOISE_SEED = 52009


@torch.no_grad()
def trace(model, data):
    layer = model.layers[0]
    part = layer.mixer.fibre.fibre
    prepared, _ = layer.features(data)
    _, pairs = part._layout(layer.mixer._chart(prepared))
    _, frame, coordinates, gate, signature = part._chart(pairs)
    tables, parameters = part._parameters_at(signature)
    change, _ = part.spline_builder(coordinates, tables, gate[..., None, None], 1, part.max_deviation, 1)
    companion = coordinates[..., 1:] + change[..., 1:, 0]
    admissible = (companion.abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(admissible, companion, 0)
    squared_radius = safe.square().sum(dim=-1)
    basis = part.companion_basis(safe, squared_radius)
    rotated = (safe.unsqueeze(-2) @ basis).squeeze(-2)
    profile = part._angle_profile(rotated, basis, squared_radius)
    active = (profile * gate > 0) & admissible.squeeze(-1)
    beyond = active & (squared_radius > 1)
    displacement, local_logdet = part._companion_action(companion, parameters, gate, 1)
    activated = displacement.norm(dim=-1)
    full_score = audit.bits_per_dimension(*model(data))
    extra_columns(layer).zero_()
    bypass_score = audit.bits_per_dimension(*model(data))
    final = basis.squeeze(-3).cpu().numpy()
    original = part.companion_basis.initial_basis
    original = np.tile(np.eye(4), (part.bands, 1, 1)) if original is None else original.squeeze(-3).cpu().numpy()
    return {"potentially_active_fraction": float(active.double().mean()),
            "active_beyond_sphere_fraction": float(beyond.double().mean()),
            "mean_effective_gate": float((gate * profile * admissible.squeeze(-1)).mean()),
            "mean_companion_displacement": float(activated.mean()),
            "mean_beyond_sphere_displacement": float((activated * beyond).mean()),
            "mean_abs_local_logdet": float(local_logdet.abs().mean()),
            "first_branch_bypass_minus_full_bpd": float(bypass_score - full_score),
            "basis_change_degrees": [plane_error(a, b) for a, b in zip(final, original, strict=True)]}


def main():
    torch.set_num_threads(3)
    fit.FRAMES.update(json.loads(fit.INITIALIZATION.read_bytes())["seeds"])
    _, development, digest = load_split("cpu")
    config = json.loads((fit.OUTPUT / "config.json").read_bytes())
    assert digest == config["split_sha256"]
    rng = torch.Generator(device="cpu").manual_seed(IMAGE_SEED)
    selected = torch.randperm(len(development), generator=rng)[:COUNT]
    records = []
    for seed in config["seeds"]:
        for arm in fit.MODELS[1:]:
            weights = torch.load(fit.OUTPUT / f"wall_time_{arm}_{seed}.pt", map_location="cpu", weights_only=True)
            model = fit.build(arm, "native", seed).double().eval()
            model.load_state_dict(weights["model"])
            noise = torch.Generator(device="cpu").manual_seed(NOISE_SEED)
            batch, _ = preprocess(development[selected], noise, weights["logit_mean"], weights["logit_std"])
            record = trace(model, batch.double())
            records.append({"arm": arm, "seed": seed, **record})
    result = {"scope": "fixed-weight FP64 replay of first angular branch on 128 development images",
              "selected_development_indices": selected.tolist(), "index_seed": IMAGE_SEED, "noise_seed": NOISE_SEED,
              "rows": records}
    study.write(fit.OUTPUT / "frame_interventions.json", result)


if __name__ == "__main__":
    main()
