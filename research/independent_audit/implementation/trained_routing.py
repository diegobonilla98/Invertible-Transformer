import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments import zebrafish_independent_phase_development as experiment
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from src.candidates.attention_kernel import two_harmonics
from src.candidates.coherent_phase_ordered import ordered_remote_attention


OUTPUT = Path(__file__).with_name("trained_routing.json")
ARM = "relative_addon"
TRAIN_WINDOWS = 1024
BATCH_SIZE = 128


def load_model(seed, bundle):
    model, prior = experiment.build(ARM, seed, bundle)
    checkpoint = experiment.ROOT / f"updates_{ARM}_{seed}.pt"
    model.correction.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model, prior


def signatures(layer, states):
    left, right = states.unflatten(-2, (-1, 2)).unbind(-2)
    mean = (left + right) / math.sqrt(2)
    detail = (left - right) / math.sqrt(2 * layer.detail_scale)
    energy = detail.square().sum(-1) / 2
    _, window, signature = layer._mean_fields(mean, energy / (1 + energy))
    return window, signature


def explicit_weights(layer, signature, fixed=None):
    magnitude = signature.square().sum(-1, keepdim=True)
    position = two_harmonics(signature)
    route = torch.cat((magnitude if fixed is None else fixed.expand_as(magnitude), position), -1)
    values = torch.cat((signature, magnitude, position), -1)
    payload = layer._project(values, layer.value).tanh().unflatten(-1, (2, layer.width)).transpose(-3, -2)
    packed = layer._project(route, layer.query_key).tanh().unflatten(-1, (2, 2, layer.width))
    query, key = [part.transpose(-3, -2) for part in packed.unbind(-3)]
    q, k = [v / torch.sqrt(.25 + v.square().sum(-1, keepdim=True)) for v in (query, key)]
    dots = 1 + .8 * (q @ k.mT)
    indices = torch.arange(signature.shape[-2])
    differences = indices[:, None] - indices[None, :]
    signed = torch.stack((differences, -differences))
    kernel = torch.where(signed > 0, dots, 0)
    denominator = kernel.sum(-1, keepdim=True)
    kernel /= torch.where(denominator > 0, denominator, 1)
    weights = (1 - layer.neighbor_weight) * kernel + layer.neighbor_weight * (signed == 1)
    actual = ordered_remote_attention(query, key, payload, order=layer.order, neighbor_weight=layer.neighbor_weight)
    torch.testing.assert_close(weights @ payload, actual, atol=1e-12, rtol=1e-12)
    return weights, payload


def rotated_pairs(states):
    pairs = states.unflatten(-2, (-1, 2))
    angles = 1.1 + torch.arange(pairs.shape[-3], dtype=states.dtype) * 1.913
    perpendicular = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1)
    return (angles.cos()[:, None, None] * pairs + angles.sin()[:, None, None] * perpendicular).flatten(-3, -2)


def layer_inputs(model, states):
    current = states / model.scale
    for wrapper in model.correction.layers:
        yield wrapper.transport, current[..., 1:-1, :] if wrapper.shifted else current
        current = wrapper(current)[0]


def fixed_projection(layer, fixed):
    project = layer._project

    def project_static(inputs, linear):
        if linear is layer.query_key:
            magnitude = fixed.expand_as(inputs[..., :1])
            inputs = torch.cat((magnitude, inputs[..., 1:]), dim=-1)
        return project(inputs, linear)

    return project_static


def balanced_effect(losses, split):
    cells = {}
    for name in np.unique(split.trial_ids):
        rows = split.trial_ids == name
        first = np.flatnonzero(rows)[0]
        cell = (int(split.group_sizes[first]), str(split.illuminations[first]))
        cells.setdefault(cell, []).append(float(losses[rows].mean()))
    return float(np.mean([np.mean(trials) for trials in cells.values()]))


def losses(model, prior, states):
    values = []
    for batch in states.split(BATCH_SIZE):
        latent, determinant = model(batch)
        values.append(-(prior.log_density(latent) + determinant) / fit.TOKENS)
    return torch.cat(values).numpy()


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.manual_seed(743027)
    bundle = fit.read_bundle()
    train = fit.jitter(data.load_split("train").velocities, "train")
    points = np.linspace(0, len(train) - 1, TRAIN_WINDOWS, dtype=int)
    train = train[points]
    development = data.load_split("development")
    states = fit.jitter(development.velocities, "development")
    saved = np.load(experiment.ROOT / "development_scores.npz", allow_pickle=False)
    results = {}
    for seed_index, seed in enumerate(fit.SEEDS):
        model, prior = load_model(seed, bundle)
        fixed_values = []
        for layer, batch in layer_inputs(model, train):
            _, signature = signatures(layer, batch)
            fixed_values.append(signature.square().sum(-1, keepdim=True).mean(dim=0))
        initial = losses(model, prior, states)
        stats = []
        for index, (layer, batch) in enumerate(layer_inputs(model, states)):
            window, signature = signatures(layer, batch)
            rotated = signatures(layer, rotated_pairs(batch))[1]
            weights, payload = explicit_weights(layer, signature)
            angular_weights, angular_payload = explicit_weights(layer, rotated)
            static_weights, _ = explicit_weights(layer, signature, fixed_values[index])
            row_change = (weights - static_weights).abs().sum(dim=-1) / 2
            stats.append({"plateau_fraction": float((window == 1).double().mean()),
                          "inactive_fraction": float((window == 0).double().mean()),
                          "maximum_weight_change_after_rotation": float((angular_weights - weights).abs().max()),
                          "payload_rms_change_after_rotation": float((angular_payload - payload).square().mean().sqrt()),
                          "mean_row_total_variation_after_freeze_including_empty": float(row_change.mean()),
                          "max_row_total_variation_after_freeze": float(row_change.max()),
                          "training_means": fixed_values[index].flatten().tolist()})
        for wrapper, mean in zip(model.correction.layers, fixed_values, strict=True):
            wrapper.transport._project = fixed_projection(wrapper.transport, mean)
        modified = losses(model, prior, states)
        latent, ld = model(states[:12])
        recovered, ild = model.inverse(latent)
        independent = torch.randn(latent.shape, dtype=torch.float64)
        proposed, backward = model.inverse(independent)
        replay, direct = model(proposed)
        closure = max(float((states[:12] - recovered).abs().max()), float((replay - independent).abs().max()),
                      float((ld + ild).abs().max()), float((direct + backward).abs().max()))
        error = float(np.abs(initial - saved["updates__relative_addon"][seed_index]).max())
        assert error < 1e-10 and closure < 1e-10
        assert max(row["maximum_weight_change_after_rotation"] for row in stats) < 1e-11
        results[seed] = {"balanced_native_nll": balanced_effect(initial, development),
                         "balanced_frozen_minus_native_nll": balanced_effect(modified - initial, development),
                         "max_window_replay_error": error, "static_router_closure": closure, "layers": stats}
        print(seed, results[seed]["balanced_frozen_minus_native_nll"], flush=True)
    gap = saved["updates__relative_addon"] - saved["updates__pre_temporal"]
    relative = saved["updates__relative_addon"] - saved["updates__marginal_addon"]
    result = {"torch": str(torch.__version__), "train_windows_for_constants": len(train), "development_windows": len(states),
              "seeds": results, "mean_frozen_minus_native": float(np.mean([v["balanced_frozen_minus_native_nll"]
                                                                           for v in results.values()])),
              "archived_relative_minus_pre_temporal": balanced_effect(gap.mean(0), development),
              "archived_relative_minus_marginal": balanced_effect(relative.mean(0), development)}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
