import json
import math
from pathlib import Path

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss
from torch import nn

from src.candidates.coherent_relative_phase import relative_detail_edge


OUTPUT = Path(__file__).parent / "results" / "relative_topology_switching_v1.json"
PLANES = 32
DEPTH = 5
LIMIT = 1.6
UNIT_GAIN = 1 / (2 * math.sqrt(2))
UPDATES, TRAIN, HELD, BATCH = 360, 8192, 8192, 128
SEEDS = (5261, 5279, 5281)
LAYOUTS = {"nearest": ("near0", "near1", "near0", "near1", "near0"),
           "static": (16, 16, 8, 4, 2), "routed": (16, 17, 8, 4, 2)}
TEACHER_WEIGHTS = np.array([[[1.5, .42], [0., 0.], [.08, .68], [0., 0.]],
                            [[0., 0.], [.50, -1.35], [0., 0.], [.66, .16]]])


def matching(layout):
    indices = np.arange(PLANES)
    if layout == "near0" or layout == "near1":
        left = indices[:PLANES - 1:2] if layout == "near0" else indices[1:PLANES - 1:2]
        return left, left + 1
    right = indices ^ layout
    first = indices < right
    return indices[first], right[first]


def descriptors(context):
    support = np.clip((np.column_stack((context[:, 0], -context[:, 0])) - .18) / .42, 0, 1)
    gate = support**2 * (3 - 2 * support)
    return np.concatenate((gate, gate * context[:, 1:2]), axis=1)


def teacher_centers(features):
    code = np.einsum("bf,efk->bek", features, TEACHER_WEIGHTS)
    center = LIMIT * UNIT_GAIN * code / np.sqrt(1 + np.sum(code**2, axis=-1, keepdims=True))
    return center[..., 0] + 1j * center[..., 1]


def aperture(rng, size):
    context = rng.uniform(-1, 1, (size, 2))
    state = np.exp(1j * rng.uniform(-np.pi, np.pi, (size, PLANES)))
    return descriptors(context), state, context[:, 0]


def sample_teacher(seed, size):
    rng = np.random.default_rng(seed)
    recovered, uniform, switch = aperture(rng, size)
    _, independent, _ = aperture(rng, size)
    centers = teacher_centers(recovered)
    observed = uniform.copy()
    truth = np.zeros(size)
    for column, stride in enumerate((16, 17)):
        left, right = matching(stride)
        center = centers[:, column, None]
        phase = np.angle(1 + center * np.conj(observed[:, left]) * observed[:, right])
        turn = np.exp(1j * phase)
        observed[:, left] *= turn
        observed[:, right] *= np.conj(turn)
        difference = observed[:, left] * np.conj(observed[:, right])
        truth += np.sum(np.log1p(-np.abs(center)**2) - 2 * np.log(np.abs(1 - np.conj(center) * difference)), axis=-1)
    observed = np.stack((observed.real, observed.imag), axis=-1)
    independent = np.stack((independent.real, independent.imag), axis=-1)
    return tuple(torch.from_numpy(value) for value in (recovered, observed, independent, truth, switch))


class ExactAngleStack(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(DEPTH, 4, 2, dtype=torch.float64))
        for index, layout in enumerate(LAYOUTS[mode]):
            left, right = matching(layout)
            self.register_buffer(f"left_{index}", torch.tensor(left, dtype=torch.long))
            self.register_buffer(f"right_{index}", torch.tensor(right, dtype=torch.long))

    def transform(self, state, features, direction, per_layer=False):
        codes = torch.einsum("bf,lfk->blk", features, self.weights)
        centers = LIMIT * codes / (1 + codes.square().sum(-1, keepdim=True)).sqrt()
        indexes = range(DEPTH) if direction == 1 else range(DEPTH - 1, -1, -1)
        slopes = []
        for index in indexes:
            left, right = getattr(self, f"left_{index}"), getattr(self, f"right_{index}")
            shifted_left, shifted_right, logdet = relative_detail_edge(
                state[:, left], state[:, right], centers[:, index, None, :], direction)
            state = state.index_copy(1, left, shifted_left).index_copy(1, right, shifted_right)
            slopes.append(logdet if per_layer else logdet.sum(-1))
        return (state, slopes) if per_layer else (state, torch.stack(slopes).sum(0))


def optimize(model, features, data, seed):
    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.036)
    for _ in range(UPDATES):
        indexes = torch.randint(len(data), (BATCH,), generator=generator)
        _, score = model.transform(data[indexes], features[indexes], -1)
        loss = -score.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def groups(values, switch):
    masks = {"all": torch.ones_like(switch, dtype=torch.bool), "straight": switch > .18,
             "switched": switch < -.18, "inactive": switch.abs() <= .18}
    return {key: {"mean": float(values[mask].mean()), "se": float(values[mask].std() / mask.sum().sqrt()),
                  "cases": int(mask.sum())}
            for key, mask in masks.items()}


def population_floors():
    axis, weight = leggauss(48)
    intervals = ((-1., -.60), (-.60, -.18), (-.18, .18), (.18, .60), (.60, 1.))
    switch_axis = np.concatenate([(low + high + (high - low) * axis) / 2 for low, high in intervals])
    switch_weight = np.concatenate([(high - low) * weight / 2 for low, high in intervals])
    x, y = np.meshgrid(switch_axis, axis, indexing="ij")
    context = np.column_stack((x.ravel(), y.ravel()))
    center = teacher_centers(descriptors(context))
    entropy = -PLANES / 2 * np.log1p(-np.abs(center)**2)
    each = np.sum(entropy.reshape(len(switch_axis), len(axis), 2) * switch_weight[:, None, None] *
                  weight[None, :, None], axis=(0, 1)) / 4
    return {"nearest": float(each.sum()), "static": float(each[1]), "routed": 0.}


@torch.no_grad()
def evaluate(model, held):
    features, observed, independent, truth, switch = held
    fit_scores, uniforms = [], []
    for start in range(0, len(features), 512):
        index = slice(start, start + 512)
        _, score = model.transform(observed[index], features[index], -1)
        _, uniform_score = model.transform(independent[index], features[index], -1)
        fit_scores.append(score)
        uniforms.append(uniform_score)
    fit = torch.cat(fit_scores)
    uniform = torch.cat(uniforms)
    first, first_ld = model.transform(independent[:64], features[:64], 1)
    second, second_ld = model.transform(first, features[:64], -1)
    third, third_ld = model.transform(observed[:64], features[:64], -1)
    fourth, fourth_ld = model.transform(third, features[:64], 1)
    return {"held_excess_nats_per_sequence": groups(truth - fit, switch),
            "target_minus_uniform_expected_log_density": groups(fit - uniform, switch),
            "state_closure": max(float((second - independent[:64]).abs().max()), float((fourth - observed[:64]).abs().max())),
            "logdet_closure": max(float((first_ld + second_ld).abs().max()), float((third_ld + fourth_ld).abs().max())),
            "weights": model.weights.tolist()}


def verify_light_cones(model, features, data, mode):
    angle = torch.atan2(data[0, :, 1], data[0, :, 0]).requires_grad_()

    def terms(theta):
        inputs = torch.stack((theta.cos(), theta.sin()), dim=-1)[None]
        return tuple(layer.flatten() for layer in model.transform(inputs, features[:1], -1, per_layer=True)[1])

    jacobians = torch.autograd.functional.jacobian(terms, angle, vectorize=True)
    support = np.eye(PLANES, dtype=bool)
    errors = []
    for index, jacobian in zip(range(DEPTH - 1, -1, -1), jacobians, strict=True):
        left, right = matching(LAYOUTS[mode][index])
        combined = support[left] | support[right]
        outside = jacobian[~torch.from_numpy(combined)]
        if outside.numel():
            errors.append(float(outside.abs().max()))
        support = support.copy()
        support[left], support[right] = combined, combined
    return max(errors, default=0.)


def main():
    torch.set_num_threads(1)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    floors = population_floors()
    result = {"scope": "conditional Haar base, 32 positive unit-radius planes, two prescribed distant matching templates",
              "orientation": "sequence scores relative to angular Haar", "depth": DEPTH, "layouts": LAYOUTS,
              "train": TRAIN, "held": HELD, "updates": UPDATES, "batch": BATCH, "parameters": DEPTH * 8,
              "population_best_excess_nats_per_sequence": floors, "fits": {}}
    for seed in SEEDS:
        features, train, _, _, _ = sample_teacher(seed, TRAIN)
        held = sample_teacher(seed + 71113, HELD)
        fits = {}
        for mode in LAYOUTS:
            model = ExactAngleStack(mode)
            optimize(model, features, train, seed + 1003)
            outcome = evaluate(model, held)
            outcome["max_gradient_outside_predicted_inverse_cones"] = verify_light_cones(model, features, train, mode)
            fits[mode] = outcome
            print(seed, mode, outcome["held_excess_nats_per_sequence"]["all"], flush=True)
        result["fits"][seed] = fits
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
