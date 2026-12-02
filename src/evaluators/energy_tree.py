import math

import numpy as np
from scipy.special import betaln


CONTROLS = ("depth", "parent_energy", "parent_energy_and_angle")


def arrange_tokens(state, layout):
    length = state.shape[1]
    assert length & (length - 1) == 0
    if layout == "chronological":
        return state
    if layout == "interleaved":
        stride = min(8, length)
        phase = np.arange(length).reshape(stride, length // stride).T.reshape(-1)
        return state[:, phase]
    assert layout == "haar"
    pieces = []
    current = state
    for _ in range(int(math.log2(length))):
        even, odd = current[:, ::2], current[:, 1::2]
        pieces.append((even - odd) / math.sqrt(2))
        current = (even + odd) / math.sqrt(2)
    return np.concatenate((current, *reversed(pieces)), axis=1)


def split_statistics(state):
    examples, length, channels = state.shape
    assert channels == 2 and length & (length - 1) == 0 and length >= 2
    energy = np.einsum("bti,bti->bt", state, state)
    assert np.min(energy) > 0
    angle = (state[..., 0]**2 - state[..., 1]**2) / energy
    branches = []
    for depth in range(int(math.log2(length))):
        parents = 2**depth
        energy_pair = energy.reshape(examples, parents, 2, -1).sum(axis=-1)
        direction_pair = angle.reshape(examples, parents, 2, -1).mean(axis=-1)
        total = energy_pair.sum(axis=-1)
        log_probabilities = np.log(energy_pair) - np.log(total)[..., None]
        energy_context = np.log(total / (channels * length / parents))
        direction_context = direction_pair[..., 0] - direction_pair[..., 1]
        reference_alpha = channels * length / (4 * parents)
        branches.append((log_probabilities, energy_context, direction_context, reference_alpha))
    return branches


def beta_parameters(prop, default):
    if len(prop) < 20:
        return default
    sample = prop.mean()
    variance = prop.var()
    concentration = np.clip(sample * (1 - sample) / max(variance, 1e-10) - 1, 0.1, 1000)
    return np.maximum(0.03, concentration * np.array([sample, 1 - sample]))


def beta_log_density(log_pair, alpha):
    return ((alpha - 1) * log_pair).sum(axis=-1) - betaln(alpha[..., 0], alpha[..., 1])


def context_assignments(energy, direction, energy_edges, direction_edges):
    energy_bin = np.searchsorted(energy_edges, energy)
    direction_bin = np.searchsorted(direction_edges, direction)
    return energy_bin * (len(direction_edges) + 1) + direction_bin


def fit_tree(branches, control):
    assert control in CONTROLS
    parts = []
    for log_pair, energy, direction, reference in branches:
        energy_edges = np.quantile(energy, [0.25, 0.5, 0.75]) if control != "depth" else np.zeros(0)
        direction_edges = np.quantile(direction, [0.25, 0.5, 0.75]) if control == CONTROLS[-1] else np.zeros(0)
        group = context_assignments(energy, direction, energy_edges, direction_edges)
        prop = np.exp(log_pair[..., 0])
        fit_all = beta_parameters(prop.reshape(-1), np.array([reference, reference]))
        fit_groups = [beta_parameters(prop[group == k], fit_all)
                      for k in range((len(energy_edges) + 1) * (len(direction_edges) + 1))]
        parts.append((energy_edges, direction_edges, np.stack(fit_groups)))
    return parts


def log_ratio(branches, fitted):
    ratios = []
    for (log_pair, energy, direction, reference), (energy_edges, direction_edges, parameters) in zip(branches, fitted):
        group = context_assignments(energy, direction, energy_edges, direction_edges)
        baseline = beta_log_density(log_pair, np.array([reference, reference]))
        learned = beta_log_density(log_pair, parameters[group])
        ratios.append((learned - baseline).sum(axis=1))
    return np.stack(ratios, axis=1)
