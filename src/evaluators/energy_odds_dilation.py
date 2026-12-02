import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

from src.evaluators.energy_tree import split_statistics


GUARD_ENERGY_PER_COORDINATE = 0.05
MAXIMUM_LOG_DILATION = 4.0


def split_dilation(weights, log_dilation, half_child_dimension):
    dilation = np.exp(log_dilation)
    left, right = weights[..., 0], weights[..., 1]
    distance = np.abs(left - right)
    denominator = distance + dilation * (1 - distance)
    lower_factor = dilation / denominator
    higher_factor = (denominator + distance) / (denominator * (1 + distance))
    high_left = left >= right
    ratios = np.stack((np.where(high_left, higher_factor, lower_factor),
                       np.where(high_left, lower_factor, higher_factor)), axis=-1)
    log_ratios = np.log(ratios)
    logdet = log_dilation - 2 * np.log(denominator) + (half_child_dimension - 1) * log_ratios.sum(axis=-1)
    return ratios, log_ratios, logdet


def fit_dilations(state):
    values = []
    for probabilities, log_mean, _, dimension in split_statistics(state):
        weights = np.exp(probabilities)
        guard = expit(log_mean - math.log(GUARD_ENERGY_PER_COORDINATE))

        def loss(parameter):
            return -split_dilation(weights, parameter * guard, dimension)[-1].mean()

        fit = minimize_scalar(loss, method="bounded", bounds=(-MAXIMUM_LOG_DILATION, MAXIMUM_LOG_DILATION),
                              options={"xatol": 1e-7})
        assert fit.success
        values.append(float(fit.x))
    return values


def transform(state, parameters, inverse=False):
    batch, length, features = state.shape
    assert features == 2 and length >= 2 and length == 2**len(parameters)
    energy = np.einsum("bti,bti->bt", state, state, optimize=True)
    pairs = []
    for _ in parameters:
        pair = energy.reshape(batch, -1, 2)
        pairs.append(pair)
        energy = pair.sum(axis=-1)
    root = energy / (length * features)
    source_mean = root
    log_multiplier = np.zeros_like(root)
    logdet = np.zeros(batch)
    by_depth = []
    for depth, (strength, pair) in enumerate(zip(parameters, reversed(pairs))):
        nodes = 2**depth
        descendants = length // nodes
        parent = pair.sum(axis=-1, keepdims=True)
        weights = np.divide(pair, parent, out=np.full_like(pair, 0.5), where=parent > 0)
        if not inverse:
            source_mean = parent[..., 0] / (descendants * features)
        guard = source_mean / (source_mean + GUARD_ENERGY_PER_COORDINATE)
        sign = -1 if inverse else 1
        ratios, log_ratios, partial = split_dilation(weights, sign * strength * guard, descendants * features / 4)
        by_depth.append(partial.sum(axis=-1))
        logdet += by_depth[-1]
        log_multiplier = (log_multiplier[..., None] + log_ratios).reshape(batch, 2 * nodes)
        if inverse:
            source_mean = (2 * source_mean[..., None] * (weights * ratios)).reshape(batch, 2 * nodes)
    return np.exp(0.5 * log_multiplier[..., None]) * state, logdet, np.stack(by_depth, axis=-1)
