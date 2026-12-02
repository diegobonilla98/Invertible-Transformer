import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from experiments.stage_e_jena_wind import SpectralPreprocessor, jitter, load_windows


OUTPUT = Path(__file__).parent / "results" / "jena_wind_radius_diagnostic.json"
COMPONENTS = (1, 2, 4, 8, 16)
ITERATIONS = 200


def scaled_likelihood(power, dimension, weights, variances, correction):
    logits = -0.5 * (dimension * np.log(2 * np.pi * variances) + power[:, None] / variances) + np.log(weights)
    return -(logsumexp(logits, axis=-1) + correction) / dimension


def fit(power, dimension, components):
    weights = np.full(components, 1 / components)
    probabilities = (np.arange(components) + 0.5) / components
    variances = np.quantile(power / dimension, probabilities)
    for _ in range(ITERATIONS):
        value = -0.5 * (dimension * np.log(variances) + power[:, None] / variances) + np.log(weights)
        assignment = np.exp(value - logsumexp(value, axis=-1, keepdims=True))
        counts = assignment.sum(axis=0).clip(min=1e-10)
        weights = counts / counts.sum()
        variances = (assignment * power[:, None]).sum(axis=0) / (dimension * counts)
        variances = variances.clip(min=1e-6)
    return weights, variances


def main():
    torch.set_num_threads(2)
    windows, metadata = load_windows()
    preprocessor = SpectralPreprocessor(windows["train"][0])
    correction = float(preprocessor.logdet)
    dimension = math.prod(windows["train"][0].shape[-2:])
    values, states = {}, {}
    for name in ("train", "validation"):
        rng = torch.Generator().manual_seed(7783)
        state = preprocessor.forward(jitter(windows[name][0], rng))
        states[name] = state.numpy().reshape(-1, 2)
        values[name] = state.square().sum(dim=(-2, -1)).double().numpy()
    scores = []
    for count in COMPONENTS:
        weight, variance = fit(values["train"], dimension, count)
        metric = {name: float(scaled_likelihood(power, dimension, weight, variance, correction).mean())
                  for name, power in values.items()}
        scores.append({"components": count, "weights": weight.tolist(), "variances": variance.tolist(),
                       "nll_nats_per_coord": metric})
    one = np.ones(1)
    gaussian = {name: float(scaled_likelihood(power, dimension, one, one, correction).mean())
                for name, power in values.items()}
    rng = np.random.default_rng(4139)
    training = states["train"][rng.choice(len(states["train"]), 65536, replace=False)]
    token_scores = []
    with threadpool_limits(limits=2):
        for count in (2, 8, 16):
            start = perf_counter()
            model = GaussianMixture(count, covariance_type="full", max_iter=160, tol=1e-4,
                                    random_state=4139, reg_covar=1e-5).fit(training)
            metric = {"train_subsample": float(-model.score(training) / 2 - correction / dimension),
                      "validation": float(-model.score(states["validation"]) / 2 - correction / dimension)}
            token_scores.append({"components": count, "nll_nats_per_coord": metric, "converged": bool(model.converged_),
                                 "iterations": int(model.n_iter_), "seconds": perf_counter() - start})
    result = {"dataset": metadata, "gaussian_nll_nats_per_coord": gaussian, "dimension": dimension,
              "variance_quantiles": {name: np.quantile(power / dimension, [0.01, 0.1, 0.5, 0.9, 0.99]).tolist()
                                     for name, power in values.items()}, "radial_mixtures": scores,
              "independent_token_full_covariance_mixtures": token_scores}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(gaussian, [(row["components"], row["nll_nats_per_coord"]) for row in scores])
    print(token_scores)


if __name__ == "__main__":
    main()
