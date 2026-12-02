import json
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.jena_wind_dependency_decomposition import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, MARGINAL_COMPONENTS, THREADS, VALIDATION_JITTER_SEED,
    VARIANCE_COMPONENTS, fit_circulant_spectrum, fit_gmm, fit_variance_mixture, fit_whitening,
    gaussian_copula_coordinates, load_development, monthly_bootstrap, scaled_likelihood,
    spectral_whiten, square_radius, whiten,
)
from experiments.stage_e_jena_wind import SHA256, SpectralPreprocessor, jitter
from src.evaluators.energy_odds_dilation import GUARD_ENERGY_PER_COORDINATE, fit_dilations, transform
from src.evaluators.energy_tree import arrange_tokens


OUTPUT = Path(__file__).parent / "results" / "jena_wind_energy_odds_dilation_v1.json"
RADIUS = 16
LAYOUTS = ("chronological", "interleaved", "haar")


def audit():
    random = np.random.default_rng(41372)
    x, y = random.normal(size=(2, 8, 2)), random.normal(size=(3, 8, 2))
    x[1, 2:4] = 0
    y[2] = 0
    parameter = (1.4, -0.75, 2.4)
    forward, ld_forward, _ = transform(x, parameter)
    back_x, ld_inverse, _ = transform(forward, parameter, inverse=True)
    inverse, ld_other, _ = transform(y, parameter, inverse=True)
    restored_y, ld_back, _ = transform(inverse, parameter)
    reconstruction = max(np.max(np.abs(back_x - x)), np.max(np.abs(restored_y - y)))
    reciprocal = max(np.max(np.abs(ld_forward + ld_inverse)), np.max(np.abs(ld_other + ld_back)))
    energy = np.max(np.abs(square_radius(forward.reshape(len(x), -1)) - square_radius(x.reshape(len(x), -1))))
    spacing = 2e-6
    absolute_derivative = []
    for states, direction in ((x, False), (y, True)):
        numerical = []
        for offset in spacing * np.eye(16).reshape(16, 8, 2):
            high, _, _ = transform(states + offset, parameter, inverse=direction)
            low, _, _ = transform(states - offset, parameter, inverse=direction)
            numerical.append(((high - low) / (2 * spacing)).reshape(len(states), -1))
        full = np.stack(numerical, axis=-1)
        sign, reference = np.linalg.slogdet(full)
        _, analytic, _ = transform(states, parameter, inverse=direction)
        absolute_derivative.append(np.max(np.abs(analytic - reference)))
        assert (sign > 0).all()
    error = max(absolute_derivative)
    assert max(reconstruction, reciprocal, energy) < 1e-10 and error < 1e-7, (reconstruction, reciprocal, energy, error)
    return {"roundtrip_max_abs_error": float(reconstruction), "logdet_closure_max_abs_error": float(reciprocal),
            "energy_max_abs_error": float(energy), "fd_logdet_max_abs_error": float(error)}


def investigate(name, train, validation, correction, month, indices):
    dimension = math.prod(validation.shape[1:])
    whitening = fit_whitening(train, "position_channel")
    a = whiten(train, whitening).reshape(train.shape)
    b = whiten(validation, whitening).reshape(validation.shape)
    circulant = fit_circulant_spectrum(a, RADIUS)
    training = spectral_whiten(a, circulant)
    development = spectral_whiten(b, circulant)
    train_power = square_radius(training.reshape(len(training), -1))
    validation_power = square_radius(development.reshape(len(development), -1))
    weight, variance = fit_variance_mixture(train_power, dimension, VARIANCE_COMPONENTS)
    base = scaled_likelihood(validation_power, dimension, weight, variance, whitening[2] + circulant[1]) + correction
    scores = {}
    for layout in LAYOUTS:
        state = arrange_tokens(development, layout)
        parameters = fit_dilations(arrange_tokens(training, layout))
        encoded, logdet, level = transform(state, parameters)
        reconstructed, inverse_ld, _ = transform(encoded, parameters, inverse=True)
        nll = base - logdet / dimension
        scores[layout] = {"nll_nats_per_coordinate": float(nll.mean()), "parameters_by_depth": parameters,
                          "paired_minus_scale_mixture": monthly_bootstrap(nll, base, month, indices),
                          "per_depth_nll_change_from_base": (-level.mean(axis=0) / dimension).tolist(),
                          "validation_roundtrip_max_abs_error": float(np.max(np.abs(reconstructed - state))),
                          "validation_logdet_closure_max_abs_error": float(np.max(np.abs(logdet + inverse_ld))),
                          "window_nll_nats_per_coordinate": nll.tolist()}
        print(name, layout, round(float(nll.mean()), 6), round(float((nll - base).mean()), 6), flush=True)
    return {"base_nll_nats_per_coordinate": float(base.mean()), "layouts": scores}


def main():
    torch.set_num_threads(THREADS)
    windows = load_development()
    preprocessor = SpectralPreprocessor(windows["train"][0])
    states = []
    for period in ("train", "validation"):
        generator = torch.Generator().manual_seed(VALIDATION_JITTER_SEED)
        states.append(preprocessor.forward(jitter(windows[period][0], generator)).double().numpy())
    starts = windows["validation"][1]
    month = starts.astype("datetime64[M]").astype(str)
    count = len(np.unique(month))
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(count, size=(BOOTSTRAP_DRAWS, count))
    train, validation = states
    dimension = math.prod(validation.shape[1:])
    correction = -float(preprocessor.logdet) / dimension
    result = {"sha256": SHA256, "scope": "Train-only explicit-inverse odds dilation on the reused 2014 development year.",
              "settings": {"radius": RADIUS, "train_windows": len(train), "validation_windows": len(validation),
                           "bootstrap_draws": BOOTSTRAP_DRAWS, "jitter_seed_cpu": VALIDATION_JITTER_SEED,
                           "bootstrap_seed": BOOTSTRAP_SEED, "guard_energy_per_coordinate": GUARD_ENERGY_PER_COORDINATE},
              "audit": audit(), "records": {}}
    print(result["audit"], flush=True)
    with threadpool_limits(limits=THREADS):
        result["records"]["spectral_circulant"] = investigate("spectral_circulant", train, validation,
            correction, month, indices)
        marginal = fit_gmm(train.reshape(-1, train.shape[-1]), MARGINAL_COMPONENTS)
        token = -marginal.score_samples(validation.reshape(-1, 2)).reshape(validation.shape[:2]).sum(axis=1) / dimension
        copula_train = gaussian_copula_coordinates(train, marginal)
        copula_validation = gaussian_copula_coordinates(validation, marginal)
        normal_reference = 0.5 * (square_radius(copula_validation.reshape(len(validation), -1)) / dimension + math.log(2 * math.pi))
        result["records"]["copula_circulant"] = investigate("copula_circulant", copula_train, copula_validation,
            correction + token - normal_reference, month, indices)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
