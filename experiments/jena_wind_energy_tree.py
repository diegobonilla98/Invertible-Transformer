import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import gammaln
from threadpoolctl import threadpool_limits

from experiments.jena_wind_dependency_decomposition import (
    BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, MARGINAL_COMPONENTS, THREADS, VALIDATION_JITTER_SEED,
    VARIANCE_COMPONENTS, fit_circulant_spectrum, fit_gmm, fit_variance_mixture, fit_whitening,
    gaussian_copula_coordinates, load_development, monthly_bootstrap, scaled_likelihood,
    spectral_whiten, square_radius, whiten,
)
from experiments.stage_e_jena_wind import SHA256, SpectralPreprocessor, jitter
from src.evaluators.energy_tree import CONTROLS, arrange_tokens, fit_tree, log_ratio, split_statistics


OUTPUT = Path(__file__).parent / "results" / "jena_wind_energy_tree_v1.json"
LAYOUTS = ("chronological", "interleaved", "haar")
RADIUS = 16


def audit_beta_factorization():
    rng = np.random.default_rng(5153)
    sample = rng.normal(size=(64, 16, 2))
    branches = split_statistics(sample)
    alternative = 0.53
    fitted = []
    for _, _, _, reference in branches:
        fitted.append((np.zeros(0), np.zeros(0), np.full((1, 2), alternative * reference)))
    estimated = log_ratio(branches, fitted).sum(axis=1)
    energy = (sample**2).sum(axis=-1)
    dimension = sample.shape[-2]
    log_fraction = np.log(energy / energy.sum(axis=-1, keepdims=True))
    expected = gammaln(dimension * alternative) - dimension * gammaln(alternative) - gammaln(dimension)
    expected += (alternative - 1) * log_fraction.sum(axis=-1)
    log_ratio_error = np.max(np.abs(estimated - expected))
    haar_error = np.max(np.abs((arrange_tokens(sample, "haar")**2).sum(axis=(-2, -1)) - energy.sum(axis=-1)))
    assert max(log_ratio_error, haar_error) < 1e-10
    return {"direct_dirichlet_log_ratio_max_abs_error": float(log_ratio_error),
            "haar_energy_max_abs_error": float(haar_error)}


def analyze_tree(name, train, validation, correction, month, indices):
    dimension = math.prod(validation.shape[1:])
    train_power = square_radius(train.reshape(len(train), -1))
    validation_power = square_radius(validation.reshape(len(validation), -1))
    weight, variance = fit_variance_mixture(train_power, dimension, VARIANCE_COMPONENTS)
    base = scaled_likelihood(validation_power, dimension, weight, variance, 0) + correction
    scores = {}
    for layout in LAYOUTS:
        train_branches = split_statistics(arrange_tokens(train, layout))
        eval_branches = split_statistics(arrange_tokens(validation, layout))
        row = {}
        previous = base
        for control in CONTROLS:
            fitted = fit_tree(train_branches, control)
            delta = -log_ratio(eval_branches, fitted) / dimension
            nll = base + delta.sum(axis=1)
            assert np.isfinite(nll).all()
            row[control] = {"nll_nats_per_coordinate": float(nll.mean()),
                            "paired_minus_scale_mixture": monthly_bootstrap(nll, base, month, indices),
                            "paired_minus_previous": monthly_bootstrap(nll, previous, month, indices),
                            "per_depth_nll_change_from_base": delta.mean(axis=0).tolist(),
                            "window_nll_nats_per_coordinate": nll.tolist()}
            previous = nll
            print(name, layout, control, round(float(nll.mean()), 6),
                  round(float(delta.sum(axis=1).mean()), 6), flush=True)
        scores[layout] = row
    return {"base_nll_nats_per_coordinate": float(base.mean()), "base_window_nll_nats_per_coordinate": base.tolist(),
            "base_radial_weights": weight.tolist(), "base_radial_variances": variance.tolist(), "layouts": scores}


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
    preprocessor_correction = -float(preprocessor.logdet) / dimension
    result = {"sha256": SHA256, "scope": "Train-only energy split diagnostics on the reused 2014 development year.",
              "settings": {"radius": RADIUS, "train_windows": len(train), "validation_windows": len(validation),
                           "bootstrap_draws": BOOTSTRAP_DRAWS, "jitter_seed_cpu": VALIDATION_JITTER_SEED,
                           "bootstrap_seed": BOOTSTRAP_SEED},
              "validation_window_starts": starts.astype(str).tolist(), "audit": audit_beta_factorization(), "records": {}}
    print(result["audit"], flush=True)
    with threadpool_limits(limits=THREADS):
        slots = fit_whitening(train, "position_channel")
        x = whiten(train, slots).reshape(train.shape)
        y = whiten(validation, slots).reshape(validation.shape)
        result["records"]["spectral_position"] = analyze_tree("spectral_position", x, y,
            preprocessor_correction - slots[2] / dimension, month, indices)
        spatial = fit_circulant_spectrum(x, RADIUS)
        a = spectral_whiten(x, spatial)
        b = spectral_whiten(y, spatial)
        result["records"]["spectral_circulant"] = analyze_tree("spectral_circulant", a, b,
            preprocessor_correction - (slots[2] + spatial[1]) / dimension, month, indices)
        marginal = fit_gmm(train.reshape(-1, train.shape[-1]), MARGINAL_COMPONENTS)
        token = -marginal.score_samples(validation.reshape(-1, 2)).reshape(validation.shape[:2]).sum(axis=1) / dimension
        copula_train = gaussian_copula_coordinates(train, marginal)
        copula_validation = gaussian_copula_coordinates(validation, marginal)
        normal_reference = 0.5 * (square_radius(copula_validation.reshape(len(validation), -1)) / dimension + math.log(2 * math.pi))
        slots = fit_whitening(copula_train, "position_channel")
        x = whiten(copula_train, slots).reshape(train.shape)
        y = whiten(copula_validation, slots).reshape(validation.shape)
        spatial = fit_circulant_spectrum(x, RADIUS)
        a = spectral_whiten(x, spatial)
        b = spectral_whiten(y, spatial)
        correction = preprocessor_correction + token - normal_reference - (slots[2] + spatial[1]) / dimension
        result["records"]["copula_circulant"] = analyze_tree("copula_circulant", a, b, correction, month, indices)
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
