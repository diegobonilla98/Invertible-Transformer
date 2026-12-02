import hashlib
import json
import math
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from scipy.linalg import block_diag, solve_triangular
from scipy.special import log_ndtr, logsumexp, ndtri_exp
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from experiments.jena_wind_radius_diagnostic import fit as fit_variance_mixture
from experiments.jena_wind_radius_diagnostic import scaled_likelihood
from experiments.stage_e_jena_wind import ARCHIVE, CONFIG, SHA256, SpectralPreprocessor, jitter


OUTPUT = Path(__file__).parent / "results" / "jena_wind_dependency_decomposition_v1.json"
SPECTRAL_MODES = ("isotropic", "shared_channel", "position_channel", "lag4", "lag16", "local_block8",
                  "interleaved_block8", "dense")
VARIANCE_COMPONENTS = 16
MARGINAL_SEED = 4139
MARGINAL_SAMPLE = 65536
MARGINAL_COMPONENTS = 8
COVARIANCE_SHRINKAGE = 0.02
VALIDATION_JITTER_SEED = 7783
THREADS = 2
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 33271


def load_development():
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA256
    with ZipFile(ARCHIVE) as archive, archive.open("jena_climate_2009_2016.csv") as stream:
        table = pd.read_csv(stream, usecols=["Date Time", "wv (m/s)", "wd (deg)"])
    time = pd.to_datetime(table["Date Time"], format="%d.%m.%Y %H:%M:%S")
    training_start, validation_start, validation_end = CONFIG["borders"][:3]
    development = (time >= training_start) & (time < validation_end)
    timestamps = time[development].reset_index(drop=True)
    minutes = timestamps.to_numpy(dtype="datetime64[m]").astype(np.int64)
    speed = table.loc[development, "wv (m/s)"].to_numpy(dtype=np.float64)
    degrees = table.loc[development, "wd (deg)"].to_numpy(dtype=np.float64)
    valid = np.isfinite(speed) & (speed >= 0) & np.isfinite(degrees) & (degrees >= 0) & (degrees <= 360)
    direction = np.deg2rad(degrees)
    wind = np.column_stack((speed * np.cos(direction), speed * np.sin(direction)))
    absolute_times = timestamps.to_numpy()
    steps = np.arange(CONFIG["length"])
    data = {}
    settings = (("train", training_start, validation_start, CONFIG["train_stride"]),
                ("validation", validation_start, validation_end, len(steps)))
    for name, start, end, stride in settings:
        candidates = np.flatnonzero((timestamps >= start) & (timestamps < end))
        positions = candidates[:len(candidates) - len(steps) + 1:stride]
        indices = positions[:, None] + steps
        good = valid[indices].all(axis=-1) & (np.diff(minutes[indices], axis=-1) == 10).all(axis=-1)
        good &= absolute_times[indices[:, -1]] < np.datetime64(end)
        indices = indices[good]
        if name == "validation":
            assert (indices[1:, 0] > indices[:-1, -1]).all()
        starts = absolute_times[indices[:, 0]]
        windows = torch.from_numpy(wind[indices]).float()
        data[name] = windows, starts
    assert len(data["train"][0]) == 8206 and len(data["validation"][0]) == 408
    return data


def fit_whitening(state, mode):
    examples, length, channels = state.shape
    if mode in ("isotropic", "shared_channel"):
        sample = state.reshape(-1, channels)
        center = sample.mean(axis=0)
        residual = sample - center
        covariance = residual.T @ residual / len(sample)
        if mode == "isotropic":
            covariance = np.eye(channels) * np.trace(covariance) / channels
        center = np.tile(center, length)
        covariance = block_diag(*([covariance] * length))
        shrinkage_target = covariance
    else:
        flat = state.reshape(examples, -1)
        center = flat.mean(axis=0)
        residual = flat - center
        full = residual.T @ residual / examples
        position = block_diag(*(full[i:i + channels, i:i + channels] for i in range(0, length * channels, channels)))
        covariance = position if mode == "position_channel" else full
        slots = np.repeat(np.arange(length), channels)
        if mode.startswith("lag"):
            radius = int(mode.removeprefix("lag"))
            distance = np.abs(slots[:, None] - slots)
            covariance = covariance * np.maximum(0, 1 - distance / (radius + 1))
        if mode.endswith("_block8"):
            assert length % 8 == 0
            groups = slots // 8 if mode == "local_block8" else slots % (length // 8)
            covariance = covariance * (groups[:, None] == groups[None, :])
        shrinkage_target = position
    covariance = (1 - COVARIANCE_SHRINKAGE) * covariance + COVARIANCE_SHRINKAGE * shrinkage_target
    lower = np.linalg.cholesky(covariance)
    logdet = -np.log(np.diag(lower)).sum()
    return center, lower, float(logdet)


def whiten(state, fitted):
    center, lower, _ = fitted
    flat = state.reshape(len(state), -1)
    return solve_triangular(lower, (flat - center).T, lower=True, check_finite=False).T


def square_radius(state):
    return np.einsum("ni,ni->n", state, state)


def fit_circulant_spectrum(state, radius):
    examples, length, channels = state.shape
    transformed = np.fft.fft(state, axis=1, norm="ortho")
    empirical = np.einsum("bfi,bfj->fij", transformed, transformed.conj(), optimize=True) / examples
    lag_blocks = np.fft.ifft(empirical, axis=0).real
    positions = np.arange(length)
    if radius is not None:
        assert 2 * radius < length
        distance = np.minimum(positions, length - positions)
        taper = np.maximum(0, 1 - distance / (radius + 1))
        lag_blocks *= taper[:, None, None]
    lag_blocks *= 1 - COVARIANCE_SHRINKAGE
    lag_blocks[0] += COVARIANCE_SHRINKAGE * np.eye(channels)
    block_spectrum = np.fft.fft(lag_blocks, axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(block_spectrum)
    assert eigenvalues.min() > 0
    inverse_square_root = (eigenvectors * eigenvalues[:, None, :]**-0.5) @ eigenvectors.conj().swapaxes(-2, -1)
    return inverse_square_root, float(-0.5 * np.log(eigenvalues).sum()), lag_blocks


def spectral_whiten(state, fitted):
    inverse_square_root, _, _ = fitted
    spectrum = np.fft.fft(state, axis=1, norm="ortho")
    whitened = np.einsum("fij,bfj->bfi", inverse_square_root, spectrum, optimize=True)
    return np.fft.ifft(whitened, axis=1, norm="ortho").real


def audit_circulant_whitening():
    rng = np.random.default_rng(5501)
    x = rng.normal(size=(64, 10, 2))
    x += 0.3 * np.roll(x, 1, axis=1)
    x[:, :, 1] += 0.2 * np.roll(x[:, :, 0], -2, axis=1)
    fitted = fit_circulant_spectrum(x, 3)
    root, logdet, lags = fitted
    positions = np.arange(x.shape[-2])
    absolute = (positions[:, None] - positions[None, :]) % len(positions)
    covariance = lags[absolute].transpose(0, 2, 1, 3).reshape(2 * len(positions), 2 * len(positions))
    lower = np.linalg.cholesky(covariance)
    reference = whiten(x, (np.zeros(covariance.shape[0]), lower, None))
    actual = spectral_whiten(x, fitted)
    power_error = np.max(np.abs(square_radius(reference) - square_radius(actual.reshape(len(x), -1))))
    determinant_error = abs(logdet + np.log(np.diag(lower)).sum())
    actual_freq = np.fft.fft(actual, axis=1, norm="ortho")
    reconstructed_freq = np.linalg.solve(root[None], actual_freq[..., None])[..., 0]
    reconstructed = np.fft.ifft(reconstructed_freq, axis=1, norm="ortho").real
    roundtrip_error = np.max(np.abs(x - reconstructed))
    assert max(power_error, determinant_error, roundtrip_error) < 1e-10
    return {"power_max_abs_error": float(power_error), "logdet_abs_error": float(determinant_error),
            "roundtrip_max_abs_error": float(roundtrip_error)}


def fit_gmm(state, components):
    rng = np.random.default_rng(MARGINAL_SEED)
    rows = rng.choice(len(state), min(len(state), MARGINAL_SAMPLE), replace=False)
    return GaussianMixture(components, covariance_type="full", max_iter=160, tol=1e-4,
                           random_state=MARGINAL_SEED, reg_covar=1e-5).fit(state[rows])


def normal_quantile(log_weights, standard):
    lower = logsumexp(log_weights + log_ndtr(standard), axis=1)
    upper = logsumexp(log_weights + log_ndtr(-standard), axis=1)
    return np.where(lower < upper, ndtri_exp(lower), -ndtri_exp(upper))


def gaussian_copula_coordinates(state, marginal):
    flat = state.reshape(-1, state.shape[-1])
    log_weights = np.log(marginal.weights_)
    variances = marginal.covariances_[:, 0, 0]
    slopes = marginal.covariances_[:, 1, 0] / variances
    residual_scale = np.sqrt(marginal.covariances_[:, 1, 1] - slopes**2 * variances)
    parts = []
    for part in np.array_split(flat, math.ceil(len(flat) / MARGINAL_SAMPLE)):
        delta = part[:, :1] - marginal.means_[:, 0]
        standard = delta / np.sqrt(variances)
        first = normal_quantile(log_weights, standard)
        posterior_logits = log_weights - 0.5 * (standard**2 + np.log(variances))
        posterior = posterior_logits - logsumexp(posterior_logits, axis=1, keepdims=True)
        conditional = marginal.means_[:, 1] + slopes * delta
        second = normal_quantile(posterior, (part[:, 1:] - conditional) / residual_scale)
        parts.append(np.stack((first, second), axis=-1))
    return np.concatenate(parts).reshape(state.shape)


def audit_copula_jacobian(marginal):
    states = np.array([[-1.85, 0.13], [0.0, 0.0], [1.73, -0.93], [0.37, 1.74]])
    spacing = 2e-6
    columns = [(gaussian_copula_coordinates(states + shift, marginal)
                - gaussian_copula_coordinates(states - shift, marginal)) / (2 * spacing)
               for shift in spacing * np.eye(2)]
    explicit = np.stack(columns, axis=-1)
    transformed = gaussian_copula_coordinates(states, marginal)
    normal_log_density = -0.5 * (square_radius(transformed) + 2 * math.log(2 * math.pi))
    expected = marginal.score_samples(states) - normal_log_density
    sign, observed = np.linalg.slogdet(explicit)
    max_error = np.max(np.abs(expected - observed))
    assert (sign > 0).all() and max_error < 1e-8
    return {"fd_logdet_max_absolute_error": float(max_error), "analytic_triangular_zero": float(np.max(np.abs(explicit[:, 0, 1])))}


def add_density_pair(train_flat, validation_flat, logdet, baseline, name, scores, params, start):
    dimension = validation_flat.shape[-1]
    training_power = square_radius(train_flat)
    validation_power = square_radius(validation_flat)
    scores[f"{name}_gaussian"] = (0.5 * (validation_power + dimension * math.log(2 * math.pi))
                                  - logdet) / dimension + baseline
    weight, variance = fit_variance_mixture(training_power, dimension, VARIANCE_COMPONENTS)
    scores[f"{name}_mixture"] = scaled_likelihood(validation_power, dimension, weight, variance, logdet) + baseline
    params[name] = {"seconds": perf_counter() - start, "covariance_log_jacobian": logdet,
                    "variance_weights": weight.tolist(), "variances": variance.tolist()}
    print(name, *(round(float(scores[f"{name}_{kind}"].mean()), 6) for kind in ("gaussian", "mixture")), flush=True)


def add_whitening_arms(train, validation, scores, params, baseline, prefix, modes):
    for mode in modes:
        start = perf_counter()
        fitted = fit_whitening(train, mode)
        add_density_pair(whiten(train, fitted), whiten(validation, fitted), fitted[2], baseline,
                         f"{prefix}_{mode}", scores, params, start)


def add_circulant_arms(train, validation, scores, params, baseline, prefix):
    position = fit_whitening(train, "position_channel")
    standard_train = whiten(train, position).reshape(train.shape)
    standard_validation = whiten(validation, position).reshape(validation.shape)
    for radius in (4, 16, None):
        start = perf_counter()
        fitted = fit_circulant_spectrum(standard_train, radius)
        label = f"{prefix}_circulant{radius}" if radius is not None else f"{prefix}_circulant_full"
        add_density_pair(spectral_whiten(standard_train, fitted).reshape(len(train), -1),
                         spectral_whiten(standard_validation, fitted).reshape(len(validation), -1),
                         position[2] + fitted[1], baseline, label, scores, params, start)
        params[label]["maximum_fitted_unique_nonzero_lag_coefficients"] = (
            4 * radius if radius is not None else 4 * (train.shape[1] // 2 - 1) + 3
        )


def monthly_bootstrap(scores, reference, month, indices):
    value = scores - reference
    groups = [value[month == name] for name in np.unique(month)]
    sums = np.array([group.sum() for group in groups])
    lengths = np.array([len(group) for group in groups])
    bootstrap = sums[indices].sum(axis=-1) / lengths[indices].sum(axis=-1)
    return {"difference_mean": float(value.mean()), "monthly_95": np.quantile(bootstrap, [0.025, 0.975]).tolist()}


def archived_means():
    folder = Path(__file__).parent / "results"
    values = {}
    for key in ("wind", "radial"):
        summary = json.loads((folder / f"stage_e_jena_{key}_v1" / "summary.json").read_text(encoding="utf-8"))
        for name, result in summary.items():
            values[f"{key}_{name}"] = (result["validation"]["nll_nats_per_coord"] if key == "wind"
                                       else result["mean_nll_nats_per_coord"])
    return values


def main():
    torch.set_num_threads(THREADS)
    raw_windows = load_development()
    train_windows, train_starts = raw_windows["train"]
    validation_windows, val_starts = raw_windows["validation"]
    preprocessor = SpectralPreprocessor(train_windows)
    processed = []
    for window in (train_windows, validation_windows):
        rng = torch.Generator().manual_seed(VALIDATION_JITTER_SEED)
        processed.append(preprocessor.forward(jitter(window, rng)).double().numpy())
    train, validation = processed
    dimension = math.prod(validation.shape[1:])
    correction = float(preprocessor.logdet) / dimension
    scores = {"preprocessor_gaussian": 0.5 * (square_radius(validation.reshape(len(validation), -1)) / dimension
                                               + math.log(2 * math.pi)) - correction}
    params = {}
    with threadpool_limits(limits=THREADS):
        circulant_audit = audit_circulant_whitening()
        add_whitening_arms(train, validation, scores, params, -correction, "spectral", SPECTRAL_MODES)
        add_circulant_arms(train, validation, scores, params, -correction, "spectral")
        marginal = fit_gmm(train.reshape(-1, train.shape[-1]), MARGINAL_COMPONENTS)
        copula_audit = audit_copula_jacobian(marginal)
        flat = validation.reshape(-1, validation.shape[-1])
        token = -marginal.score_samples(flat).reshape(validation.shape[:2]).sum(axis=1) / dimension
        scores["independent_token_gmm"] = token - correction
        copula_train = gaussian_copula_coordinates(train, marginal)
        copula_validation = gaussian_copula_coordinates(validation, marginal)
        gaussian_reference = 0.5 * (square_radius(copula_validation.reshape(len(validation), -1)) / dimension
                                      + math.log(2 * math.pi))
        copula_correction = token - gaussian_reference - correction
        add_whitening_arms(copula_train, copula_validation, scores, params, copula_correction, "copula", SPECTRAL_MODES[2:])
        add_circulant_arms(copula_train, copula_validation, scores, params, copula_correction, "copula")
        params["token_marginal"] = {"converged": bool(marginal.converged_), "iterations": int(marginal.n_iter_),
                                    "components": MARGINAL_COMPONENTS, "training_tokens": MARGINAL_SAMPLE}
    month = val_starts.astype("datetime64[M]").astype(str)
    group_count = len(np.unique(month))
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(group_count, size=(BOOTSTRAP_DRAWS, group_count))
    assert all(np.isfinite(values).all() for values in scores.values())
    references = ("spectral_isotropic_mixture", "spectral_position_channel_mixture", "independent_token_gmm",
                  "copula_position_channel_mixture", "copula_interleaved_block8_mixture")
    means = {name: float(values.mean()) for name, values in scores.items()}
    reference_differences = {name: {ref: monthly_bootstrap(values, scores[ref], month, indices) for ref in references}
                             for name, values in scores.items()}
    result = {"scope": "Train-only density fitting, followed by one reused development-year score. No test-period scoring.",
              "settings": {"variance_components": VARIANCE_COMPONENTS, "covariance_shrinkage": COVARIANCE_SHRINKAGE,
                           "jitter_seed_cpu": VALIDATION_JITTER_SEED, "threads": THREADS,
                           "bootstrap_count": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED},
              "dataset": {"sha256": SHA256, "train_windows": len(train), "validation_windows": len(validation),
                          "first_train_start": str(train_starts[0]), "last_train_start": str(train_starts[-1]),
                          "validation_window_starts": val_starts.astype(str).tolist()},
              "preprocessor_logdet": float(preprocessor.logdet), "dimension": dimension,
              "circulant_audit": circulant_audit, "copula_audit": copula_audit,
              "archived_neural_validation_means": archived_means(), "parameter_diagnostics": params,
              "validation_nll_nats_per_coordinate": means, "paired_monthly_differences": reference_differences,
              "validation_window_scores": {name: values.tolist() for name, values in scores.items()}}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
