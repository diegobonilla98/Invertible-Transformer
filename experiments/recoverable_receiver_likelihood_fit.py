import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from experiments.recoverable_receiver_likelihood_checks import linear_pool, oracle_quadrature
from src.evaluators.recoverable_receiver_likelihood import ReceiverLikelihoodTeacher, circle_increment


OUTPUT = Path(__file__).parent / "results" / "recoverable_receiver_likelihood_fit.json"
GAINS = (24.0, 96.0, 192.0, 384.0, 768.0)
FIT_GAIN = 192.0
FIT_SEEDS = (68309, 68323, 68351)
FIT_COUNT = 32768
HELD_COUNT = 8192
SWEEP_COUNT = 160
WIDTH = 4


def receiver_data(teacher, count, rng, gain):
    a = np.empty((count, teacher.count))
    c, baseline, payload = np.empty_like(a), np.empty_like(a), np.empty_like(a)
    for start in range(0, count, 1024):
        stop = min(start + 1024, count)
        radii, payload[start:stop] = teacher.sample_radii(stop - start, rng)
        centers = teacher.centers(radii)
        a[start:stop], c[start:stop], baseline[start:stop] = (value[:, teacher.receiver] for value in centers)
    latent, beta = rng.uniform(-math.pi, math.pi, size=(2, *a.shape))
    shift = circle_increment(beta, c)
    target = np.tanh(baseline + gain * payload @ teacher.messages.T)
    alpha = latent + circle_increment(latent, a) + target * shift
    return payload, a, c, baseline, shift, alpha


def fit_features(payload, mode, pool):
    features = payload if mode == "full" else payload @ pool.T
    if mode == "pooled_quadratic":
        features = np.concatenate((features, features**2), axis=-1)
    return features


def objective(weights, features, a, baseline, shift, alpha):
    width = features.shape[-1]
    movement = np.tanh(baseline + features @ weights.reshape(width, -1))
    residual = alpha - shift * movement
    denominator = (1 - a)**2 + 4 * a * np.sin(residual / 2)**2
    normalized_nll = np.log(denominator) - np.log1p(-a**2)
    derivative = -2 * a * shift * (1 - movement**2) * np.sin(residual) / denominator
    gradient = features.T @ derivative / derivative.size
    return float(normalized_nll.mean()), gradient.reshape(-1)


def held_scores(weights, features, held, teacher):
    payload, a, c, baseline, shift, alpha = held
    fit_t = baseline + features @ weights
    true_t = baseline + FIT_GAIN * payload @ teacher.messages.T
    fit_kappa, true_kappa = np.tanh(fit_t), np.tanh(true_t)
    actual_difference = fit_kappa - true_kappa
    scale = 2 * a**2 / (1 - a**2)**2
    quadrature = np.zeros(len(payload))
    for beta in 2 * math.pi * np.arange(32) / 32:
        angle_offset = actual_difference * circle_increment(beta, c)
        marginal = np.log1p(scale * 2 * np.sin(angle_offset / 2)**2)
        quadrature += marginal.sum(axis=-1) / 32
    fit_denominator = (1 - a)**2 + 4 * a * np.sin((alpha - shift * fit_kappa) / 2)**2
    truth_denominator = (1 - a)**2 + 4 * a * np.sin((alpha - shift * true_kappa) / 2)**2
    direct = np.log(fit_denominator / truth_denominator).sum(axis=-1)
    return {
        "teacher_averaged_receiver_excess_nats": float(quadrature.mean()),
        "teacher_averaged_receiver_excess_sampling_se": float(quadrature.std(ddof=1) / math.sqrt(len(direct))),
        "sample_receiver_excess_nats": float(direct.mean()),
        "sample_receiver_excess_se": float(direct.std(ddof=1) / math.sqrt(len(direct))),
        "kappa_rmse": float(np.sqrt(np.mean(actual_difference**2))),
    }


def fit_trial(teacher, pool, seed):
    train = receiver_data(teacher, FIT_COUNT, np.random.default_rng(seed), FIT_GAIN)
    held = receiver_data(teacher, HELD_COUNT, np.random.default_rng(seed + 50000), FIT_GAIN)
    payload, a, _, baseline, shift, alpha = train
    rows = []
    for mode in ("full", "pooled_affine", "pooled_quadratic"):
        raw = fit_features(payload, mode, pool)
        normalizer = np.sqrt((raw**2).mean(axis=0))
        features = raw / normalizer
        x0 = np.zeros(features.shape[-1] * teacher.count)
        args = (features, a, baseline, shift, alpha)
        check = np.random.default_rng(seed + len(x0)).normal(size=x0.size)
        check /= np.linalg.norm(check)
        eps = 1e-5
        fd = (objective(eps * check, *args)[0] - objective(-eps * check, *args)[0]) / (2 * eps)
        derivative_error = abs(fd - objective(x0, *args)[1] @ check)
        assert derivative_error < 2e-10
        report = minimize(objective, x0, args=args, jac=True, method="L-BFGS-B",
                          options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 60})
        assert np.isfinite(report.fun) and np.max(np.abs(report.jac)) < 5e-6
        shaped = report.x.reshape(features.shape[-1], -1)
        held_features = fit_features(held[0], mode, pool) / normalizer
        rows.append({
            "mode": mode, "effective_parameters": int(x0.size), "iterations": report.nit,
            "solver_converged": bool(report.success), "solver_message": str(report.message),
            "derivative_check_error": float(derivative_error),
            "train_receiver_nll_vs_haar_nats": float(report.fun * teacher.count),
            "max_objective_gradient": float(np.max(np.abs(report.jac))),
            "effective_weights": (shaped / normalizer[:, None]).T.tolist(),
            "relative_effective_mixing_error": (
                float(np.linalg.norm((shaped / normalizer[:, None]).T - FIT_GAIN * teacher.messages)
                      / np.linalg.norm(FIT_GAIN * teacher.messages)) if mode == "full" else None
            ),
            **held_scores(shaped, held_features, held, teacher),
        })
    return {"seed": seed, "held_seed": seed + 50000, "rows": rows}


def disclosure_sweep(teacher, pool):
    radii, payload = teacher.sample_radii(SWEEP_COUNT, np.random.default_rng(69221))
    a, c, b = teacher.centers(radii)
    hidden = np.zeros(teacher.count)
    hidden[0], hidden[2 * teacher.width] = 2**-0.5, -2**-0.5
    assert np.max(abs(pool @ hidden)) == 0
    p = payload - (payload @ hidden)[:, None] * hidden
    receiver = teacher.receiver[0]
    m = teacher.messages[0]
    radius = np.sqrt(np.maximum(0, teacher.radius**2 - (p**2).sum(axis=-1)))
    rows = []
    for gain in GAINS:
        base = b[:, receiver] + gain * p @ m
        direction = gain * (m @ hidden)
        records = np.empty((2, SWEEP_COUNT, 3))
        for i, nodes in enumerate((32, 64)):
            records[i] = [oracle_quadrature(x, y, t, direction, r, nodes)
                          for x, y, t, r in zip(a[:, receiver], c[:, receiver], base, radius, strict=True)]
        gaps = records[1, :, 0]
        assert gaps.mean() > 0 and gaps.min() > -5e-14 and np.max(records[1, :, 2]) < 1e-10
        rows.append({
            "gain": gain, "mean_excess_nats": float(gaps.mean()),
            "mean_excess_sampling_se": float(gaps.std(ddof=1) / math.sqrt(SWEEP_COUNT)),
            "mean_payload_fill_excess_nats": float(records[1, :, 1].mean()),
            "quadrature_disagreement_max": float(abs(records[0, :, :2] - records[1, :, :2]).max()),
            "smallest_raw_excess_nats": float(gaps.min()),
            "raw_nonpositive_at_roundoff": int(np.count_nonzero(gaps <= 0)),
        })
    return rows


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing receiver-likelihood fit evidence at {OUTPUT}")
    teacher = ReceiverLikelihoodTeacher(WIDTH)
    pool = linear_pool(WIDTH)
    with threadpool_limits(limits=2):
        sweep = disclosure_sweep(teacher, pool)
        trials = [fit_trial(teacher, pool, seed) for seed in FIT_SEEDS]
    result = {
        "device": "cpu", "teacher_width": WIDTH, "fit_count_per_seed": FIT_COUNT, "held_count_per_seed": HELD_COUNT,
        "fit_gain": FIT_GAIN, "sweep_disclosures": SWEEP_COUNT, "sweep_seed": 69221, "fit_trials": trials,
        "disclosure_sweep": sweep,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
