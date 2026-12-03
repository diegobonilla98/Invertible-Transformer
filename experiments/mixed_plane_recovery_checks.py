import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr

from experiments.mixed_harmonic_teacher_checks import RawDonorCenter, draw, model_log_ratio
from src.evaluators.mixed_harmonic_teacher import AXIS, INNER_RADIUS, MAGNITUDE, OUTER_RADIUS, TAU, angular_features, apply_teacher, teacher_log_ratio
from src.evaluators.mixed_plane_recovery import QUARTIC_MULTIPLICITY, align_parity, exact_quartic, moment_features, plane_error, recover_planes, tensor_norm


OUTPUT = Path(__file__).parent / "results" / "mixed_plane_recovery_checks.json"
COUNTS = (1024, 4096, 16384, 65536)
SEEDS = (163301, 163307, 163309, 163321, 163327, 163337, 163343, 163349, 163363, 163367, 163379, 163393)
FIT_SEEDS = SEEDS[:3]
CALIBRATION_COUNT = 8192
FIT_COUNT = 16384
HOLD_COUNT = 12288
FIT_EPOCHS = 13
BATCH = 256


def random_frame(generator):
    frame, upper = np.linalg.qr(generator.normal(size=(4, 4)))
    return frame * np.sign(np.diag(upper))


def donor_strength():
    node, weight = np.polynomial.hermite.hermgauss(128)
    donors = math.sqrt(2) * node
    probability = weight / math.sqrt(math.pi)
    phase = np.exp(1j * (AXIS + 2 * math.pi * ndtr(donors)))
    return MAGNITUDE * np.sum(probability * np.tanh(donors) * phase), np.sum(probability * np.tanh(donors)**2)


def radial_strength(resolution):
    node, weight = np.polynomial.legendre.leggauss(resolution)
    fraction = (1 + node) / 2
    euclidean, spherical = 0., 0.
    for left, right in ((0, INNER_RADIUS**2), (INNER_RADIUS**2, OUTER_RADIUS**2)):
        power = (right + left + (right - left) * node) / 2
        first = power[:, None] * fraction
        second = power[:, None] * (1 - fraction)
        t = np.clip((power - INNER_RADIUS**2) / (OUTER_RADIUS**2 - INNER_RADIUS**2), 0, 1)
        taper = (1 - t)**3 * (1 + 3 * t + 6 * t**2)
        envelope = (first / (TAU**2 + first)) * (second / (TAU**2 + second)) * taper[:, None]
        base = power * np.exp(-power / 2) / 4
        measure = (right - left) * weight[:, None] * weight[None, :] / 4 * base[:, None]
        euclidean += np.sum(measure * first * second * envelope)
        spherical += np.sum(measure * fraction * (1 - fraction) * envelope)
    return euclidean, spherical


def noiseless_audit():
    generator = np.random.default_rng(85571)
    errors = []
    for index in range(32):
        frame = random_frame(generator)
        gamma = 10.**(-index / 8) * np.exp(1j * generator.uniform(-math.pi, math.pi))
        known = exact_quartic(frame, gamma)
        estimate, eig, contrast = recover_planes(known)
        gap = 4 * abs(gamma)**2 / 3
        expected = np.concatenate(([-1.], np.zeros(4), np.ones(5)))
        j = frame[:, :2] @ frame[:, :2].T - frame[:, 2:] @ frame[:, 2:].T
        discrepancy = min(np.linalg.norm(j - contrast), np.linalg.norm(j + contrast))
        errors.append((plane_error(estimate, frame), np.max(np.abs(eig / gap - expected)), discrepancy))
    values = np.max(errors, axis=0)
    assert max(values) < 1e-10
    return dict(zip(("max_plane_error_degrees", "max_relative_spectral_error", "max_contrast_frobenius_error"),
                    map(float, values)))


def moment_curve(donor, observed, frame, gammas):
    curve = {family: [] for family in ("raw", "hermite", "spherical", "pooled_hermite")}
    weight = np.tanh(donor)
    good_frame, spherical_estimate = None, None
    for family in ("raw", "hermite", "spherical"):
        matrix = moment_features(observed, family)
        true_coefficients = exact_quartic(frame, gammas[family])
        norm = tensor_norm(true_coefficients)
        for count in COUNTS:
            weighted = (weight[:count] @ matrix[:count]) / count
            fitted, eigenvalues, _ = recover_planes(weighted)
            curve[family].append({"count": count, "plane_error_degrees": plane_error(fitted, frame),
                                  "quartic_error_relative": float(tensor_norm(weighted - true_coefficients) / norm),
                                  "negative_eigenvalue": float(eigenvalues[0]),
                                  "quartic_tensor_norm": float(tensor_norm(weighted))})
            if family == "hermite":
                pooled = matrix[:count].mean(axis=0)
                pooled_frame, pooled_eig, _ = recover_planes(pooled)
                curve["pooled_hermite"].append({"count": count, "plane_error_degrees": plane_error(pooled_frame, frame),
                                               "negative_eigenvalue": float(pooled_eig[0]),
                                               "quartic_tensor_norm": float(tensor_norm(pooled))})
            if family == "spherical" and count == FIT_COUNT:
                good_frame, spherical_estimate = fitted, weighted
    return curve, good_frame, spherical_estimate


def calibrated_score(donor, observed, training_tensor, donor_variance):
    unit = training_tensor / tensor_norm(training_tensor)
    statistic = moment_features(observed, "hermite") @ (unit / QUARTIC_MULTIPLICITY)
    weighted = statistic * np.tanh(donor)
    null_se = math.sqrt(24 / len(donor))
    gated_se = math.sqrt(donor_variance) * null_se
    return {"held_weighted_mean": float(weighted.mean()),
            "held_weighted_se": float(weighted.std(ddof=1) / math.sqrt(len(donor))),
            "held_weighted_gaussian_null_scale": gated_se,
            "held_weighted_standardized": float(weighted.mean() / gated_se),
            "held_pooled_mean": float(statistic.mean()),
            "held_pooled_gaussian_null_scale": null_se,
            "held_pooled_standardized": float(statistic.mean() / null_se)}


def fitted_likelihood(train_donor, train, held_donor, held, held_truth, frame, seed):
    train_state = torch.from_numpy(np.column_stack((train_donor, train @ frame))).float()
    held_state = torch.from_numpy(np.column_stack((held_donor, held @ frame)))
    train_features = torch.view_as_real(angular_features(train_state, "mixed"))
    held_features = torch.view_as_real(angular_features(held_state, "mixed"))
    torch.manual_seed(seed + 50000)
    center = RawDonorCenter("mixed")
    opt = torch.optim.Adam(center.parameters(), lr=.004)
    generator = torch.Generator().manual_seed(seed + 200000)
    for epoch in range(FIT_EPOCHS):
        if epoch == FIT_EPOCHS - 3:
            opt.param_groups[0]["lr"] *= .4
        for ids in torch.randperm(len(train_state), generator=generator).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = -model_log_ratio(center(train_state[ids, 0]), train_features[ids]).mean()
            loss.backward()
            opt.step()
    center = center.double().eval()
    with torch.no_grad():
        comparison = torch.from_numpy(held_truth) - model_log_ratio(center(held_state[:, 0]), held_features)
    return {"held_excess_nats": float(comparison.mean()),
            "held_excess_nats_se": float(comparison.std() / math.sqrt(len(comparison))),
            "parameters": sum(parameter.numel() for parameter in center.parameters())}


def trial(seed, gammas, donor_variance):
    generator = np.random.default_rng(seed + 50000)
    frame = random_frame(generator)
    canonical = apply_teacher(draw(COUNTS[-1], seed))[0].numpy()
    observed = canonical[:, 1:] @ frame.T
    donor = canonical[:, 0]
    curve, estimated_frame, training_tensor = moment_curve(donor, observed, frame, gammas)
    hold_canonical = apply_teacher(draw(HOLD_COUNT, seed + 100000))[0]
    hold_donor = hold_canonical.numpy()[:, 0]
    hold_observed = hold_canonical.numpy()[:, 1:] @ frame.T
    calibration = calibrated_score(hold_donor[:CALIBRATION_COUNT], hold_observed[:CALIBRATION_COUNT],
                                   training_tensor, donor_variance)
    expected = exact_quartic(frame, gammas["hermite"])
    tilted = training_tensor / tensor_norm(training_tensor)
    calibration["exact_held_weighted_population_mean"] = float(np.sum(tilted * expected / QUARTIC_MULTIPLICITY))
    result = {"seed": seed, "frame_seed": seed + 50000, "held_seed": seed + 100000, "curve": curve,
              "held_fourth_moment": calibration}
    if seed in FIT_SEEDS:
        hold_truth = teacher_log_ratio(hold_canonical).numpy()
        train_donor, train = donor[:FIT_COUNT], observed[:FIT_COUNT]
        other = random_frame(generator)
        records = {}
        for label, candidate in (("known", frame), ("recovered", estimated_frame), ("random", other)):
            selected, plus, minus = align_parity(candidate, train_donor, train)
            measured = fitted_likelihood(train_donor, train, hold_donor, hold_observed, hold_truth, selected, seed)
            records[label] = measured | {"plane_error_degrees": plane_error(selected, frame),
                                         "training_weighted_plus_moment": float(plus),
                                         "training_weighted_minus_moment": float(minus)}
        result["held_likelihood"] = records
    return result


def aggregate(rows):
    report = {}
    for family in rows[0]["curve"]:
        reports = []
        for i, count in enumerate(COUNTS):
            values = np.asarray([row["curve"][family][i]["plane_error_degrees"] for row in rows])
            reports.append({"count": count, "plane_error_degrees_median": float(np.median(values)),
                            "plane_error_degrees_min": float(values.min()), "plane_error_degrees_max": float(values.max()),
                            "success_within_10_degrees": int(np.count_nonzero(values < 10))})
        report[family] = reports
    return report


def run():
    torch.set_num_threads(2)
    donor, variance = donor_strength()
    euclidean, spherical = radial_strength(128)
    signal = {"raw": .75 * euclidean * donor.conjugate(), "hermite": .75 * euclidean * donor.conjugate(),
              "spherical": .75 * spherical * donor.conjugate()}
    audit = noiseless_audit()
    rows = []
    for seed in SEEDS:
        rows.append(trial(seed, signal, variance))
        print(f"Finished plane recovery seed {seed}", flush=True)
    data = {"moment_estimation_dtype": "float64", "training_dtype": "float32", "device": "cpu",
            "donor_weight": "tanh(raw donor)", "known_companion_dimension": 4, "fit_training_count": FIT_COUNT,
            "fit_held_count": HOLD_COUNT, "fit_epochs": FIT_EPOCHS, "fit_batch": BATCH,
            "independent_moment_calibration_count": CALIBRATION_COUNT,
            "exact_weighted_gamma_magnitudes": {name: float(abs(value)) for name, value in signal.items()},
            "radial_quadrature_disagreement": np.max(np.abs(np.asarray(radial_strength(64)) - (euclidean, spherical))).item(),
            "noiseless_eigensolve": audit, "recovery_curve": aggregate(rows), "trials": rows}
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != data:
            raise AssertionError(f"mixed-plane recovery replay disagrees with {OUTPUT}")
        print("Mixed-plane recovery exactly matches the archive.", flush=True)
    else:
        OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
