import itertools
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment, minimize
from threadpoolctl import threadpool_limits
from torch import nn

from experiments.recoverable_receiver_likelihood_fit import objective
from src.evaluators.recoverable_receiver_likelihood import ReceiverLikelihoodTeacher, circle_increment


OUTPUT = Path(__file__).parent / "results" / "recoverable_receiver_latent_tags.json"
WIDTH = 3
GAIN = 128.0
TRAIN_COUNT = 16384
HELD_COUNT = 8192
SEEDS = (71333, 71341, 71347)
ROLE_OFFSET = 100000
HELD_OFFSET = 200000
HELD_JITTER = 0.27


class Observation(NamedTuple):
    source_tag: np.ndarray
    source_payload: np.ndarray
    destination_tag: np.ndarray
    a: np.ndarray
    c: np.ndarray
    base: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray


class PhaseSample(NamedTuple):
    payload: np.ndarray
    a: np.ndarray
    c: np.ndarray
    base: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray


def plateau(raw, centers, radius):
    t = np.clip(3 * np.abs(raw[..., None] - centers) / radius - 1, 0, 1)
    return 1 - t**3 * (10 + t * (-15 + 6 * t))


def tag_dictionary(width):
    centers = np.linspace(0.45, 0.85, 2 * width**2)
    return centers[:width**2], centers[width**2:], 0.16 / (2 * width**2 - 1)


def sample_observations(teacher, mixing, count, rng, jitter):
    data = [np.empty((count, teacher.count)) for _ in Observation._fields]
    source_centers, destination_centers, radius = tag_dictionary(teacher.width)
    for start in range(0, count, 512):
        stop = min(start + 512, count)
        radii, payload = teacher.sample_radii(stop - start, rng)
        source_tag = source_centers + rng.uniform(-jitter * radius, jitter * radius, size=payload.shape)
        destination_tag = destination_centers + rng.uniform(-jitter * radius, jitter * radius, size=payload.shape)
        radii[:, teacher.donor, 0] = np.sqrt(source_tag / (1 - source_tag))
        radii[:, teacher.receiver, 0] = np.sqrt(destination_tag / (1 - destination_tag))
        centers = [parameter[:, teacher.receiver] for parameter in teacher.centers(radii)]
        a, c, base = centers
        latent, beta = rng.uniform(-math.pi, math.pi, size=(2, *payload.shape))
        alpha = latent + circle_increment(latent, a) + np.tanh(base + payload @ mixing.T) * circle_increment(beta, c)
        src, dst = (rng.random(payload.shape).argsort(axis=-1) for _ in range(2))
        for array, observation in zip(data, (source_tag, payload, destination_tag, a, c, base, alpha, beta), strict=True):
            order = src if array is data[0] or array is data[1] else dst
            array[start:stop] = np.take_along_axis(observation, order, axis=-1)
    return Observation(*data)


def read_observations(observed, dictionary):
    source, destination, radius = dictionary
    source_codes = plateau(observed.source_tag, source, radius)
    destination_codes = plateau(observed.destination_tag, destination, radius)
    for codes in (source_codes, destination_codes):
        assert np.all(codes.sum(axis=-1) == 1) and np.all(codes.sum(axis=-2) == 1)
    payload = (source_codes.swapaxes(-1, -2) @ observed.source_payload[..., None])[..., 0]
    measurements = np.stack(observed[3:], axis=-1)
    ordered = destination_codes.swapaxes(-1, -2) @ measurements
    return PhaseSample(payload, *np.moveaxis(ordered, -1, 0))


def block_partitions(items, width):
    if not items:
        yield ()
        return
    for tail in itertools.combinations(items[1:], width - 1):
        first = (items[0],) + tail
        rest = tuple(item for item in items if item not in first)
        for following in block_partitions(rest, width):
            yield (first,) + following


def clusters(gram, width):
    scores = tuple(block_partitions(tuple(range(len(gram))), width))
    return max(scores, key=lambda groups: sum(gram[np.ix_(entry, entry)].sum() for entry in groups))


def infer_latent_codes(mixing, width):
    receivers = clusters(mixing @ mixing.T, width)
    donors = clusters(mixing.T @ mixing, width)
    scores = np.asarray([[mixing[np.ix_(r, d)].sum() for d in donors] for r in receivers])
    right, left = linear_sum_assignment(scores, maximize=True)
    support = np.zeros_like(mixing, dtype=bool)
    match = np.zeros_like(support)
    route = []
    for i, j in zip(right, left, strict=True):
        r, d = np.asarray(receivers[i]), np.asarray(donors[j])
        support[np.ix_(r, d)] = True
        rr, dd = linear_sum_assignment(mixing[np.ix_(r, d)], maximize=True)
        match[r[rr], d[dd]] = True
        route.append({"destination_tags": r[rr].tolist(), "source_tags": d[dd].tolist()})
    return support, match, route


def normalized_inputs(sample, scale):
    return sample.payload / scale, sample.a, sample.base, circle_increment(sample.beta, sample.c), sample.alpha


def optimize(fun, initial, args, bounds=None):
    report = minimize(fun, initial, args=args, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"gtol": 1e-9, "ftol": 1e-12, "maxiter": 160})
    assert np.isfinite(report.fun) and np.max(np.abs(report.jac)) < 5e-6
    return report


def pooled_objective(params, rank, args):
    count = args[0].shape[-1]
    left = params[:count * rank].reshape(count, rank)
    right = params[count * rank:].reshape(rank, count)
    loss, flat = objective((left @ right).ravel(), *args)
    grad = flat.reshape(count, count)
    return loss, np.concatenate(((grad @ right.T).ravel(), (left.T @ grad).ravel()))


def chart_objective(params, basis, args):
    loss, grad = objective(params @ basis, *args)
    return loss, basis @ grad


def fit_models(train, dictionary, width):
    sample = read_observations(train, dictionary)
    scale = float(np.sqrt(np.mean(sample.payload**2)))
    args = normalized_inputs(sample, scale)
    count = width**2
    full = optimize(objective, np.zeros(count**2), args)
    matrix = full.x.reshape(count, count).T
    u, s, v = np.linalg.svd(matrix.T, full_matrices=False)
    root = np.sqrt(s[:width])
    p0 = np.concatenate(((u[:, :width] * root).ravel(), (root[:, None] * v[:width]).ravel()))
    pooled = optimize(pooled_objective, p0, (width, args))
    left = pooled.x[:count * width].reshape(count, width)
    right = pooled.x[count * width:].reshape(width, count)
    support, matches, route = infer_latent_codes(matrix, width)
    basis = np.stack((support.T.ravel(), matches.T.ravel())).astype(np.float64)
    standard = float(matrix[support & ~matches].mean())
    premium = float(matrix[matches].mean() - standard)
    chart = optimize(chart_objective, np.maximum([standard, premium], 0), (basis, args), bounds=[(0, None)] * 2)
    chart_matrix = (chart.x @ basis).reshape(count, count).T
    models = {
        "learned_chart": (chart_matrix / scale, chart, 2),
        "full_moment": (matrix / scale, full, count**2),
        "pooled_rank": ((left @ right).T / scale, pooled, 2 * count * width),
    }
    return models, support, matches, route


def score_model(mixing, sample, truth, nodes=32):
    t = sample.base + sample.payload @ mixing.T
    t0 = sample.base + sample.payload @ truth.T
    prediction = np.tanh(t)
    target = np.tanh(t0)
    angle_shift = circle_increment(sample.beta, sample.c)
    residual = sample.alpha - prediction * angle_shift
    base_residual = sample.alpha - target * angle_shift
    norm = (1 - sample.a)**2
    fitted = norm + 4 * sample.a * np.sin(residual / 2)**2
    base = norm + 4 * sample.a * np.sin(base_residual / 2)**2
    measured_excess = np.log(fitted / base).sum(axis=-1)
    averaged_excess = np.zeros(len(sample.payload))
    for beta in 2 * math.pi * np.arange(nodes) / nodes:
        center_gap = (prediction - target) * circle_increment(beta, sample.c)
        pre = 2 * sample.a**2 / (1 - sample.a**2)**2
        averaged_excess += np.log1p(pre * 2 * np.sin(center_gap / 2)**2).sum(axis=-1) / nodes
    return {
        "receiver_held_excess_nats": float(measured_excess.mean()),
        "receiver_held_excess_se": float(measured_excess.std(ddof=1) / math.sqrt(len(measured_excess))),
        "phase_integrated_excess_nats": float(averaged_excess.mean()),
        "phase_integrated_excess_se": float(averaged_excess.std(ddof=1) / math.sqrt(len(averaged_excess))),
        "relative_mixing_error": float(np.linalg.norm(mixing - truth) / np.linalg.norm(truth)),
    }


class RecoveredTagController(nn.Module):
    def __init__(self, matrix, dictionary):
        super().__init__()
        source, destination, self.radius = dictionary
        self.register_buffer("source", torch.as_tensor(source))
        self.register_buffer("destination", torch.as_tensor(destination))
        self.register_buffer("matrix", torch.as_tensor(matrix))

    def membership(self, tags, centers):
        t = (3 * ((tags[..., None] - centers.to(tags)).abs() / self.radius) - 1).clamp(0, 1)
        return 1 - t.pow(3) * (10 + t * (-15 + 6 * t))

    def forward(self, energies):
        source = self.membership(energies[..., 0], self.source)
        destination = self.membership(energies[..., 0], self.destination)
        payload = torch.tanh(3 * (energies[..., 1] - 0.5))
        encoded = (source * payload[..., None]).sum(dim=-2)
        rows = encoded @ self.matrix.to(energies).T
        return (destination * rows[..., None, :]).sum(dim=-1)


def ambient_validation(matrix, dictionary):
    teacher = ReceiverLikelihoodTeacher(WIDTH)
    teacher.messages = matrix
    teacher.transport.shear.metric_gain = 1.0
    teacher.transport.shear.controller = RecoveredTagController(matrix, dictionary)
    rng = np.random.default_rng(85531)
    x, _ = teacher.sample_base(8, rng)
    y, _ = teacher.sample_base(8, rng)
    model = teacher.transport
    with torch.no_grad():
        physical, logdet = model(torch.from_numpy(x))
        recovered, inverse_logdet = model.inverse(physical)
        latent, inverse_record = model.inverse(torch.from_numpy(y))
        round_trip, direct_record = model(latent)
    reference, reference_logdet = teacher.direct(x)
    direct_error = max(float(abs(reference - physical.numpy()).max()),
                       float(abs(reference_logdet - logdet.numpy()).max()))
    density_error = float(abs(teacher.log_density(physical.numpy()) - teacher.base_log_density(x) + logdet.numpy()).max())
    closure = max(float(abs(recovered.numpy() - x).max()), float(abs(round_trip.numpy() - y).max()),
                  float(abs(logdet + inverse_logdet).max()), float(abs(inverse_record + direct_record).max()))
    assert max(direct_error, density_error, closure) < 1e-10
    return {"direct_implementation_error": direct_error, "normalized_density_error": density_error,
            "two_direction_state_and_logdet_closure": closure}


def trial(seed, teacher, dictionary):
    rng = np.random.default_rng(seed + ROLE_OFFSET)
    left, right = (rng.permutation(teacher.count) for _ in range(2))
    truth = GAIN * teacher.messages[np.ix_(left, right)]
    train = sample_observations(teacher, truth, TRAIN_COUNT, np.random.default_rng(seed), 0.15)
    hold = sample_observations(teacher, truth, HELD_COUNT, np.random.default_rng(seed + HELD_OFFSET), HELD_JITTER)
    models, support, matches, route = fit_models(train, dictionary, teacher.width)
    held = read_observations(hold, dictionary)
    shifted = Observation(*(np.roll(arr, 2 if i < 2 else -3, axis=-1) for i, arr in enumerate(hold)))
    shifted_held = read_observations(shifted, dictionary)
    shuffle_error = max(float(abs(a - b).max()) for a, b in zip(held, shifted_held, strict=True))
    assert shuffle_error == 0
    rows = []
    for name, (mixing, report, parameters) in models.items():
        rows.append({"mode": name, "continuous_parameters": parameters, "optimizer_success": bool(report.success),
                     "optimizer_iterations": int(report.nit), "gradient_max": float(abs(report.jac).max()),
                     "conditional_train_nll_vs_haar_nats": float(report.fun * teacher.count),
                     **score_model(mixing, held, truth), "mixing": mixing.tolist()})
    true_support = left[:, None] % WIDTH == right[None, :] % WIDTH
    true_match = left[:, None] == right[None, :]
    fit_mixing = models["learned_chart"][0]
    return {
        "training_seed": seed, "held_seed": seed + HELD_OFFSET, "hidden_layout_seed": seed + ROLE_OFFSET,
        "receiver_hidden_roles": left.tolist(), "donor_hidden_roles": right.tolist(),
        "learned_discrete_routes": route,
        "support_bit_accuracy": float((support == true_support).mean()),
        "key_pair_accuracy": float((matches & true_match).sum() / teacher.count),
        "extra_presentation_permutation_error": shuffle_error,
        "ambient_validation": ambient_validation(fit_mixing, dictionary),
        "models": rows,
    }


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing latent-tag evidence at {OUTPUT}")
    torch.set_num_threads(2)
    teacher = ReceiverLikelihoodTeacher(WIDTH)
    dictionary = tag_dictionary(WIDTH)
    with threadpool_limits(limits=2):
        rows = [trial(seed, teacher, dictionary) for seed in SEEDS]
    result = {"device": "cpu", "role_width": WIDTH, "gain": GAIN, "training_examples": TRAIN_COUNT,
              "held_examples": HELD_COUNT, "held_tag_jitter_envelope_fraction": HELD_JITTER, "trials": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
