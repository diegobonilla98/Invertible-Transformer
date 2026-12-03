import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import noaa_ndbc_data as data
from experiments.noaa_training_direction_diagnostic import HORIZON, JITTER_SEEDS, LAGS, SPLITS, STRIDE, features, jitter
from src.candidates import signed_polar_context as polar


OUTPUT = Path(__file__).parent / "results" / "noaa_conditional_polar_diagnostic.json"
AFFINE_SEED = 198541
SEEDS = (198563, 198569)
COMMON_EPOCHS = 24
CORE_EPOCHS = 12
BATCH = 512
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 198577
SCALES = (.35, .65, 1., 1.65, 2.7)
ARMS = ("affine_refit", "angle_only", "radius_only", "joint", "angle_stack", "radius_stack")
OUTPUT_WIDTH = {"affine_refit": 5, "angle_only": 2, "radius_only": 3, "joint": 5, "angle_stack": 6, "radius_stack": 6}


def latent_log_prob(values, logits):
    scales = values.new_tensor(SCALES)
    terms = (-math.log(2 * math.pi) - 2 * scales.log()
             - values.square().sum(dim=-1, keepdim=True) / (2 * scales.square()))
    return torch.logsumexp(logits.log_softmax(dim=-1) + terms, dim=-1)


def whiten(state, parameters, identity_offset=False):
    center, lower_raw, diagonal_raw = parameters.split((2, 1, 2), dim=-1)
    diagonal = (0.8 * diagonal_raw.tanh()).exp() if identity_offset else .06 + 3 * (diagonal_raw - .75).sigmoid()
    lower = lower_raw[..., 0].tanh() * (0.75 if identity_offset else 1.5)
    centered = state - center
    first = centered[..., 0] / diagonal[..., 0]
    second = (centered[..., 1] - lower * first) / diagonal[..., 1]
    return torch.stack((first, second), dim=-1), -diagonal.log().sum(dim=-1)


class SharedAffine(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(features, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 5 + len(SCALES)))

    def chart(self, predictors, response):
        parameters, logits = self.net(predictors).split((5, len(SCALES)), dim=-1)
        latent, logdet = whiten(response, parameters)
        return latent, logdet, logits

    def forward(self, predictors, response):
        latent, logdet, logits = self.chart(predictors, response)
        return -(latent_log_prob(latent, logits) + logdet)


def bounded(values, limit):
    raw = values.tanh()
    return limit * raw * (1 + raw.square().sum(dim=-1, keepdim=True)).rsqrt()


def radial_parameters(parameters):
    return bounded(parameters[..., :2], .70), .70 * parameters[..., 2].tanh()


class Refinement(nn.Module):
    def __init__(self, features, mode):
        super().__init__()
        self.mode = mode
        output = nn.Linear(32, OUTPUT_WIDTH[mode])
        nn.init.zeros_(output.weight)
        nn.init.zeros_(output.bias)
        self.net = nn.Sequential(nn.Linear(features, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), output)

    def transform(self, values, controls, direction, branch=None):
        if self.mode == "affine_refit":
            return whiten(values, controls, identity_offset=True)
        if self.mode == "joint":
            angular = bounded(controls[..., :2], .84)
            radial, bias = radial_parameters(controls[..., 2:])
            if branch == "angular":
                return polar._angular(values, angular, 1, direction)
            if branch == "radial":
                return polar._radial(values, radial, bias, 2, direction)
            return polar.signed_polar_map(values, angular, radial, bias, direction)
        if self.mode in ("angle_only", "angle_stack"):
            orders = (1,) if self.mode == "angle_only" else (1, 2, 4)
            parts = tuple(zip(orders, controls.split(2, dim=-1), strict=True))
            if direction == -1:
                parts = parts[::-1]
            logdet = values.new_zeros(values.shape[:-1])
            for order, part in parts:
                values, addition = polar._angular(values, bounded(part, .84), order, direction)
                logdet = logdet + addition
            return values, logdet
        orders = (2,) if self.mode == "radius_only" else (2, 4)
        parts = tuple(zip(orders, controls.split(3, dim=-1), strict=True))
        if direction == -1:
            parts = parts[::-1]
        logdet = values.new_zeros(values.shape[:-1])
        for order, part in parts:
            radial, bias = radial_parameters(part)
            values, addition = polar._radial(values, radial, bias, order, direction)
            logdet = logdet + addition
        return values, logdet

    def forward(self, predictors, whitened, logits, branch=None):
        latent, logdet = self.transform(whitened, self.net(predictors), -1, branch)
        return -(latent_log_prob(latent, logits) + logdet)


def normalize(train, held):
    center = train.mean(axis=0)
    standard = train.std(axis=0).clip(min=.005)
    return tuple(torch.from_numpy((value - center) / standard) for value in (train, held)), float(np.log(standard).sum())


def observations(cohort, seed):
    designs, responses, _ = features(cohort, seed)
    vector = jitter(cohort["windows"], seed)
    time = np.arange(max(LAGS), data.LENGTH - HORIZON, STRIDE)
    delta = vector[:, time + HORIZON] - vector[:, time]
    assert np.array_equal(np.log(np.linalg.norm(delta, axis=-1)), responses[..., 1])
    return designs["signed"].reshape(-1, designs["signed"].shape[-1]), delta.reshape(-1, 2), delta.shape[:2]


def train_model(model, batch_data, epochs, rate, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=.003)
    generator = torch.Generator(device="cpu").manual_seed(seed + 50000)
    for epoch in range(epochs):
        if epoch == epochs - 4:
            optimizer.param_groups[0]["lr"] *= .33
        for ids in torch.randperm(len(batch_data[0]), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            objective = model(*(part[ids] for part in batch_data)).mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            optimizer.step()


def audit_roundtrip(model, controls, values):
    norm = values.norm(dim=-1)
    sample_idx = norm.argsort()[torch.linspace(0, norm.numel() - 1, 9).long()]
    residuals = []
    for index in sample_idx:
        point = values[index]
        info = controls[index]
        for direction in (1, -1):
            out, change = model.transform(point, info, direction)
            closed, reverse = model.transform(out, info, -direction)
            jacobian = torch.func.jacfwd(lambda arg: model.transform(arg, info, direction)[0])(point)
            orientation, exact = torch.linalg.slogdet(jacobian)
            assert orientation == 1
            residuals.append([float((closed - point).abs().max()), float((reverse + change).abs()), float((exact - change).abs())])
    maxima = np.max(residuals, axis=0).tolist()
    assert max(maxima) < 1e-11
    return dict(zip(("state_roundtrip", "logdet_roundtrip", "full_jacobian_logdet_error"), maxima))


def fit_core(mode, seed, train, held, affine_det, physical_det, window_shape):
    torch.manual_seed(seed)
    model = Refinement(train[0].shape[-1], mode)
    train_model(model, train, CORE_EPOCHS, .0018, seed)
    model = model.double().eval()
    with torch.no_grad():
        final = (model(*held) - affine_det + physical_det).reshape(window_shape).mean(dim=1).numpy()
        ablation = {} if mode != "joint" else {branch: (model(*held, branch) - affine_det + physical_det).reshape(
            window_shape).mean(dim=1).numpy() for branch in ("angular", "radial")}
        audit = None if mode != "joint" else audit_roundtrip(model, model.net(held[0]), held[1])
    return final, ablation, sum(p.numel() for p in model.parameters()), audit


def compare(scores, months, stations):
    labels = np.unique(months)
    groups = [months == label for label in labels]
    counts = np.asarray([group.sum() for group in groups])
    weight = np.random.default_rng(BOOTSTRAP_SEED).multinomial(len(counts), np.ones(len(counts)) / len(counts),
                                                                  size=BOOTSTRAP_DRAWS)
    sampled_n = weight @ counts
    ordered = [("shared_affine", mode) for mode in ARMS] + [(mode, "joint") for mode in ARMS if mode != "joint"]
    ordered += [("joint_angular_only", "joint"), ("joint_radial_only", "joint")]
    output = {}
    for base, test in ordered:
        delta = scores[base] - scores[test]
        sums = np.array([delta[group].sum() for group in groups])
        bootstrap = (weight @ sums) / sampled_n
        output[f"{base}_minus_{test}"] = {"mean_nats_per_vector": float(delta.mean()),
                                          "month_block_percentile_95": np.quantile(bootstrap, [.025, .975]).tolist(),
                                          "positive_month_clusters": int(np.count_nonzero(sums > 0)),
                                          "by_station": {station: float(delta[stations == station].mean()) for station in data.STATIONS},
                                          "by_year": {year: float(delta[np.char.startswith(months, year)].mean())
                                                      for year in ("2018", "2019")}}
    return output


def run():
    torch.set_num_threads(2)
    cohorts, audit = data._load_cohorts(data.CACHE, SPLITS, data._read_archive)
    receipt = json.loads(data.AUDIT.read_text(encoding="utf-8"))
    assert len(audit["files"]) == 24
    assert all(meta["sha256"] == receipt["files"][file]["sha256"] for file, meta in audit["files"].items())
    fit_x, fit_y, _ = observations(cohorts["fit"], JITTER_SEEDS["fit"])
    held_x, held_y, shape = observations(cohorts["held"], JITTER_SEEDS["held"])
    (fit_x, held_x), _ = normalize(fit_x, held_x)
    (fit_y, held_y), physical_det = normalize(fit_y, held_y)
    torch.manual_seed(AFFINE_SEED)
    shared = SharedAffine(fit_x.shape[-1])
    train_model(shared, (fit_x.float(), fit_y.float()), COMMON_EPOCHS, .0018, AFFINE_SEED)
    shared = shared.double().eval()
    with torch.no_grad():
        whitened_train, _, train_logits = shared.chart(fit_x, fit_y)
        whitened_held, affine_det, held_logits = shared.chart(held_x, held_y)
        base = (shared(held_x, held_y) + physical_det).reshape(shape).mean(dim=1).numpy()
    train = fit_x.float(), whitened_train.float(), train_logits.float()
    held = held_x, whitened_held, held_logits
    scores = {"shared_affine": base}
    activities = {"shared_affine": {"held_nll_nats_per_vector": float(base.mean()),
                                     "parameters": sum(p.numel() for p in shared.parameters())}}
    print("Finished shared affine and radial-mixture calibration", flush=True)
    for mode in ARMS:
        fits = [fit_core(mode, seed, train, held, affine_det, physical_det, shape) for seed in SEEDS]
        value = np.stack([row[0] for row in fits]).mean(axis=0)
        scores[mode] = value
        activities[mode] = {"held_nll_nats_per_vector": float(value.mean()), "refinement_parameters": fits[0][2],
                            "per_seed_held_nll": [float(row[0].mean()) for row in fits]}
        if mode == "joint":
            for branch in ("angular", "radial"):
                scores[f"joint_{branch}_only"] = np.stack([row[1][branch] for row in fits]).mean(axis=0)
            activities[mode]["exact_map_audit"] = [row[3] for row in fits]
        print(f"Finished vector-likelihood arm {mode}", flush=True)
    station = cohorts["held"]["stations"]
    months = cohorts["held"]["months"]
    file_hashes = {key: value["sha256"] for key, value in audit["files"].items()}
    result = {"device": "cpu", "splits": SPLITS, "archive_files": file_hashes, "counts": audit["eligible_totals"],
              "paired_kernel_source_sha256": hashlib.sha256(Path(polar.__file__).read_bytes()).hexdigest(),
              "vectors_per_window": shape[1], "horizon_hours": HORIZON, "jitter_seeds": JITTER_SEEDS,
              "seed_shared": AFFINE_SEED, "seeds_refit": SEEDS, "epochs_shared": COMMON_EPOCHS,
              "epochs_refit": CORE_EPOCHS, "batch": BATCH, "scale_mixture_std_factors": SCALES,
              "refit": activities, "month_block_bootstrap_draws": BOOTSTRAP_DRAWS, "month_block_seed": BOOTSTRAP_SEED,
              "comparisons": compare(scores, months, station),
              "held_rows": [{"station": site, "month": month, "start": str(start),
                             "nll_by_arm": {key: float(window[i]) for key, window in scores.items()}}
                            for i, (site, month, start) in enumerate(zip(station, months, cohorts["held"]["starts_utc"], strict=True))]}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(encoded):
            raise AssertionError(f"NDBC vector replay differs from {OUTPUT}")
        print("Normalized vector diagnostic exactly matches the archive.")
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
