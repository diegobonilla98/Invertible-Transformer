import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import noaa_ndbc_data as data


OUTPUT = Path(__file__).parent / "results" / "noaa_training_direction_diagnostic.json"
SPLITS = {"fit": (2012, 2018), "held": (2018, 2020)}
LAGS = (0, 1, 3, 6, 12, 24)
HORIZON = 6
STRIDE = 3
JITTER_HALF = .05
JITTER_SEEDS = {"fit": 196607, "held": 196613}
SEEDS = (196643, 196657, 196661)
MODES = ("radii", "unsigned_axes", "relative_turning", "signed")
RESPONSES = ("log_future_speed", "log_increment_speed")
EPOCHS = 12
BATCH = 384
BOOTSTRAP = 5000
BOOTSTRAP_SEED = 196681


class ConditionalModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 4))

    def forward(self, state, target):
        mean, raw_scale = self.net(state).chunk(2, dim=-1)
        scale = .06 + 2.2 * (raw_scale - 1.2).sigmoid()
        error = (target - mean) / scale
        constant = math.lgamma(2.5) + .5 * math.log(5 * math.pi) - math.lgamma(3.)
        return constant + scale.log() + 3 * torch.log1p(error.square() / 5)


def jitter(windows, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    random = torch.rand(windows.shape, dtype=torch.float64, generator=rng).numpy()
    return windows.numpy().astype(np.float64) + JITTER_HALF * (2 * random - 1)


def cross_dot(unit, first, second):
    a, b = unit[..., first, :], unit[..., second, :]
    return np.stack(((a * b).sum(axis=-1), a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]), axis=-1)


def features(cohort, seed):
    winds = jitter(cohort["windows"], seed)
    anchors = np.arange(max(LAGS), data.LENGTH - HORIZON, STRIDE)
    histories = winds[:, anchors[:, None] - np.array(LAGS)]
    current = histories[..., 0, :]
    future = winds[:, anchors + HORIZON]
    speed = np.linalg.norm(histories, axis=-1)
    unit = histories / np.sqrt(.75**2 + speed[..., None]**2)
    east, north = np.moveaxis(unit, -1, 0)
    axis = np.stack((east*east - north*north, 2 * east * north), axis=-1)
    log_speed = np.log(speed.clip(min=.05))
    date = cohort["starts_utc"][:, None] + anchors[None].astype("timedelta64[h]")
    day = (date.astype("datetime64[D]") - date.astype("datetime64[Y]")).astype(int)
    hour = (date - date.astype("datetime64[D]")).astype("timedelta64[h]").astype(int)
    angles = np.stack((2 * math.pi * day / 365.25, 4 * math.pi * day / 365.25, 2 * math.pi * hour / 24), axis=-1)
    station = (cohort["stations"][:, None] == np.array(data.STATIONS)[None]).astype(float)
    station = np.broadcast_to(station[:, None], date.shape + (len(data.STATIONS),))
    common = np.concatenate((log_speed, speed / 8, station, np.sin(angles), np.cos(angles)), axis=-1)
    features_by_mode = {"radii": np.concatenate(((log_speed[..., 1:] - log_speed[..., :1])**2,
                                                  speed[..., 1:] / (3 + speed[..., 1:])), axis=-1),
                        "unsigned_axes": np.concatenate((axis[..., (0, 2, 3), :].reshape(date.shape + (6,)),
                                                         cross_dot(axis, 0, 2), cross_dot(axis, 0, 3)), axis=-1),
                        "relative_turning": np.concatenate([cross_dot(unit, i, j) for i, j in
                                                            ((0, 1), (0, 2), (0, 3), (0, 4), (2, 3))], axis=-1),
                        "signed": np.concatenate((unit[..., (0, 2, 3), :].reshape(date.shape + (6,)),
                                                  cross_dot(unit, 0, 2), cross_dot(unit, 0, 3)), axis=-1)}
    design = {key: np.concatenate((common, additions), axis=-1) for key, additions in features_by_mode.items()}
    counterfactual = design["signed"].copy()
    counterfactual[..., common.shape[-1]:common.shape[-1] + 6] *= -1
    target = np.stack((np.log(np.linalg.norm(future, axis=-1)), np.log(np.linalg.norm(future - current, axis=-1))), axis=-1)
    return design, target, counterfactual


def fit(train_x, train_y, held_x, held_y, seed, reverse=None):
    dimension = train_x.shape[-1]
    x = train_x.reshape(-1, dimension)
    y = train_y.reshape(-1, 2)
    mu, sigma = x.mean(axis=0), x.std(axis=0).clip(min=.005)
    center, scale = y.mean(axis=0), y.std(axis=0)
    x = torch.from_numpy((x - mu) / sigma).float()
    y = torch.from_numpy((y - center) / scale).float()
    valid_x = torch.from_numpy((held_x.reshape(-1, dimension) - mu) / sigma).double()
    valid_y = torch.from_numpy((held_y.reshape(-1, 2) - center) / scale).double()
    torch.manual_seed(seed)
    model = ConditionalModel(dimension)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.003)
    generator = torch.Generator().manual_seed(seed + 50000)
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 4:
            opt.param_groups[0]["lr"] *= .33
        for indices in torch.randperm(len(x), generator=generator).split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss = model(x[indices], y[indices]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
    model = model.double().eval()
    normalization = torch.from_numpy(np.log(scale))
    with torch.no_grad():
        fitted = (model(valid_x, valid_y) + normalization).numpy().reshape(held_y.shape).mean(axis=1)
        ablation = None
        if reverse is not None:
            paired_x = torch.from_numpy((reverse.reshape(-1, dimension) - mu) / sigma)
            ablation = (model(paired_x, valid_y) + normalization).numpy().reshape(held_y.shape).mean(axis=1)
    return fitted, ablation, sum(p.numel() for p in model.parameters())


def comparisons(values, months, stations, years):
    membership = np.unique(months)
    groups = [months == name for name in membership]
    counts = np.asarray([group.sum() for group in groups])
    weight = np.random.default_rng(BOOTSTRAP_SEED).multinomial(len(counts), np.ones(len(counts)) / len(counts), size=BOOTSTRAP)
    sample_count = weight @ counts
    records = {}
    for base, test in (("radii", "signed"), ("unsigned_axes", "signed"), ("relative_turning", "signed"),
                       ("radii", "unsigned_axes"), ("radii", "relative_turning"), ("signed_reversed_heading", "signed")):
        delta = values[base] - values[test]
        totals = np.stack([delta[group].sum(axis=0) for group in groups])
        draws = (weight @ totals) / sample_count[:, None]
        records[f"{base}_minus_{test}"] = {
            "mean_by_response": delta.mean(axis=0).tolist(), "month_block_percentile_95": np.quantile(draws, [.025, .975], axis=0).T.tolist(),
            "positive_month_clusters": (totals > 0).sum(axis=0).tolist(),
            "mean_by_station": {key: delta[stations == key].mean(axis=0).tolist() for key in data.STATIONS},
            "mean_by_year": {year: delta[years == year].mean(axis=0).tolist() for year in np.unique(years)}}
    return records


def run():
    torch.set_num_threads(2)
    cohorts, audit = data._load_cohorts(data.CACHE, SPLITS, data._read_archive)
    reference = json.loads(data.AUDIT.read_text(encoding="utf-8"))
    assert len(audit["files"]) == 24
    assert all(meta["sha256"] == reference["files"][file]["sha256"] for file, meta in audit["files"].items())
    train_x, train_y, _ = features(cohorts["fit"], JITTER_SEEDS["fit"])
    held_x, held_y, counterfactual = features(cohorts["held"], JITTER_SEEDS["held"])
    values, trials = {}, {}
    for mode in MODES:
        records = [fit(train_x[mode], train_y, held_x[mode], held_y, seed, counterfactual if mode == "signed" else None)
                   for seed in SEEDS]
        values[mode] = np.mean([row[0] for row in records], axis=0)
        trials[mode] = {"parameters": records[0][2], "per_seed_held_nll": [row[0].mean(axis=0).tolist() for row in records],
                        "held_nll": values[mode].mean(axis=0).tolist()}
        if mode == "signed":
            values["signed_reversed_heading"] = np.mean([row[1] for row in records], axis=0)
        print(f"Finished NDBC diagnostic arm {mode}", flush=True)
    months = cohorts["held"]["months"]
    stations = cohorts["held"]["stations"]
    years = np.array([label[:4] for label in months])
    result = {"device": "cpu", "dataset": "archived NDBC standard meteorology original train-period files only",
              "splits": SPLITS, "source_archive_sha256": {name: meta["sha256"] for name, meta in audit["files"].items()},
              "cohorts": audit["cohorts"], "jitter_half_width_m_s": JITTER_HALF, "jitter_seeds": JITTER_SEEDS,
              "seeds": SEEDS, "epochs": EPOCHS, "batch": BATCH, "lags_h": LAGS, "horizon_h": HORIZON,
              "anchor_stride_hours": STRIDE, "events_per_window": held_y.shape[1], "responses": RESPONSES,
              "utc_month_cluster_count": len(np.unique(months)), "bootstrap_draws": BOOTSTRAP,
              "cohort_counts": audit["eligible_totals"], "fits": trials,
              "paired_improvements": comparisons(values, months, stations, years),
              "held_windows": [{"utc_start": str(start), "station": name, "month": month,
                                "nll_by_response": {mode: score[i].tolist() for mode, score in values.items()}}
                               for i, (start, name, month) in enumerate(zip(cohorts["held"]["starts_utc"], stations, months, strict=True))]}
    expected = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(expected):
            raise AssertionError(f"NDBC training-period replay disagrees with {OUTPUT}")
    else:
        OUTPUT.write_text(expected, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
