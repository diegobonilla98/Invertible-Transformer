import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import noaa_ndbc_data
from experiments import stage_e_noaa_wind as wind


ROOT = Path(__file__).parent / "results"
ARMS = ("signed", "axis", "energy")
LAGS = ((1, 2), (3, 8), (9, 32))
SEED = 702531


def _design(state):
    pair = torch.view_as_complex(state.contiguous()).unflatten(-1, (-1, 2))
    z, w = pair.unbind(-1)
    radii = pair.abs()
    q = z.square() * w.conj()
    energy = q.abs().square()
    signed = q / (1 + energy).sqrt()
    axis = signed.square() / (0.04 + signed.abs().square()).sqrt()
    energy = energy / (1 + energy)
    energetic = torch.stack((energy, energy.square()), dim=-1)
    descriptors = {"signed": torch.view_as_real(signed), "axis": torch.view_as_real(axis), "energy": energetic}
    distance = torch.arange(pair.shape[-2])
    distance = (distance[:, None] - distance[None]).abs()
    e = energy
    affinity = (-2 * (e[..., None] - e[..., None, :]).square()).exp()
    weights = []
    for lower, upper in LAGS:
        weights.append(affinity * ((distance >= lower) & (distance <= upper)))
    shared = torch.cat((radii.log1p(), torch.view_as_real(signed)), dim=-1)
    arms = {
        name: torch.cat((shared, *(weight @ values / weight.sum(dim=-1, keepdim=True) for weight in weights)), dim=-1)
        for name, values in descriptors.items()
    }
    return arms, z / z.abs()


def _density(model, features, unit):
    logits = model(features)
    amplitude = torch.view_as_complex(logits.contiguous())
    center = 0.94 * amplitude / (1 + amplitude.abs().square()).sqrt()
    square = center.abs().square()
    log_change = torch.log1p(-square) - torch.log1p(square - 2 * (center.conj() * unit).real)
    return math.log(2 * math.pi) - log_change


def _fit(train, train_angle, test, test_angle):
    mean = train.mean(dim=(0, 1))
    scale = train.std(dim=(0, 1)).clamp_min(0.005)
    train, test = ((data - mean) / scale for data in (train, test))
    torch.manual_seed(SEED)
    model = nn.Sequential(nn.Linear(train.shape[-1], 16), nn.Tanh(), nn.Linear(16, 2)).double()
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=36, line_search_fn="strong_wolfe")

    def objective():
        optimizer.zero_grad()
        loss = _density(model, train, train_angle).mean()
        loss = loss + 0.00015 * sum(weight.square().sum() for weight in model.parameters())
        loss.backward()
        return loss

    optimizer.step(objective)
    window = _density(model, test, test_angle).detach().mean(dim=-1)
    return {"mean": float(window.mean()), "parameters": sum(x.numel() for x in model.parameters()), "per_window": window.tolist()}


def _interval(values, months):
    rng = np.random.default_rng(SEED)
    occupied = np.unique(months)
    sums = np.array([values[months == month].sum() for month in occupied])
    counts = np.array([np.count_nonzero(months == month) for month in occupied])
    draw = rng.integers(len(occupied), size=(5000, len(occupied)))
    scores = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return {"mean": float(values.mean()), "month_interval": np.quantile(scores, [0.025, 0.975]).tolist()}


def _evaluate(train, dev, months, stations):
    train_data, train_angle = _design(train)
    dev_data, dev_angle = _design(dev)
    fitted = {name: _fit(train_data[name], train_angle, dev_data[name], dev_angle) for name in ARMS}
    report = {"arms": fitted, "signed_minus_reference": {}}
    for name in ("axis", "energy"):
        diff = np.asarray(fitted["signed"]["per_window"]) - fitted[name]["per_window"]
        report["signed_minus_reference"][name] = {
            **_interval(diff, months),
            "by_station": {station: float(diff[stations == station].mean()) for station in np.unique(stations)},
        }
    return report


def main():
    torch.set_num_threads(3)
    cohorts, _ = noaa_ndbc_data.load_development()
    train = wind.jitter(cohorts["train"]["windows"], wind.TRAIN_JITTER[0]).double()
    test = wind.jitter(cohorts["development"]["windows"], wind.DEVELOPMENT_JITTER).double()
    months = cohorts["development"]["months"]
    stations = cohorts["development"]["stations"]
    saved = torch.load(wind.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True)
    chart, _, prefix = wind.restore_calibration(saved)
    report = {
        "data": "NOAA 2012–2019 train and 2020–2021 reused development windows",
        "quantity": "normalized conditional angle NLL in nats per modeled angle",
        "train_windows": len(train),
        "development_windows": len(test),
        "raw_signed_vectors": _evaluate(train, test, months, stations),
        "historical_frozen_chart_and_odds": _evaluate(prefix(chart.forward(train)[0])[0], prefix(chart.forward(test)[0])[0], months, stations),
    }
    (ROOT / "noaa_signed_phase_probe.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({name: row["signed_minus_reference"] for name, row in report.items() if isinstance(row, dict)}, flush=True)


if __name__ == "__main__":
    main()
