import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from experiments import stage_e_jena_haar_residual as runner
from experiments import stage_e_noaa_wind as wind
from experiments import uci_electricity_data as data
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow, transform_batch
from experiments.stage_e_jena_wind import SpectralPreprocessor
from src.architectures.circulant_whitening import CirculantWhitening, PositionWhitening
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.haar_energy_calibration import HaarConjugate, packed_haar
from src.evaluators.energy_odds_dilation import fit_dilations


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_uci_electricity_v1"
PROTOCOL = ROOT / "research" / "uci_electricity_fit_protocol.md"
DEVICE = "cuda"
SEEDS = (7331, 7349, 7369)
MODELS = wind.MODELS
BUDGETS = wind.BUDGETS
ACTIVE_SEED = None
BOOTSTRAP_SEED = 73717
BOOTSTRAP_DRAWS = 10000
MARGIN = 0.005


class PhysicalPowerChart:
    def __init__(self, base, scale):
        self.base, self.scale = base, scale

    def forward(self, physical):
        physical = physical.double()
        transformed = (physical / self.scale).asinh()
        charted, whitened_logdet = self.base.forward(transformed)
        change = -torch.hypot(physical, torch.full_like(physical, self.scale)).log().sum(dim=(-2, -1))
        return charted, whitened_logdet + change

    def inverse(self, charted):
        restored, whitened_logdet = self.base.inverse(charted)
        physical = self.scale * restored.sinh()
        change = torch.hypot(physical, torch.full_like(physical, self.scale)).log().sum(dim=(-2, -1))
        return physical, whitened_logdet + change


def build_prefix(length, chronological, haar):
    first = EnergyOddsTree(2, group_size=length).double().set_strengths(tuple(chronological))
    second = EnergyOddsTree(2, group_size=length).double().set_strengths(tuple(haar))
    return runner.FrozenPrefix(first, HaarConjugate(second)).requires_grad_(False)


@torch.no_grad()
def fit_calibration(cohort):
    median = float(np.median(cohort["median_training_kw"]))
    if not 0 < median < np.inf:
        raise ValueError("the training panel requires finite positive medians")
    first = data.jitter(cohort, data.TRAIN_JITTER_SEEDS[0])
    length = first.shape[-2]
    log_readings = (first.double() / median).asinh()
    initial = SpectralPreprocessor(log_readings)
    spectral = initial.forward(log_readings)
    position = PositionWhitening(spectral, floor=0.005)
    lag = CirculantWhitening(position(spectral)[0], lag=24, floor=0.005, periodic=True)
    base = wind.PhysicalChart(initial, position, lag)
    chart = PhysicalPowerChart(base, median)
    whitened = chart.forward(first)[0]
    density = IsotropicScaleMixture.fit(whitened, components=16, updates=200)
    chronological = fit_dilations(whitened.numpy())
    odds = EnergyOddsTree(2, group_size=length).double().set_strengths(tuple(chronological))
    haar = fit_dilations(packed_haar(odds(whitened)[0]).numpy())
    return {"chart": base.state(), "mixture": density.state_dict(), "scale_kw": median, "length": length,
            "chronological_strengths": chronological, "haar_strengths": haar}


def restore_calibration(saved):
    chart = PhysicalPowerChart(wind.PhysicalChart.restore(saved["chart"]), saved["scale_kw"])
    mixture = saved["mixture"]
    prior = IsotropicScaleMixture(mixture["log_weights"].exp(), mixture["variances"])
    prior.load_state_dict(mixture)
    prefix = build_prefix(saved["length"], saved["chronological_strengths"], saved["haar_strengths"])
    return chart, prior, prefix


@torch.no_grad()
def prepare(cohorts, saved, training):
    chart, prior, prefix = restore_calibration(saved)
    held = data.jitter(cohorts["development"], data.DEVELOPMENT_JITTER_SEED)
    validation, correction = chart.forward(held)
    moved, first = prefix(validation)
    decoded, inverse = prefix.inverse(moved)
    recovered, opposite = chart.inverse(decoded)
    state_gap = float(((recovered - held).abs() / (1 + held.abs())).max())
    logdet_gap = float((first + inverse + correction + opposite).abs().max())
    if not state_gap < 1e-10 or not logdet_gap < 1e-8:
        raise FloatingPointError((state_gap, logdet_gap))
    losses = -(prior.log_density(moved) + correction + first) / (saved["length"] * 2)
    audit = {"scale_kw": saved["scale_kw"], "static_nll": float(losses.mean()), "static_window_losses": losses.tolist(),
             "physical_chart_prefix_relative_closure": state_gap, "logdet_closure": logdet_gap,
             "chronological_strengths": saved["chronological_strengths"], "haar_strengths": saved["haar_strengths"],
             "mixture_weights": prior.log_weights.exp().tolist(), "mixture_variances": prior.variances.tolist()}
    prior, prefix = (module.to(device=DEVICE, dtype=torch.float32) for module in (prior, prefix))
    views = None
    if training:
        physical = cohorts["train"]
        spectral = [chart.forward(data.jitter(physical, seed))[0].float() for seed in data.TRAIN_JITTER_SEEDS]
        views = transform_batch(prefix, torch.cat(spectral).to(DEVICE))[0]
    return views, validation.float().to(DEVICE), correction.float().to(DEVICE), prior, prefix, audit


def study_source():
    receipt = json.loads(data.OUTPUT.read_text(encoding="utf-8"))
    if len(receipt["partitions"]["confirmation"]["raw_line_sha256"]) != 64:
        raise ValueError("reserve digest is missing from the eligibility record")
    for split in data.SPLITS:
        cache = data.CACHE / f"{split}_hourly.npz"
        recorded = receipt["cache_receipts"][split]
        if file_sha256(cache) != recorded["sha256"] or cache.stat().st_size != recorded["bytes"]:
            raise ValueError(f"{split} hourly cache disagrees with the fixed source receipt")
    return receipt


def fit_rows(cohorts, saved, path, length):
    training = length == data.LENGTHS[0]
    train, validation, correction, prior, prefix, audit = prepare(cohorts, saved, training)
    wind.write(OUTPUT / f"calibration_{length}.json", audit)
    print("electricity static development", length, audit["static_nll"], flush=True)
    if not training:
        return compare_length_transfer(path, validation, correction, prior, prefix, length)
    capture = OUTPUT / "capture_audit.json"
    if not capture.is_file():
        wind.write(capture, {name: runner.audit(name, train, prior, wind.build) for name in MODELS})
    rows = read_runs(path)
    seen = {(row["seed"], row["budget"], row["name"]) for row in rows}
    expected = {(seed, budget, name) for seed in SEEDS for budget in BUDGETS for name in MODELS}
    if len(seen) != len(rows) or not seen <= expected:
        raise ValueError("the development archive contains an unexpected set of runs")
    for seed in SEEDS if ACTIVE_SEED is None else (ACTIVE_SEED,):
        offset = seed % len(MODELS)
        for budget in BUDGETS:
            for name in MODELS[offset:] + MODELS[:offset]:
                if (seed, budget, name) in seen:
                    continue
                row = runner.fit(name, budget, seed, train, validation, correction, prior, prefix,
                                 factory=wind.build, output=OUTPUT)
                append(path, row)
                rows.append(row)
                print("electricity", name, budget, seed, row["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    return rows


def read_runs(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def append(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, allow_nan=False) + "\n")


@torch.no_grad()
def compare_length_transfer(path, validation, correction, prior, prefix, length):
    primary = read_runs(OUTPUT / "runs.jsonl")
    rows = read_runs(path)
    seen = {row["local_checkpoint"] for row in rows}
    for row in primary:
        checkpoint = row["local_checkpoint"]
        if checkpoint in seen:
            continue
        model = wind.build(row["name"]).to(DEVICE).eval()
        model.load_state_dict(torch.load(OUTPUT / checkpoint, map_location="cpu", weights_only=True))
        flow = FrozenOddsFlow(prefix, model).eval()
        scored = runner.temporal.score(flow, validation, correction, prior,
                                       torch.Generator(device=DEVICE).manual_seed(24919))
        if not (scored["state_closure_max"] < 2e-4 and scored["logdet_closure_max"] < 1e-2):
            raise FloatingPointError((checkpoint, scored["state_closure_max"], scored["logdet_closure_max"]))
        entry = (row | {"validation": scored, "transfer_length": length})
        append(path, entry)
        rows.append(entry)
    return rows


def summarize(rows, cohort):
    months = np.asarray(cohort["months"], dtype=str)
    result = {}
    for budget in BUDGETS:
        scores = {name: {row["seed"]: np.asarray(row["validation"]["window_losses"], dtype=np.float64)
                         for row in rows if row["budget"] == budget and row["name"] == name} for name in MODELS}
        result[budget] = summarize_scores(scores, months)
    return result


def summarize_scores(scores, months):
    groups, labels = np.unique(months, return_inverse=True)
    counts = np.bincount(labels)
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    draws = generator.integers(len(groups), size=(BOOTSTRAP_DRAWS, len(groups)))
    resampled = counts[draws].sum(axis=-1)
    arrays = {}
    for name in MODELS:
        if set(scores[name]) != set(SEEDS):
            raise ValueError(f"{name} is missing one or more registered seed fits")
        rays = np.stack([scores[name][seed] for seed in SEEDS])
        if rays.shape != (len(SEEDS), len(months)) or not np.isfinite(rays).all():
            raise ValueError(f"{name} has invalid window-level scores")
        arrays[name] = rays
    primary = arrays[wind.CANDIDATE].mean(axis=0)
    comparisons = {}
    for name in (*wind.PRIMARY, *wind.SECONDARY):
        difference = primary - arrays[name].mean(axis=0)
        totals = np.bincount(labels, weights=difference)
        boot = totals[draws].sum(axis=-1) / resampled
        comparisons[name] = {"candidate_minus_reference": float(difference.mean()),
                             "two_sided_95": np.quantile(boot, (0.025, 0.975)).tolist(),
                             "one_sided_95_upper": float(np.quantile(boot, 0.95)),
                             "month_sums": totals.tolist(),
                             "leave_one_month_out_means": ((totals.sum() - totals) / (counts.sum() - counts)).tolist()}
    return {"months": groups.tolist(), "month_counts": counts.tolist(), "comparisons": comparisons,
            "arms": {name: {"nll": float(values.mean()), "seed_means": values.mean(axis=-1).tolist(),
                            "seed_sd": float(values.mean(axis=-1).std(ddof=1))} for name, values in arrays.items()}}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    receipt = study_source()
    config = {"protocol_sha256": file_sha256(PROTOCOL), "data_sha256": file_sha256(data.OUTPUT),
              "panel_archive_sha256": receipt["archive_sha256"], "settings": {"seeds": list(SEEDS), "models": list(MODELS),
                                                                           "budgets": list(BUDGETS)},
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "cuda": torch.version.cuda}
    path = OUTPUT / "config.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("the saved electricity development comparison used a different configuration")
    wind.write(path, config)
    for length in data.LENGTHS:
        cohorts = data.load_development(length=length)
        calibration = OUTPUT / f"calibration_{length}.pt"
        if not calibration.is_file():
            started = time.perf_counter()
            torch.save(fit_calibration(cohorts["train"]), calibration)
            print("electricity calibration CPU seconds", length, time.perf_counter() - started, flush=True)
        saved = torch.load(calibration, map_location="cpu", weights_only=True)
        file = "runs.jsonl" if length == data.LENGTHS[0] else f"transfer_{length}.jsonl"
        rows = fit_rows(cohorts, saved, OUTPUT / file, length)
        if len(rows) == len(SEEDS) * len(MODELS) * len(BUDGETS):
            wind.write(OUTPUT / f"summary_{length}.json", summarize(rows, cohorts["development"]))
        else:
            return


if __name__ == "__main__":
    main()
