import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_fit as fit
from experiments.zebrafish_motion_audit import _calibration, _common, _load_cases, _locked_source_metadata, _read, _verify_lock, _write_once
from experiments.zebrafish_motion_capacity_audit import _lock, _model_bundle
from experiments.zebrafish_physical_replay import physical_losses
from experiments.zebrafish_trial_statistics import TrialDesign


ROOT = Path(__file__).parent / "results"
OUTPUT = ROOT / "zebrafish_temporal_shape_diagnostic_refined.json"
PHASE = "pre_phase_wide"
TEMPORAL = "pre_temporal"
WINDOWS_PER_TRIAL = 4
KINDS = ("detail_angle", "total_pair_energy", "detail_energy_share")
QUADRATURE_START = 64
QUADRATURE_LIMIT = 512
QUADRATURE_ATOL = .005


@lru_cache(maxsize=8)
def _nodes(size):
    a, b = np.polynomial.legendre.leggauss(size)
    return torch.from_numpy(a), torch.from_numpy(b)


def _selected(cohort):
    rows = []
    for trial in np.unique(cohort.trial_ids):
        options = np.flatnonzero(cohort.trial_ids == trial)
        ranks = (np.arange(WINDOWS_PER_TRIAL) * 2 + 1) * len(options) // (2 * WINDOWS_PER_TRIAL)
        rows.extend(options[ranks])
    return np.asarray(rows)


def _pair_geometry(physical, pair):
    rows = torch.arange(len(physical))
    low, high = physical[rows, pair * 2], physical[rows, pair * 2 + 1]
    mean, detail = (low + high) / math.sqrt(2), (low - high) / math.sqrt(2)
    e_mean, e_detail = mean.square().sum(-1) / 2, detail.square().sum(-1) / 2
    total = e_mean + e_detail
    if not ((e_mean > 0) & (e_detail > 0)).all():
        raise ValueError("the diagnostic slices require nonzero pair mean and detail axes")
    return mean, detail, total, e_detail / total


def _pair_windows(source, pair, mean_values, detail_values):
    rows, quadrature = mean_values.shape[:2]
    result = source[:, None].expand(rows, quadrature, -1, -1).clone()
    indices = torch.arange(rows)
    result[indices, :, pair * 2, :] = (mean_values + detail_values) / math.sqrt(2)
    result[indices, :, pair * 2 + 1, :] = (mean_values - detail_values) / math.sqrt(2)
    return result.flatten(0, 1)


def _quadrature(kind, size, physical, pair, scale):
    mean, detail, total, share = _pair_geometry(physical, pair)
    if kind == "detail_angle":
        angles = torch.arange(size, dtype=torch.float64) * (2 * math.pi / size)
        unit = torch.stack((angles.cos(), angles.sin()), dim=-1)
        means = mean[:, None].expand(-1, size, -1)
        details = detail.norm(dim=-1)[:, None, None] * unit[None]
        logweight = means.new_full((1, size), math.log(2 * math.pi / size))
        observed_jacobian = torch.zeros_like(total)
    else:
        nodes, weights = _nodes(size)
        if kind == "total_pair_energy":
            log_observed = (total / scale**2).log().clamp(-22, 6)
            lower = torch.stack((torch.full_like(log_observed, -23), log_observed - .8, log_observed + .8), dim=-1)
            upper = torch.stack((log_observed - .8, log_observed + .8, torch.full_like(log_observed, 7)), dim=-1)
            spans = (upper - lower) / 2
            centers = (upper + lower) / 2
            energies = scale**2 * (centers[..., None] + spans[..., None] * nodes).exp().flatten(-2)
            dilation = (energies / total[:, None]).sqrt()[..., None]
            means, details = dilation * mean[:, None], dilation * detail[:, None]
            logweight = (spans[..., None] * weights).flatten(-2).log() + 2 * energies.log()
            observed_jacobian = total.log()
        else:
            span = 23.
            candidate_share = (nodes * span).sigmoid()
            means = mean[:, None] * ((1 - candidate_share) / (1 - share[:, None])).sqrt()[..., None]
            details = detail[:, None] * (candidate_share / share[:, None]).sqrt()[..., None]
            logweight = (span * weights * candidate_share * (1 - candidate_share)).log()
            observed_jacobian = torch.zeros_like(total)
    return _pair_windows(physical, pair, means, details), logweight, observed_jacobian


def _integral(model, mixture, size, kind, physical, pair, scale):
    candidate, weight, observed_jacobian = _quadrature(kind, size, physical, pair, scale)
    density = torch.from_numpy(-physical_losses(model, candidate, mixture) * fit.TOKENS).reshape(len(physical), -1)
    return torch.logsumexp(density + weight, dim=-1).numpy(), observed_jacobian.numpy()


def _slice_score(model, mixture, kind, physical, pair, scale, full_nll):
    nodes = QUADRATURE_START
    normalizer, jacobian = _integral(model, mixture, nodes, kind, physical, pair, scale)
    active = np.arange(len(physical))
    difference = np.full(len(physical), np.inf)
    final_size = np.full(len(physical), nodes, dtype=np.int64)
    while len(active) and nodes < QUADRATURE_LIMIT:
        nodes *= 2
        fresh, _ = _integral(model, mixture, nodes, kind, physical[active], pair[active], scale)
        difference[active] = np.abs(fresh - normalizer[active])
        normalizer[active] = fresh
        final_size[active] = nodes
        active = active[difference[active] > QUADRATURE_ATOL]
    nll = normalizer + fit.TOKENS * full_nll - jacobian
    multiplier = 3 if kind == "total_pair_energy" else 1
    return nll, {"max_log_normalizer_grid_difference": float(difference.max()),
                 "mean_log_normalizer_grid_difference": float(difference.mean()),
                 "cases_above_grid_comparison_tolerance": len(active),
                 "maximum_nodes": int(final_size.max()) * multiplier, "average_nodes": float(final_size.mean()) * multiplier}


def _order_probe(model, mixture, physical, full_nll, permutations):
    rows = torch.arange(len(physical))[:, None]
    paired = physical.unflatten(-2, (physical.shape[-2] // 2, 2))
    scrambled = paired[rows, permutations].flatten(-3, -2)
    within = physical_losses(model, scrambled, mixture)
    order = torch.arange(len(physical) - 1, -1, -1)
    row_reversal = physical_losses(model, physical[order], mixture)[::-1]
    return within - full_nll, float(np.max(np.abs(full_nll - row_reversal)))


def _fit_pair(row, bundle, chart, common, physical, take):
    model, _ = _model_bundle(row, bundle, chart, common[row["seed"]])
    expected = np.asarray(row["validation"]["window_losses"])[take]
    actual = physical_losses(model, physical, bundle["mixture"])
    error = float(np.max(np.abs(actual - expected)))
    if error >= 3e-10:
        raise FloatingPointError((row["local_checkpoint"], error))
    return model, actual, error


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    primary_config = _read(fit.OUTPUT / "config.json")
    frozen = _read(fit.OUTPUT / "common_fits.json")
    primary_sha = _verify_lock(primary_config, fit.ledger(), frozen)
    rows = capacity.ledger()
    capacity_sha = _lock(primary_sha, rows)
    _, trials, archive = _locked_source_metadata()
    cohort, development, _, receipt = _load_cases("development", trials, archive)
    take = _selected(cohort)
    physical = development[take]
    pair = torch.arange(len(physical)) % (fit.TOKENS // 2)
    definitions = {name: (row["group_size"], row["illumination"]) for name, row in trials.items()
                   if row["split"] == "development"}
    design = TrialDesign(cohort.trial_ids[take], definitions, bootstrap_seed=94111, bootstrap_draws=10000)
    rng = np.random.default_rng(774812)
    permutations = torch.from_numpy(np.stack([rng.permutation(fit.TOKENS // 2) for _ in take]))
    bundle = fit.read_bundle()
    chart, _ = _calibration(bundle)
    common = _common(frozen)
    records = {name: [] for name in (PHASE, TEMPORAL)}
    for name in records:
        for seed in fit.SEEDS:
            row, = [item for item in rows if (item["budget"], item["name"], item["seed"]) == ("updates", name, seed)]
            model, baseline, error = _fit_pair(row, bundle, chart, common, physical, take)
            slice_scores, accuracy = {}, {}
            for kind in KINDS:
                slice_scores[kind], accuracy[kind] = _slice_score(
                    model, bundle["mixture"], kind, physical, pair, bundle["rms_m_s"], baseline)
            order_change, different_window_order = _order_probe(model, bundle["mixture"], physical, baseline, permutations)
            records[name].append({"seed": seed, "base_replay_max_error": error, "row_order_max_error": different_window_order,
                                  "quadrature_checks": accuracy, "physical_nll": baseline.tolist(),
                                  "pair_order_scramble_nll_change": order_change.tolist(),
                                  "conditional_nll": {kind: values.tolist() for kind, values in slice_scores.items()}})
            print(name, seed, {kind: (float(values.mean()), accuracy[kind]["cases_above_grid_comparison_tolerance"])
                               for kind, values in slice_scores.items()}, flush=True)

    metrics = {}
    for kind in KINDS:
        chosen = {name: [row["conditional_nll"][kind] for row in records[name]] for name in records}
        metrics[kind] = design.contrast(chosen[PHASE], chosen[TEMPORAL])
    for kind in ("physical_nll", "pair_order_scramble_nll_change"):
        arrays = {name: [row[kind] for row in records[name]] for name in records}
        metrics[kind] = design.contrast(arrays[PHASE], arrays[TEMPORAL]) | {
            "equal_stratum_means": {name: design.arm(values)["equal_stratum_mean"] for name, values in arrays.items()}}
    keys = [{"trial": cohort.trial_ids[index], "start_frame": int(cohort.start_frames[index]),
             "fish": int(cohort.fish_indices[index]), "adjacent_pair": int(slot)}
            for index, slot in zip(take, pair, strict=True)]
    result = {
        "scope": "Development-only exploratory conditionals and ordering probes with recorded fixed 600-update checkpoints.",
        "whole_window_comparison": "Phase minus temporal in nats per physical velocity vector.",
        "conditional_comparisons": "Phase minus temporal conditional NLLs in each named coordinate, not additive into window NLL.",
        "conditioning": {
            "detail_angle": "Hold the pair mean, detail radius and other 14 tokens fixed.",
            "total_pair_energy": "Hold detail energy share, both directions, and other 14 tokens fixed. The polar Jacobian is proportional to total pair energy.",
            "detail_energy_share": "Hold total pair energy, both directions, and other 14 tokens fixed.",
        },
        "ordering": "The independent scoring batch can be reordered without changing likelihood. The within-window probe permutes intact adjacent pairs and preserves their Cartesian values, angles and energies.",
        "trial_design": design.metadata(), "resolved_absolute_log_normalizer_tolerance": QUADRATURE_ATOL,
        "energy_integration_range_relative_to_squared_train_rms": [math.exp(-23), math.exp(7)],
        "energy_quadrature_subdivision": "Three log-energy intervals with high resolution around the observed pair energy.",
        "energy_share_integration_range": [1 / (1 + math.exp(23)), 1 / (1 + math.exp(-23))],
        "primary_lock_sha256_lf": primary_sha, "capacity_lock_sha256_lf": capacity_sha,
        "development_raw_velocity_sha256": receipt["raw_velocity_sha256_le_f64"],
        "cases": keys, "metrics": metrics, "checkpoints": records,
        "maximum_row_order_replay_error": max(row["row_order_max_error"] for group in records.values() for row in group),
    }
    _write_once(OUTPUT, result)


if __name__ == "__main__":
    main()
