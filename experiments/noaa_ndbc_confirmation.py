import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.noaa_ndbc_data import GRID_EPOCH, LENGTH, RESERVED_YEARS, STATIONS


CONFIRMATION_PERIOD = (f"{RESERVED_YEARS[0]}-01-01", f"{RESERVED_YEARS[-1] + 1}-01-01")
NONINFERIORITY_MARGIN = 0.005
JITTER_HALF_WIDTH = 0.05


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _array_sha256(values, dtype):
    canonical = np.ascontiguousarray(values, dtype=dtype)
    return hashlib.sha256(canonical.tobytes(order="C")).hexdigest()


def _utc_strings(values):
    return [f"{value}Z" for value in np.datetime_as_string(values, unit="h")]


def _cluster_design(cohort):
    windows = cohort["windows"]
    stations = np.asarray(cohort["stations"], dtype=str)
    starts = np.asarray(cohort["starts_utc"], dtype="datetime64[ns]")
    hourly = starts.astype("datetime64[h]")
    count = len(windows)
    if (windows.dtype != torch.float32 or tuple(windows.shape) != (count, LENGTH, 2) or count == 0
            or stations.shape != (count,) or starts.shape != (count,)):
        raise ValueError("use a nonempty cohort with FP32 windows and one station and UTC start per window")
    if np.isnat(starts).any() or (starts != hourly).any() or not np.isin(stations, STATIONS).all():
        raise ValueError("confirmation metadata has an invalid UTC hour or station")
    start, stop = (np.datetime64(value, "h") for value in CONFIRMATION_PERIOD)
    hours = (hourly - GRID_EPOCH).astype(np.int64)
    if ((hourly < start).any() or (hourly + np.timedelta64(LENGTH, "h") > stop).any()
            or (hours % LENGTH != 0).any()):
        raise ValueError("confirmation windows must stay inside the reserved period and the fixed UTC grid")
    order = np.lexsort((stations, hours))
    duplicate = (stations[1:] == stations[:-1]) & (hours[1:] == hours[:-1])
    if not np.array_equal(order, np.arange(count)) or duplicate.any():
        raise ValueError("use unique windows in UTC-start and station order")
    months = hourly.astype("datetime64[M]")
    if not np.array_equal(months.astype(str), np.asarray(cohort["months"], dtype=str)):
        raise ValueError("cohort month labels disagree with UTC window starts")
    calendar = np.arange(start.astype("datetime64[M]"), stop.astype("datetime64[M]"), np.timedelta64(1, "M"))
    indices = np.searchsorted(calendar, months)
    return stations, hourly, hours, calendar, indices


def prepare_confirmation(cohort, *, jitter_seed, jitter_half_width=JITTER_HALF_WIDTH):
    if type(jitter_seed) is not int or jitter_seed < 0 or not math.isfinite(jitter_half_width) or jitter_half_width < 0:
        raise ValueError("use a nonnegative integer jitter seed and a finite nonnegative half-width")
    stations, starts, _, _, _ = _cluster_design(cohort)
    raw = cohort["windows"].detach().cpu().contiguous()
    if not raw.isfinite().all():
        raise ValueError("confirmation wind observations must be finite")
    generator = torch.Generator(device="cpu").manual_seed(jitter_seed)
    perturbation = torch.rand(raw.shape, dtype=torch.float64, device="cpu", generator=generator) * 2 * jitter_half_width - jitter_half_width
    jittered = (raw.double() + perturbation).float()
    utc = _utc_strings(starts)
    ordered_keys = json.dumps(list(zip(stations.tolist(), utc)), separators=(",", ":"), ensure_ascii=True).encode("ascii")
    audit = {"raw_windows_sha256_le_f32": _array_sha256(raw.numpy(), "<f4"),
             "perturbation_sha256_le_f64": _array_sha256(perturbation.numpy(), "<f8"),
             "jittered_windows_sha256_le_f32": _array_sha256(jittered.numpy(), "<f4"),
             "station_start_keys_sha256": hashlib.sha256(ordered_keys).hexdigest(),
             "jitter_seed": jitter_seed, "jitter_half_width_m_s": jitter_half_width,
             "jitter_rule": "one FP64 CPU torch.rand stream in UTC-start and station order; add in FP64, then cast to FP32",
             "numpy_version": np.__version__, "torch_version": str(torch.__version__)}
    return jittered, audit


def _intervals(difference, indices, month_counts, draws):
    monthly_sum = np.bincount(indices, weights=difference, minlength=len(month_counts))
    occupied = int(np.count_nonzero(month_counts))
    record = {"candidate_minus_reference": float(difference.mean()), "occupied_months": occupied,
              "monthly_difference_sums": monthly_sum.tolist()}
    if occupied < 2:
        return record | {"one_sided_95_upper": None, "two_sided_95": None, "bootstrap_support": 0}
    draws_count = month_counts[draws].sum(axis=-1)
    support = draws_count > 0
    if not support.any():
        return record | {"one_sided_95_upper": None, "two_sided_95": None, "bootstrap_support": 0}
    replicas = monthly_sum[draws[support]].sum(axis=-1) / draws_count[support]
    return record | {"one_sided_95_upper": float(np.quantile(replicas, 0.95)),
                     "two_sided_95": np.quantile(replicas, (0.025, 0.975)).tolist(),
                     "bootstrap_support": int(support.sum())}


def _seed_scores(losses, count):
    prepared = {}
    for name, mapping in losses.items():
        if not mapping or any(type(seed) is not int for seed in mapping):
            raise ValueError("each arm needs at least one uniquely labeled integer seed")
        prepared[name] = {seed: np.asarray(mapping[seed], dtype=np.float64) for seed in sorted(mapping)}
        if any(value.shape != (count,) or not np.isfinite(value).all() for value in prepared[name].values()):
            raise ValueError("each seed needs one finite NLL per cohort window")
    return prepared


def _arm_means(scores, keep):
    results = {}
    for name, group in scores.items():
        seed_means = {seed: float(value[keep].mean()) for seed, value in group.items()}
        spread = float(np.std(list(seed_means.values()), ddof=1)) if len(seed_means) > 1 else None
        results[name] = {"nll_nats_per_coord": float(np.mean(list(seed_means.values()))),
                         "seed_sd": spread, "seed_means": seed_means}
    return results


def _comparison_labels(groups, candidate, references, secondary):
    references, secondary = tuple(references), tuple(secondary)
    compared = (*references, *secondary)
    if not references or candidate in compared or len(set(compared)) != len(compared):
        raise ValueError("choose a candidate and distinct primary and secondary controls")
    if candidate not in groups or any(name not in groups or groups[name].keys() != groups[candidate].keys() for name in compared):
        raise ValueError("paired model comparisons require identical seed IDs")
    return references, secondary


def _validate_inference(bootstrap_seed, bootstrap_draws, noninferiority_margin):
    if (type(bootstrap_seed) is not int or bootstrap_seed < 0 or type(bootstrap_draws) is not int or bootstrap_draws < 1
            or not math.isfinite(noninferiority_margin) or noninferiority_margin < 0):
        raise ValueError("use a fixed nonnegative bootstrap seed, positive draw count and finite noninferiority margin")


def summarize_confirmation(losses, cohort, *, candidate, references, secondary=(), bootstrap_seed,
                           bootstrap_draws, noninferiority_margin=NONINFERIORITY_MARGIN):
    stations, starts, _, calendar, indices = _cluster_design(cohort)
    count = len(starts)
    scores = _seed_scores(losses, count)
    references, secondary = _comparison_labels(scores, candidate, references, secondary)
    compared = (*references, *secondary)
    _validate_inference(bootstrap_seed, bootstrap_draws, noninferiority_margin)
    counts = np.bincount(indices, minlength=len(calendar))
    occupied = np.flatnonzero(counts)
    generator = np.random.Generator(np.random.PCG64(bootstrap_seed))
    draws = generator.choice(occupied, size=(bootstrap_draws, len(occupied)), replace=True)
    paired = {other: {seed: scores[candidate][seed] - scores[other][seed] for seed in scores[candidate]}
              for other in compared}

    def report(keep):
        labels = indices[keep]
        month_counts = np.bincount(labels, minlength=len(calendar))
        if not keep.any():
            return {"windows": 0, "window_counts_by_utc_month": month_counts.tolist(), "arms": {}, "comparisons": {}}
        comparisons = {}
        for other, value in paired.items():
            paired_values = np.stack([item[keep] for item in value.values()])
            interval = _intervals(paired_values.mean(axis=0), labels, month_counts, draws)
            interval["seed_differences"] = {seed: float(array.mean()) for seed, array in zip(value, paired_values)}
            comparisons[other] = interval
        return {"windows": int(keep.sum()), "first_start_utc": _utc_strings(starts[keep][:1])[0],
                "last_start_utc": _utc_strings(starts[keep][-1:])[0],
                "last_window_end_exclusive_utc": _utc_strings(starts[keep][-1:] + np.timedelta64(LENGTH, "h"))[0],
                "window_counts_by_utc_month": month_counts.tolist(),
                "arms": _arm_means(scores, keep), "comparisons": comparisons}

    overall = report(np.ones(count, dtype=bool))
    decisions = {name: overall["comparisons"][name]["one_sided_95_upper"] is not None
                 and overall["comparisons"][name]["one_sided_95_upper"] < noninferiority_margin for name in references}
    station_results = {station: report(stations == station) for station in STATIONS}
    years = starts.astype("datetime64[Y]").astype(str)
    year_results = {str(year): report(years == str(year)) for year in RESERVED_YEARS}
    return {"period_utc": list(CONFIRMATION_PERIOD), "calendar_months_utc": calendar.astype(str).tolist(),
            "candidate": candidate, "primary_references": list(references), "secondary_references": list(secondary),
            "noninferiority_margin_nats_per_coord": noninferiority_margin, "primary_by_reference": decisions,
            "passes_primary": all(decisions.values()),
            "bootstrap": {"seed": bootstrap_seed, "draws": bootstrap_draws, "joint_month_draw_sha256_le_i64": _array_sha256(draws, "<i8"),
                          "occupied_months": len(occupied), "method": "paired occupied UTC start-month percentile clusters shared by all stations",
                          "weighting": "each eligible window has equal weight; seed NLLs are averaged before resampling"},
            "overall": overall, "by_station": station_results, "by_year": year_results}


@torch.no_grad()
def evaluate_confirmation(cohort, scorers, *, candidate, references, secondary=(), jitter_seed,
                          bootstrap_seed, bootstrap_draws, provenance, jitter_half_width=JITTER_HALF_WIDTH,
                          noninferiority_margin=NONINFERIORITY_MARGIN, batch_size=96):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("use a positive batch size")
    _validate_inference(bootstrap_seed, bootstrap_draws, noninferiority_margin)
    references, secondary = _comparison_labels(scorers, candidate, references, secondary)
    if any(not group or any(type(seed) is not int or not callable(score) for seed, score in group.items())
           for group in scorers.values()):
        raise ValueError("each arm needs at least one callable with an integer seed label")
    windows, audit = prepare_confirmation(cohort, jitter_seed=jitter_seed, jitter_half_width=jitter_half_width)
    losses = {}
    hashes = {}
    for name, group in scorers.items():
        losses[name], hashes[name] = {}, {}
        for seed, score in group.items():
            values = []
            for batch in windows.split(batch_size):
                result = torch.as_tensor(score(batch.clone())).detach().cpu().double().numpy()
                if result.shape != (len(batch),) or not np.isfinite(result).all():
                    raise ValueError("each scorer must return one finite physical log density per input window")
                values.append(result)
            log_density = np.concatenate(values)
            losses[name][seed] = -log_density / (LENGTH * 2)
            hashes[name][seed] = _array_sha256(log_density, "<f8")
    results = summarize_confirmation(losses, cohort, candidate=candidate, references=references,
                                     secondary=secondary, bootstrap_seed=bootstrap_seed, bootstrap_draws=bootstrap_draws,
                                     noninferiority_margin=noninferiority_margin)
    stations, starts, _, calendar, indices = _cluster_design(cohort)
    return results | {"data_audit": audit, "upstream_provenance": provenance,
                      "physical_log_density_sha256_le_f64": hashes,
                      "window_order": {"stations": stations.tolist(), "starts_utc": _utc_strings(starts),
                                       "months_utc": calendar[indices].astype(str).tolist()},
                      "window_nll_nats_per_coord": {name: {seed: value.tolist() for seed, value in group.items()}
                                                    for name, group in losses.items()}}
