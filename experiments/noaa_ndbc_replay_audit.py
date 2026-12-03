import hashlib
import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / "results" / "stage_e_noaa_wind_v1"
SOURCE = ROOT / "confirmation.json"
OUTPUT = ROOT / "replay_audit.json"
CANDIDATE = "signed_fused"
PRIMARY = ("shared_linear_affine", "shared_dense_spline")
SECONDARY = ("sign_blind", "signed_pool")
ARMS = (CANDIDATE, *PRIMARY, *SECONDARY)
BUDGETS = ("updates", "wall_time")
SEEDS = ("3511", "3527", "3541")
STATIONS = ("46013", "46026", "46042")
YEARS = ("2022", "2023")
CALENDAR = tuple(f"{year}-{month:02d}" for year in YEARS for month in range(1, 13))
START = datetime(2022, 1, 1, tzinfo=timezone.utc)
STOP = datetime(2024, 1, 1, tzinfo=timezone.utc)
ANCHOR = datetime(2012, 1, 1, tzinfo=timezone.utc)
WINDOW_HOURS = 128
HOUR = timedelta(hours=1)
ARCHIVE_ROOT = "https://www.ndbc.noaa.gov/data/historical/stdmet"
MARGIN = 0.005
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SEED = 91307
BLOCK_SEED = 91308
LEAVE_ONE_OUT_SEED = 91309


def _require(condition, label):
    if not condition:
        raise ValueError(f"confirmation replay discrepancy at {label}")


def _digest_array(values, dtype):
    return hashlib.sha256(np.asarray(values, dtype=dtype, order="C").tobytes()).hexdigest()


def _hex(value, pattern="[0-9a-f]{64}"):
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def _close(actual, expected, label):
    if expected is None:
        _require(actual is None, label)
    else:
        _require(actual is not None and np.shape(actual) == np.shape(expected)
                 and np.allclose(actual, expected, rtol=0, atol=5e-12), label)


def _window_keys(window_order):
    stations = window_order["stations"]
    stamps = window_order["starts_utc"]
    months = window_order["months_utc"]
    _require(len(stations) == len(stamps) == len(months) and len(stamps) > 0, "window metadata lengths")
    keys = list(zip(stamps, stations))
    _require(keys == sorted(set(keys)) and set(stations) <= set(STATIONS), "sorted unique station windows")
    for date, month in zip(stamps, months):
        _require(re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}Z", date) is not None, "UTC key format")
        instant = datetime.strptime(date, "%Y-%m-%dT%HZ").replace(tzinfo=timezone.utc)
        _require(instant >= START and instant + WINDOW_HOURS * HOUR <= STOP, "reserved UTC chronology")
        _require((instant - ANCHOR) // HOUR % WINDOW_HOURS == 0 and month == date[:7], "fixed grid and UTC month")
    payload = json.dumps(list(zip(stations, stamps)), separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _check_receipt(record, order):
    provenance = record["provenance"]
    for key in ("source_commit", "lock_commit"):
        _require(_hex(provenance[key], "[0-9a-f]{40}"), f"provenance {key}")
    _require(provenance["source_commit"] != provenance["lock_commit"], "distinct source and lock commits")
    for key in ("lock_sha256", "calibration_sha256"):
        _require(_hex(provenance[key]), f"provenance {key}")
    eligibility = record["eligibility"]
    _require(eligibility["stations"] == list(STATIONS) and eligibility["archive_root"] == ARCHIVE_ROOT
             and eligibility["chronology"] == {"confirmation": [2022, 2024]}
             and eligibility["reserved_years"] == [2022, 2023] and eligibility["window_hours"] == WINDOW_HOURS
             and eligibility["grid_anchor_utc"] == "2012-01-01T00:00:00Z"
             and eligibility["wind_components"] == ["eastward_m_s", "northward_m_s"], "eligibility configuration")
    files = eligibility["files"]
    allowed = {f"{station}h{year}.txt.gz" for station in STATIONS for year in YEARS}
    _require(set(files) == allowed, "six confirmation archive receipts")
    for name, info in files.items():
        _require(info["url"] == f"{ARCHIVE_ROOT}/{name}" and _hex(info["sha256"]) and info["gzip_bytes"] > 0
                 and 0 <= info["selected_valid_hours"] <= info["expected_hours"], name)
        _require(info["rows"] == info["valid_wind_rows"] + info["discarded_wind_rows"] + info["off_year_rows"]
                 and info["selected_valid_hours"] == info["valid_wind_rows"] - info["extra_valid_hour_rows"],
                 f"{name} row arithmetic")
    stations = order["stations"]
    stamps = order["starts_utc"]
    counts = Counter(stations)
    first_hour, stop_hour = ((value - ANCHOR) // HOUR for value in (START, STOP))
    first_aligned = (first_hour + WINDOW_HOURS - 1) // WINDOW_HOURS * WINDOW_HOURS
    expected_candidates = len(range(first_aligned, stop_hour - WINDOW_HOURS + 1, WINDOW_HOURS))
    cohorts = eligibility["cohorts"]["confirmation"]
    _require(set(cohorts) == set(STATIONS) and eligibility["eligible_totals"] == {"confirmation": len(stamps)},
             "eligible station and overall counts")
    for station in STATIONS:
        info = cohorts[station]
        years = Counter(date[:4] for date, label in zip(stamps, stations) if label == station)
        _require(info["eligible_windows"] == counts[station] and info["windows_by_start_year"] == dict(years)
                 and info["candidate_windows"] == expected_candidates
                 and info["dropped_windows"] == expected_candidates - counts[station], f"{station} eligible windows")
        _require(info["expected_hours"] == stop_hour - first_hour
                 and info["selected_valid_hours"] == sum(files[f"{station}h{year}.txt.gz"]["selected_valid_hours"] for year in YEARS),
                 f"{station} selected hours")
    return {"archives": {name: info["sha256"] for name, info in files.items()},
            "windows_by_station": {station: counts[station] for station in STATIONS}}


def _read_losses(budget, payload, provenance, keys_hash):
    about = payload["upstream_provenance"]
    _require(all(about.get(key) == value for key, value in provenance.items()) and about["budget"] == budget,
             f"{budget} repeated provenance")
    data = payload["data_audit"]
    _require(data["station_start_keys_sha256"] == keys_hash and data["jitter_seed"] == 91243
             and data["jitter_half_width_m_s"] == 0.05, f"{budget} ordered jitter receipt")
    for name in ("raw_windows_sha256_le_f32", "perturbation_sha256_le_f64", "jittered_windows_sha256_le_f32"):
        _require(_hex(data[name]), f"{budget} {name}")
    raw = payload["window_nll_nats_per_coord"]
    hashes = payload["physical_log_density_sha256_le_f64"]
    checkpoints = about["checkpoints"]
    _require(set(raw) == set(hashes) == set(checkpoints) == set(ARMS), f"{budget} arm coverage")
    n = len(payload["window_order"]["stations"])
    result = {}
    for arm in ARMS:
        _require(set(raw[arm]) == set(hashes[arm]) == set(checkpoints[arm]) == set(SEEDS), f"{budget} {arm} seed coverage")
        values = np.asarray([raw[arm][seed] for seed in SEEDS], dtype=np.float64)
        _require(values.shape == (len(SEEDS), n) and np.isfinite(values).all(), f"{budget} {arm} finite per-window losses")
        for seed, row in zip(SEEDS, values):
            entry = checkpoints[arm][seed]
            expected_path = f"experiments/results/stage_e_noaa_wind_v1/{budget}_{arm}_{seed}.pt"
            _require(_hex(entry["sha256"]) and entry["path"] == expected_path, f"{budget} {arm} {seed} checkpoint receipt")
            reconstructed = _digest_array(-row * (WINDOW_HOURS * 2), "<f8")
            _require(reconstructed == hashes[arm][seed], f"{budget} {arm} {seed} original log-density bytes")
        result[arm] = values
    return result


def _draws_and_weights(eligible, rng_seed=BOOTSTRAP_SEED):
    draws = np.random.default_rng(rng_seed).choice(eligible, size=(BOOTSTRAP_DRAWS, len(eligible)), replace=True)
    return draws, _multiplicities(draws)


def _multiplicities(draws):
    weights = np.zeros((len(draws), len(CALENDAR)), dtype=np.int16)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights


def _cluster_sample(month_sums, month_counts, weights):
    windows = (weights * month_counts).sum(axis=-1)
    valid = windows > 0
    return (weights[valid] * month_sums).sum(axis=-1) / windows[valid]


def _inference(month_sums, month_counts, weights):
    replicas = _cluster_sample(month_sums, month_counts, weights) if np.count_nonzero(month_counts) >= 2 else []
    return {"mean": float(month_sums.sum() / month_counts.sum()) if month_counts.sum() else None,
            "one_sided_95_upper": float(np.percentile(replicas, 95)) if len(replicas) else None,
            "two_sided_95": np.percentile(replicas, (2.5, 97.5)).tolist() if len(replicas) else None,
            "bootstrap_support": len(replicas)}


def _stratum_report(mask, stamps, bins, scores, weights, archived, label):
    membership = np.stack([(bins == month) & mask for month in range(len(CALENDAR))])
    counts = membership.sum(axis=1)
    _require(archived["windows"] == int(mask.sum()) and archived["window_counts_by_utc_month"] == counts.tolist(), f"{label} windows")
    if not mask.any():
        _require(not archived["arms"] and not archived["comparisons"], f"{label} empty stratum")
        return {"windows": 0, "arms": {}, "contrasts": {}}
    active_stamps = stamps[mask]
    latest = datetime.strptime(active_stamps[-1], "%Y-%m-%dT%HZ") + WINDOW_HOURS * HOUR
    _require(archived["first_start_utc"] == active_stamps[0] and archived["last_start_utc"] == active_stamps[-1]
             and archived["last_window_end_exclusive_utc"] == latest.strftime("%Y-%m-%dT%HZ"), f"{label} window bounds")
    _require(set(archived["arms"]) == set(ARMS) and set(archived["comparisons"]) == set((*PRIMARY, *SECONDARY)),
             f"{label} summary coverage")
    arms = {}
    for name, losses in scores.items():
        per_seed = losses[:, mask].mean(axis=-1).tolist()
        center = statistics.fmean(per_seed)
        spread = statistics.stdev(per_seed)
        recorded = archived["arms"][name]
        _close(recorded["nll_nats_per_coord"], center, f"{label} {name} average")
        _close(recorded["seed_sd"], spread, f"{label} {name} seed spread")
        _require(set(recorded["seed_means"]) == set(SEEDS), f"{label} {name} seed means coverage")
        _close([recorded["seed_means"][seed] for seed in SEEDS], per_seed, f"{label} {name} seed means")
        arms[name] = {"nll": center, "seed_sd": spread, "seed_means": dict(zip(SEEDS, per_seed))}
    contrasts = {}
    for reference in (*PRIMARY, *SECONDARY):
        by_seed = scores[CANDIDATE] - scores[reference]
        per_window = by_seed.mean(axis=0)
        sums = np.asarray([per_window[row].sum() for row in membership])
        bounds = _inference(sums, counts, weights)
        recorded = archived["comparisons"][reference]
        _close(recorded["candidate_minus_reference"], bounds["mean"], f"{label} {reference} gap")
        _close(recorded["monthly_difference_sums"], sums, f"{label} {reference} monthly sums")
        for field in ("one_sided_95_upper", "two_sided_95", "bootstrap_support"):
            _close(recorded[field], bounds[field], f"{label} {reference} {field}")
        _require(recorded["occupied_months"] == int(np.count_nonzero(counts)), f"{label} {reference} months")
        seed_delta = by_seed[:, mask].mean(axis=-1).tolist()
        _require(set(recorded["seed_differences"]) == set(SEEDS), f"{label} {reference} seed differences coverage")
        _close([recorded["seed_differences"][seed] for seed in SEEDS], seed_delta, f"{label} {reference} seed differences")
        contrasts[reference] = bounds | {"seed_differences": dict(zip(SEEDS, seed_delta))}
    return {"windows": int(mask.sum()), "occupied_months": int(np.count_nonzero(counts)),
            "first_start_utc": active_stamps[0], "last_start_utc": active_stamps[-1], "arms": arms,
            "contrasts": contrasts}


def _sensitivity(bins, occupied, scores):
    block_start = np.random.default_rng(BLOCK_SEED).integers(len(CALENDAR), size=(BOOTSTRAP_DRAWS, len(CALENDAR) // 2))
    block_months = np.stack((block_start, (block_start + 1) % len(CALENDAR)), axis=-1).reshape(BOOTSTRAP_DRAWS, -1)
    block_weights = _multiplicities(block_months)
    month_counts = np.asarray([(bins == month).sum() for month in range(len(CALENDAR))])
    reduced = {}
    for dropped in occupied:
        _, weights = _draws_and_weights(occupied[occupied != dropped], LEAVE_ONE_OUT_SEED)
        remaining_count = month_counts.copy()
        remaining_count[dropped] = 0
        reduced[dropped] = remaining_count, weights
    results = {}
    for reference in PRIMARY:
        paired = (scores[CANDIDATE] - scores[reference]).mean(axis=0)
        month_sums = np.asarray([paired[bins == month].sum() for month in range(len(CALENDAR))])
        blocks = _inference(month_sums, month_counts, block_weights)
        leave = {}
        for month, (counts, weights) in reduced.items():
            sums = month_sums.copy()
            sums[month] = 0
            leave[CALENDAR[month]] = _inference(sums, counts, weights)
        uppers = [item["one_sided_95_upper"] for item in leave.values() if item["one_sided_95_upper"] is not None]
        means = [item["mean"] for item in leave.values() if item["mean"] is not None]
        results[reference] = {"two_month_circular_block": blocks, "leave_one_occupied_month_out": leave,
                              "leave_one_out_upper_range": [min(uppers), max(uppers)] if uppers else None,
                              "leave_one_out_mean_range": [min(means), max(means)] if means else None}
    return results


def _closure_max(payload, budget):
    closure = payload["closure"]
    fields = ("observed_state_max_abs_m_s", "latent_state_max_abs", "observed_logdet_max_abs", "latent_logdet_max_abs")
    _require(set(closure) == set(ARMS) and all(set(group) == set(SEEDS) for group in closure.values()),
             f"{budget} numerical closure coverage")
    entries = [item for group in closure.values() for item in group.values()]
    _require(all(set(item) == set(fields) and all(math.isfinite(value) and value >= 0 for value in item.values())
                 for item in entries), f"{budget} numerical closure values")
    return {field: max(item[field] for item in entries) for field in fields}


def replay(record):
    archive = record["budgets"]
    _require(set(archive) == set(BUDGETS), "both registered budgets")
    first = archive[BUDGETS[0]]
    order = first["window_order"]
    keys_hash = _window_keys(order)
    receipt = _check_receipt(record, order)
    stations = np.asarray(order["stations"])
    stamps = np.asarray(order["starts_utc"])
    years = np.asarray([value[:4] for value in stamps])
    bins = np.asarray([CALENDAR.index(month) for month in order["months_utc"]])
    occupied = np.unique(bins)
    draws, weights = _draws_and_weights(occupied)
    draw_hash = _digest_array(draws, "<i8")
    reports = {}
    for budget in BUDGETS:
        saved = archive[budget]
        _require(saved["window_order"] == order and saved["data_audit"] == first["data_audit"]
                 and saved["bootstrap"] == first["bootstrap"], f"{budget} common ordered cohort, jitter and draws")
        _require(saved["candidate"] == CANDIDATE and saved["primary_references"] == list(PRIMARY)
                 and saved["secondary_references"] == list(SECONDARY)
                 and saved["noninferiority_margin_nats_per_coord"] == MARGIN
                 and saved["calendar_months_utc"] == list(CALENDAR)
                 and saved["period_utc"] == ["2022-01-01", "2024-01-01"], f"{budget} registered comparison")
        boot = saved["bootstrap"]
        _require(boot["seed"] == BOOTSTRAP_SEED and boot["draws"] == BOOTSTRAP_DRAWS
                 and boot["occupied_months"] == len(occupied) and boot["joint_month_draw_sha256_le_i64"] == draw_hash,
                 f"{budget} registered bootstrap")
        scores = _read_losses(budget, saved, record["provenance"], keys_hash)
        overall = _stratum_report(np.ones(len(bins), dtype=bool), stamps, bins, scores, weights, saved["overall"], budget)
        _require(set(saved["by_station"]) == set(STATIONS) and set(saved["by_year"]) == set(YEARS), f"{budget} strata")
        by_station = {station: _stratum_report(stations == station, stamps, bins, scores, weights,
                                              saved["by_station"][station], f"{budget} {station}") for station in STATIONS}
        by_year = {year: _stratum_report(years == year, stamps, bins, scores, weights,
                                       saved["by_year"][year], f"{budget} {year}") for year in YEARS}
        decisions = {ref: (overall["contrasts"][ref]["one_sided_95_upper"] is not None
                           and overall["contrasts"][ref]["one_sided_95_upper"] < MARGIN) for ref in PRIMARY}
        _require(decisions == saved["primary_by_reference"] and all(decisions.values()) == saved["passes_primary"], f"{budget} decision")
        reports[budget] = {"overall": overall, "by_station": by_station, "by_year": by_year,
                           "primary_by_reference": decisions, "passes_primary": all(decisions.values()),
                           "closure_max_from_archive": _closure_max(saved, budget),
                           "exploratory_sensitivity": _sensitivity(bins, occupied, scores)}
    outcome = all(item["passes_primary"] for item in reports.values())
    _require(outcome == record["passes_all_primary"], "all-four decision")
    return {"scope": "Independent replay of archived scores; no archive data or checkpoint contents read",
            "receipt_scope": "Reconstructed score, window-key and bootstrap hashes. Other file and tensor hashes are checked for format and consistency within the confirmation receipt.",
            "provenance": record["provenance"], "eligibility_receipt": receipt,
            "data_audit": first["data_audit"], "windows": len(bins), "occupied_months": len(occupied),
            "registered_month_draw_sha256_le_i64": draw_hash, "registered_passes_all_primary": outcome,
            "noninferiority_margin": MARGIN,
            "exploratory_design": {"calendar_months": list(CALENDAR), "draws": BOOTSTRAP_DRAWS,
                                   "two_month_circular_seed": BLOCK_SEED, "leave_one_month_out_seed": LEAVE_ONE_OUT_SEED,
                                   "notes": "Circular two-month blocks include empty calendar months and wrap Dec 2023 to Jan 2022. Leave-one-out drops every station in the omitted occupied month. Neither changes the registered decision."},
            "budgets": reports}


def main():
    raw = SOURCE.read_bytes()
    result = replay(json.loads(raw))
    result["confirmation_json_sha256"] = hashlib.sha256(raw).hexdigest()
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"registered_passes_all_primary": result["registered_passes_all_primary"], "windows": result["windows"],
           "occupied_months": result["occupied_months"], "audit": str(OUTPUT)})


if __name__ == "__main__":
    main()
