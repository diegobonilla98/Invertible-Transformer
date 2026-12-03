import hashlib
import json
import math
import re
from io import BytesIO
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / "results" / "stage_e_uci_electricity_v1"
SOURCE = ROOT / "confirmation.json"
OUTPUT = ROOT / "replay_audit.json"
CANDIDATE = "signed_fused"
PRIMARY = ("shared_linear_affine", "shared_dense_spline")
SECONDARY = ("sign_blind", "signed_pool")
REFERENCES = (*PRIMARY, *SECONDARY)
ARMS = (CANDIDATE, *REFERENCES)
BUDGETS = ("updates", "wall_time")
SEEDS = ("7331", "7349", "7369")
LENGTHS = (128, 64)
PANEL_METERS = 128
ANCHOR = np.datetime64("2011-01-01T00", "h")
START = np.datetime64("2014-01-01T00", "h")
STOP = np.datetime64("2015-01-01T00", "h")
DST_DAYS = ("2014-03-30", "2014-10-26")
MONTHS = tuple(f"2014-{i:02d}" for i in range(1, 13))
PREFIT_RAW_HELD_SHA = "dd56e3fe6fa31bba1960b25cf98df37cffa1fae0051df37b00dd00c6e9b38520"
MARGIN = 0.005
BOOTSTRAP_SEED = 73717
BOOTSTRAP_DRAWS = 10000


def _require(condition, label):
    if not condition:
        raise ValueError(f"UCI electricity replay discrepancy at {label}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _hex(value, bits=256):
    return isinstance(value, str) and re.fullmatch(rf"[0-9a-f]{{{bits // 4}}}", value) is not None


def _close(value, expected, label):
    _require(np.shape(value) == np.shape(expected) and np.allclose(value, expected, rtol=0, atol=1e-11), label)


def _panel_and_windows(detail, length, expected_held_sha):
    receipt = detail["release_receipt"]
    _require(receipt["authorization_callback_passed"] is True and receipt["window_length"] == length
             and receipt["held_split"] == ["2014-01-01", "2015-01-01"], f"{length} release scope")
    verified = receipt["verified_before_decoding"]
    _require(verified["raw_line_sha256"] == expected_held_sha and verified["raw_rows"] == 35041
             and verified["first_raw_label"] == "2014-01-01 00:00:00"
             and verified["last_raw_label"] == "2015-01-01 00:00:00", f"{length} pre-fit sealed line receipt")
    for field in ("eligibility_manifest_sha256", "source_archive_sha256"):
        _require(_hex(receipt[field]), f"{length} {field}")
    hourly = receipt["derived_hourly_content"]
    _require(_hex(hourly["sha256"]) and hourly["bytes"] > 0, f"{length} hourly cache receipt")
    parsed = receipt["hourly_parsing"]
    _require(parsed["transition_days_removed"] == list(DST_DAYS) and parsed["removed_transition_hours"] == 48
             and parsed["raw_boundary_rows_embargoed"] == 2 and parsed["calendar_hours"] == 8760
             and parsed["absent_quarter_rows_before_calendar_exclusion"] >= 1
             and parsed["invalid_quarter_meter_values"] >= 0, f"{length} boundary and DST receipt")
    meters = receipt["frozen_meters_in_order"]
    scales = np.asarray(receipt["frozen_training_median_kw"], dtype=np.float64)
    _require(len(meters) == len(set(meters)) == PANEL_METERS and scales.shape == (PANEL_METERS,)
             and all(re.fullmatch(r"MT_[0-9]{3}", meter) is not None for meter in meters)
             and np.isfinite(scales).all() and (scales > 0).all() and (np.diff(scales) >= 0).all(),
             f"{length} frozen training panel and scales")
    panel = [f"{left}/{right}" for left, right in zip(meters[::2], meters[1::2])]
    labels = detail["windows"]
    pair_ids = labels["pair_ids"]
    serialized = labels["civil_hour"]
    count = len(serialized)
    _require(len(pair_ids) == count == labels["eligible_windows"] and count > 0 and set(pair_ids) <= set(panel),
             f"{length} window keys and panel")
    _require(all(re.fullmatch(r"2014-[0-9]{2}-[0-9]{2}T[0-9]{2}", stamp) is not None for stamp in serialized),
             f"{length} civil-hour labels")
    dates = np.asarray(serialized, dtype="datetime64[h]")
    offsets = (dates - ANCHOR).astype(np.int64)
    pair_rank = {key: i for i, key in enumerate(panel)}
    integer_pairs = np.asarray([pair_rank[name] for name in pair_ids], dtype=np.int64)
    ordered_keys = list(zip(serialized, integer_pairs.tolist()))
    _require(ordered_keys == sorted(set(ordered_keys)), f"{length} unique civil-hour/pair rank ordering")
    _require((dates >= START).all() and (dates + np.timedelta64(length, "h") <= STOP).all()
             and (offsets % length == 0).all(), f"{length} fixed starts contained in 2014")
    for day in DST_DAYS:
        forbidden = np.datetime64(day, "h")
        crosses = (dates < forbidden + np.timedelta64(24, "h")) & (dates + np.timedelta64(length, "h") > forbidden)
        _require(not crosses.any(), f"{length} windows spanning {day}")
    distinct = len(np.unique(dates))
    expected_start = int((START - ANCHOR).astype(np.int64))
    expected_end = int((STOP - ANCHOR).astype(np.int64))
    first = (expected_start + length - 1) // length * length
    expected_blocks = len(range(first, expected_end - length + 1, length))
    _require(labels["distinct_time_blocks"] == distinct and receipt["eligibility"] == {
        "eligible_windows": count, "candidate_pair_windows": expected_blocks * len(panel),
        "eligible_unique_time_blocks": distinct, "pairs": len(panel)}, f"{length} window counts")
    for field in ("raw_windows_sha256_le_f32", "jittered_windows_sha256_le_f32"):
        _require(_hex(labels[field]), f"{length} {field}")
    months = np.asarray([MONTHS.index(stamp[:7]) for stamp in serialized], dtype=np.int64)
    return panel, scales.reshape(-1, 2), offsets, integer_pairs, months


def _decode_scores(detail, length, payload):
    relative = f"experiments/results/stage_e_uci_electricity_v1/confirmation_losses_{length}.npz"
    _require(detail["per_window_scores"] == relative and detail["per_window_scores_sha256"] == _sha(payload),
             f"{length} score archive SHA and filename")
    expected = {f"{budget}_{arm}_{seed}" for budget in BUDGETS for arm in ARMS for seed in SEEDS}
    out = {}
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        _require(len(archive.files) == len(expected) and set(archive.files) == expected, f"{length} NPZ key coverage")
        for budget in BUDGETS:
            report = detail["budgets"][budget]
            hashes = report["physical_log_density_sha256_le_f64"]
            _require(set(hashes) == set(ARMS), f"{length} {budget} physical score hash coverage")
            out[budget] = {}
            for arm in ARMS:
                _require(set(hashes[arm]) == set(SEEDS), f"{length} {budget} {arm} seed hashes")
                rows = []
                for seed in SEEDS:
                    loss = archive[f"{budget}_{arm}_{seed}"]
                    _require(loss.dtype.kind == "f" and loss.dtype.itemsize == 8
                             and loss.shape == (detail["windows"]["eligible_windows"],) and np.isfinite(loss).all(),
                             f"{length} {budget} {arm} {seed} loss shape")
                    score = np.asarray(-loss * (2 * length), dtype="<f8", order="C")
                    _require(_sha(score.tobytes()) == hashes[arm][seed], f"{length} {budget} {arm} {seed} log density hash")
                    rows.append(loss)
                out[budget][arm] = np.stack(rows)
    return out


def _weights(draws):
    result = np.zeros((len(draws), len(MONTHS)), dtype=np.int16)
    np.add.at(result, (np.arange(len(draws))[:, None], draws), 1)
    return result


def _cluster_interval(totals, counts, weights):
    samples = (weights * counts).sum(axis=1)
    keep = samples > 0
    value = (weights[keep] * totals).sum(axis=1) / samples[keep]
    return {"one_sided_95_upper": float(np.percentile(value, 95)),
            "two_sided_95": np.percentile(value, (2.5, 97.5)).tolist(), "replicates": int(keep.sum())}


def _ranks(values):
    order = np.argsort(values, kind="stable")
    _, counts = np.unique(values[order], return_counts=True)
    middle = np.cumsum(counts) - 0.5 * (counts + 1)
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.repeat(middle, counts)
    return ranks


def _rank_trend(axis, values):
    x, y = _ranks(axis), _ranks(values)
    first, second = x - x.mean(), y - y.mean()
    denominator = np.linalg.norm(first) * np.linalg.norm(second)
    return float((first @ second) / denominator) if denominator else None


def _heterogeneity(values, month_bins, pair_bins, panel, scales):
    pair_counts = np.asarray([(pair_bins == j).sum() for j in range(len(panel))])
    pair_sums = np.asarray([values[pair_bins == j].sum() for j in range(len(panel))])
    valid = pair_counts > 0
    pair_means = pair_sums[valid] / pair_counts[valid]
    population = int(pair_counts.sum())
    drop_pair = [(pair_sums.sum() - pair_sums[j]) / (population - pair_counts[j])
                 for j in np.flatnonzero(valid) if pair_counts[j] < population]
    power = np.exp(np.log(scales).mean(axis=-1))
    pairs = {name: {"windows": int(pair_counts[j]), "frozen_geometric_median_kw": float(power[j]),
                    "candidate_minus_reference": float(pair_sums[j] / pair_counts[j]) if pair_counts[j] else None,
                    "occupied_months": len(np.unique(month_bins[pair_bins == j]))} for j, name in enumerate(panel)}
    quartiles = []
    for group in np.array_split(np.arange(len(panel)), 4):
        windows = int(pair_counts[group].sum())
        quartiles.append({"pairs_with_windows": int(valid[group].sum()), "windows": windows,
                          "frozen_median_kw_range": [float(power[group].min()), float(power[group].max())],
                          "candidate_minus_reference": float(pair_sums[group].sum() / windows) if windows else None})
    tranches = [item["candidate_minus_reference"] for item in quartiles]
    monotone = {"nondecreasing": all(np.diff(tranches) >= 0), "nonincreasing": all(np.diff(tranches) <= 0)} if None not in tranches else None
    return {"by_pair": pairs, "negative_pair_means": int((pair_means < 0).sum()),
            "positive_pair_means": int((pair_means > 0).sum()),
            "median_pair_mean": float(np.median(pair_means)), "pair_mean_range": [float(pair_means.min()), float(pair_means.max())],
            "leave_one_pair_out_mean_range": [float(min(drop_pair)), float(max(drop_pair))] if drop_pair else None,
            "scale_rank_spearman_descriptive": _rank_trend(power[valid], pair_means),
            "ordered_training_scale_quartiles": quartiles, "monotone_quartile_means": monotone}


def _closure_values(report, label):
    fields = ("observed_state_max_abs_kw", "observed_state_max_relative", "latent_state_max_abs",
              "observed_logdet_max_abs", "latent_logdet_max_abs")
    _require(set(report) == set(ARMS) and all(set(group) == set(SEEDS) for group in report.values()), f"{label} closure coverage")
    entries = [item for group in report.values() for item in group.values()]
    _require(all(set(item) == set(fields) and all(math.isfinite(value) and value >= 0 for value in item.values())
                 for item in entries), f"{label} closure values")
    return {field: max(item[field] for item in entries) for field in fields}


def _replay_budget(saved, scores, length, budget, months, pairs, panel, scales):
    label = f"{length} {budget}"
    membership = np.stack([months == month for month in range(len(MONTHS))])
    counts = membership.sum(axis=1)
    occupied = np.flatnonzero(counts)
    _require(len(occupied) >= 2 and saved["months"] == [MONTHS[x] for x in occupied]
             and saved["month_counts"] == counts[occupied].tolist(), f"{label} registered whole-panel month clusters")
    _require(set(saved["arms"]) == set(ARMS) and set(saved["comparisons"]) == set(saved["sensitivities"]) == set(REFERENCES),
             f"{label} complete archived summaries")
    registered_rng = np.random.default_rng(BOOTSTRAP_SEED)
    monthly_draws = occupied[registered_rng.integers(len(occupied), size=(BOOTSTRAP_DRAWS, len(occupied)))]
    primary_weights = _weights(monthly_draws)
    exploratory_rng = np.random.default_rng(BOOTSTRAP_SEED)
    block_starts = exploratory_rng.integers(len(MONTHS), size=(BOOTSTRAP_DRAWS, len(MONTHS) // 2))
    block_draws = np.stack((block_starts, (block_starts + 1) % len(MONTHS)), axis=-1).reshape(BOOTSTRAP_DRAWS, -1)
    block_weights = _weights(block_draws)
    arms = {}
    for name in ARMS:
        arm = scores[name]
        means = arm.mean(axis=-1)
        nll = float(means.mean())
        spread = float(means.std(ddof=1))
        record = saved["arms"][name]
        _close(record["nll"], nll, f"{label} {name} average")
        _close(record["seed_means"], means, f"{label} {name} seed averages")
        _close(record["seed_sd"], spread, f"{label} {name} seed spread")
        arms[name] = {"nll": nll, "seed_means": dict(zip(SEEDS, means.tolist())), "seed_sd": spread}
    contrasts = {}
    for ref in REFERENCES:
        difference_by_seed = scores[CANDIDATE] - scores[ref]
        difference = difference_by_seed.mean(axis=0)
        totals = np.array([difference[bits].sum() for bits in membership])
        registered = _cluster_interval(totals, counts, primary_weights)
        block = _cluster_interval(totals, counts, block_weights)
        archived = saved["comparisons"][ref]
        sensitivity = saved["sensitivities"][ref]
        _close(archived["candidate_minus_reference"], difference.mean(), f"{label} {ref} effect")
        _close(archived["month_sums"], totals[occupied], f"{label} {ref} month sums")
        for field in ("two_sided_95", "one_sided_95_upper"):
            _close(archived[field], registered[field], f"{label} {ref} registered {field}")
        _close(sensitivity["two_month_circular_95_upper"], block["one_sided_95_upper"], f"{label} {ref} circular upper")
        _close(sensitivity["two_month_circular_two_sided_95"], block["two_sided_95"], f"{label} {ref} circular interval")
        leave = []
        _require(len(sensitivity["leave_one_month_out"]) == len(occupied), f"{label} {ref} omission count")
        for omit, recorded in zip(occupied, sensitivity["leave_one_month_out"]):
            survivors = occupied[occupied != omit]
            reduced_draws = exploratory_rng.choice(survivors, size=(BOOTSTRAP_DRAWS, len(survivors)))
            leave_interval = _cluster_interval(totals, counts, _weights(reduced_draws))
            mean = float(totals[survivors].sum() / counts[survivors].sum())
            _require(recorded["omitted_month"] == MONTHS[omit], f"{label} {ref} omitted label")
            _close(recorded["one_sided_95_upper"], leave_interval["one_sided_95_upper"], f"{label} {ref} omitted upper")
            leave.append({"omitted_month": MONTHS[omit], "mean": mean, **leave_interval})
        _close(archived["leave_one_month_out_means"], [entry["mean"] for entry in leave], f"{label} {ref} omitted means")
        per_month = np.divide(totals, counts, out=np.zeros(len(counts)), where=counts > 0)
        equal_month = _cluster_interval(per_month, (counts > 0).astype(np.int64), primary_weights)
        contrast = {"candidate_minus_reference": float(difference.mean()), "registered": registered,
                    "seed_differences": dict(zip(SEEDS, difference_by_seed.mean(axis=-1).tolist())),
                    "months": {MONTHS[i]: {"windows": int(counts[i]), "candidate_minus_reference": float(per_month[i])} for i in occupied},
                    "calendar_rank_spearman_descriptive": _rank_trend(occupied, per_month[occupied]),
                    "two_month_circular": block, "leave_one_month_out": leave,
                    "equal_month_weight": equal_month | {"mean": float(per_month[occupied].mean())},
                    "pair_heterogeneity": _heterogeneity(difference, months, pairs, panel, scales)}
        contrasts[ref] = contrast
    checks = {name: contrasts[name]["registered"]["one_sided_95_upper"] < MARGIN for name in PRIMARY} if length == 128 else {}
    _require(saved["primary_margin_checks"] == checks, f"{label} registered decision")
    return {"arms": arms, "contrasts": contrasts, "primary_margin_checks": checks,
            "closure_max_from_archive": _closure_values(saved["closure"], label)}


def replay(record, archived_losses, *, expected_held_sha=PREFIT_RAW_HELD_SHA):
    _require(_hex(record["source_commit"], 160) and _hex(record["lock_commit"], 160)
             and record["source_commit"] != record["lock_commit"] and record["raw_held_lines_sha256"] == expected_held_sha,
             "top-level source and held-line receipts")
    _require(set(record["lengths"]) == set(archived_losses) == {"128", "64"}
             and record["noninferiority_margin"] == MARGIN, "both window lengths and registered margin")
    designs = {}
    reports = {}
    for length in LENGTHS:
        key = str(length)
        detail = record["lengths"][key]
        panel, scales, offsets, pairs, months = _panel_and_windows(detail, length, expected_held_sha)
        designs[length] = (panel, scales, set(zip(offsets.tolist(), pairs.tolist())))
        _require(set(detail["budgets"]) == set(BUDGETS), f"{length} registered budget coverage")
        scores = _decode_scores(detail, length, archived_losses[key])
        reports[key] = {"windows": len(months), "time_blocks": len(np.unique(offsets)), "occupied_months": len(np.unique(months)),
                        "registered_panel_pairs": len(panel), "pairs_with_windows": len(np.unique(pairs)),
                        "month_counts": {MONTHS[i]: int((months == i).sum()) for i in range(len(MONTHS))},
                        "score_archive_sha256": _sha(archived_losses[key]),
                        "budgets": {budget: _replay_budget(detail["budgets"][budget], scores[budget], length, budget,
                                                          months, pairs, panel, scales) for budget in BUDGETS}}
    panel128, scale128, large = designs[128]
    panel64, scale64, small = designs[64]
    receipt128 = record["lengths"]["128"]["release_receipt"]
    receipt64 = record["lengths"]["64"]["release_receipt"]
    shared = ("eligibility_manifest_sha256", "source_archive_sha256", "verified_before_decoding",
              "derived_hourly_content", "held_split", "hourly_parsing")
    _require(panel128 == panel64 and np.array_equal(scale128, scale64)
             and all(receipt128[key] == receipt64[key] for key in shared), "same frozen panel and source across lengths")
    _require(all((start, pair) in small and (start + 64, pair) in small for start, pair in large),
             "every 128-hour window has both corresponding 64-hour windows")
    passed = all(all(report["primary_margin_checks"].values()) for report in reports["128"]["budgets"].values())
    _require(record["passes_all_primary"] is passed, "the archived all-four registered decision")
    return {"scope": "Independent CPU replay from confirmation JSON and loss NPZ bytes only",
            "receipt_scope": "Score archives, reconstructed physical log-density bytes, civil-clock membership and lock receipt consistency verified. Raw readings and actual checkpoint bytes were not used.",
            "sensitivity_scope": "Circular two-month and leave-month replay archived sensitivities. Equal-month weighting changes the estimand. Meter-pair and scale/calendar rank analyses are descriptive and share the same frozen panel.",
            "source_commit": record["source_commit"], "lock_commit": record["lock_commit"],
            "raw_held_lines_sha256": expected_held_sha, "registered_passes_all_primary": passed,
            "noninferiority_margin": MARGIN, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "lengths": reports}


def main():
    raw = SOURCE.read_bytes()
    payloads = {str(length): (ROOT / f"confirmation_losses_{length}.npz").read_bytes() for length in LENGTHS}
    audited = replay(json.loads(raw), payloads) | {"confirmation_json_sha256": _sha(raw)}
    OUTPUT.write_text(json.dumps(audited, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"registered_passes_all_primary": audited["registered_passes_all_primary"],
           "windows_by_length": {key: item["windows"] for key, item in audited["lengths"].items()}, "audit": str(OUTPUT)})


if __name__ == "__main__":
    main()
