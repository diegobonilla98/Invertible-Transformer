import hashlib
import json

import numpy as np
import torch

from experiments import noaa_monomial_placement as placement
from experiments import noaa_monomial_placement_release as release
from experiments import noaa_ndbc_data as data
from experiments import stage_e_noaa_wind as wind
from experiments.noaa_monomial_placement_audit import (
    BATCH,
    LOSS_ATOL_FP64,
    PhysicalReplay,
    _calibration_and_downstreams,
    _file_sha256,
    _jitter,
    _model_losses,
    _read_json,
    _validate_lock,
    _window_sha256,
)


OUTPUT = placement.OUTPUT / "independent_unseen_checkpoint_audit.json"


def _holdout(report):
    frozen = report["archive"]
    if frozen["stations"] != list(release.STATIONS) or frozen["years"] != list(release.YEARS):
        raise ValueError("the unseen archive report differs from the frozen station-year list")
    if set(frozen["stations"]) & set(data.STATIONS):
        raise ValueError("the unseen archive report contains historically fitted stations")
    if _file_sha256(release.METADATA, canonical_lf=True) != frozen["prospective_metadata_sha256_lf"]:
        raise ValueError("the unseen archive metadata changed after registration")
    metadata = _read_json(release.METADATA)
    if metadata["primary_station_ids"] != frozen["stations"] or metadata["primary_years"] != frozen["years"]:
        raise ValueError("the archived unseen cases differ from the metadata shortlist")
    heads = {(row["station"], row["year"]): row for row in metadata["requests"]}
    receipts = {}
    coverage = {}
    records = []
    for station in release.STATIONS:
        series = {}
        for year in release.YEARS:
            filename, url = data._archive_location(station, year)
            path = release.CACHE / filename
            expected = frozen["archives"][filename]
            head = heads[station, year]
            if url != head["archive_head_url"] or path.stat().st_size != head["compressed_bytes"] or _file_sha256(path) != expected["sha256"]:
                raise ValueError(f"unmatched source archive bytes: {filename}")
            observed, receipts[filename] = data._read_file(release.CACHE, year, filename, url)
            if series.keys() & observed.keys():
                raise ValueError(f"overlapping time series for {station}")
            series.update(observed)
        station_windows, possible = data._windows(series, release.YEARS[0], release.YEARS[-1] + 1)
        months = (data.GRID_EPOCH + np.asarray([row[0] for row in station_windows], dtype="timedelta64[h]")).astype("datetime64[M]")
        month_labels, counts = np.unique(months.astype(str), return_counts=True)
        coverage[station] = {"selected_valid_hours": len(series), "grid_windows": possible, "complete_windows": len(station_windows),
                             "complete_by_month": dict(zip(month_labels.tolist(), counts.tolist(), strict=True))}
        records.extend((start, station, values) for start, values in station_windows)
    if json.loads(json.dumps(receipts)) != frozen["archives"] or coverage != frozen["coverage"]:
        raise ValueError("receipt or complete-case coverage mismatch")
    records.sort(key=lambda row: row[:2])
    if len(records) != frozen["total_windows"] or len(set(row[:2] for row in records)) != len(records):
        raise ValueError("unmatched or repeated unseen cohort keys")
    hours, stations, samples = zip(*records, strict=True)
    utc = (data.GRID_EPOCH + np.asarray(hours, dtype="timedelta64[h]")).astype(str)
    raw = torch.from_numpy(np.asarray(samples, dtype=np.float32))
    jittered = _jitter(raw, release.JITTER, wind.JITTER_HALF_WIDTH)
    if _window_sha256(raw) != report["raw_windows_sha256_le_f32"] or _window_sha256(jittered) != report["jittered_windows_sha256_le_f32"]:
        raise ValueError("the unseen physical input or jitter differs from the archived release")
    return jittered, np.asarray(stations), utc, coverage


def _evaluate(corrected, frozen_baseline, row, config, chart, prefix, downstream, observed, mixture):
    output = placement.OUTPUT / row["local_checkpoint"]
    if _file_sha256(output) != row["checkpoint_sha256"]:
        raise ValueError(f"reference correction hash changed: {output.name}")
    correction = placement.make_correction(row["name"]).double().eval().requires_grad_(False)
    correction.load_state_dict(torch.load(output, map_location="cpu", weights_only=True))
    location = "raw" if row["name"].startswith("pre_") else "residual"
    scale = config["scale_m_s"] if location == "raw" else 1.0
    replay = PhysicalReplay(chart, prefix, downstream, correction, location, scale, score_attachment_inverse=False)
    scores = _model_losses(replay, observed, mixture)
    if scores.shape != corrected.shape or not np.isfinite(scores).all():
        raise ValueError(f"invalid independent unseen scores: {output.name}")
    return {
        "window_archive_max_error": float(np.max(np.abs(scores - corrected))),
        "fitted_minus_frozen_nll": float(np.mean(scores - frozen_baseline)),
    }


def _adjudication(scores, station, utc, report):
    calendar_start = np.datetime64(f"{release.YEARS[0]}-01", "M")
    periods = 12 * len(release.YEARS)
    month = (utc.astype("datetime64[M]") - calendar_start).astype(int)
    rng = np.random.default_rng(release.BOOTSTRAP_SEED)
    blocks = rng.integers(periods, size=(release.BOOTSTRAP_DRAWS, periods))
    counts = (blocks[:, :, None] == np.arange(periods)).sum(axis=1)
    case_weights = counts[:, month]
    sizes = case_weights.sum(axis=1)
    valid = sizes > 0
    by_site = [station == name for name in release.STATIONS]
    sizes_by_site = np.stack([case_weights[:, mask].sum(axis=-1) for mask in by_site])
    represented = (sizes_by_site > 0).all(axis=0)
    errors = []
    for budget in placement.BUDGETS:
        nll = {arm: scores[f"{budget}__{arm}"].mean(axis=0) for arm in (*placement.NAMES, "frozen")}
        expected = report["adjudication"][budget]
        errors.extend(abs(values.mean() - expected["nll"][arm]) for arm, values in nll.items())
        differences = {f"pre_signed_minus_{arm}": nll["pre_signed"] - values for arm, values in nll.items() if arm != "pre_signed"}
        differences["post_signed_minus_post_axis"] = nll["post_signed"] - nll["post_axis"]
        differences["factorial_interaction"] = differences["pre_signed_minus_pre_axis"] - differences["post_signed_minus_post_axis"]
        for contrast, values in differences.items():
            observed = expected["paired"][contrast]
            quantiles = np.quantile((case_weights[valid] @ values) / sizes[valid], [0.025, 0.95, 0.975])
            reference = [observed["two_sided_95"][0], observed["one_sided_95_upper"], observed["two_sided_95"][1]]
            errors.extend((abs(values.mean() - observed["candidate_minus_reference"]), np.max(np.abs(quantiles - reference))))
            site_totals = np.stack([case_weights[:, mask] @ values[mask] for mask in by_site])
            balanced = (site_totals[:, represented] / sizes_by_site[:, represented]).mean(axis=0)
            balanced_limits = np.quantile(balanced, [0.025, 0.975])
            site_point = np.mean([values[mask].mean() for mask in by_site])
            errors.extend((abs(site_point - observed["equal_site_mean"]),
                           np.max(np.abs(balanced_limits - observed["equal_site_interval"]))))
            if int(represented.sum()) != observed["equal_site_bootstrap_draws"]:
                raise ValueError("equal-site bootstrap support differs")
    if max(errors) >= 1e-14:
        raise FloatingPointError(("unseen primary contrasts differ", max(errors)))
    primary = report["adjudication"]["updates"]["paired"]
    passes = all(primary[name]["one_sided_95_upper"] < 0 for name in ("pre_signed_minus_post_signed", "pre_signed_minus_pre_axis"))
    if passes != report["adjudication"]["prechart_joint_advantage"]:
        raise ValueError("unseen primary decision differs")
    return {"max_mean_or_registered_quantile_error": float(max(errors)), "prechart_joint_advantage": passes}


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = _read_json(placement.OUTPUT / "config.json")
    rows = placement.rows()
    locked_hash = _validate_lock(config, rows)
    report = _read_json(release.RESULT)
    if report["placement_lock_sha256"] != locked_hash or report["score_archive_sha256"] != _file_sha256(release.SCORES):
        raise ValueError("placement release lock or score artifact hash mismatch")
    if report["evaluation_source_sha256_lf"] != _file_sha256(release.__file__, canonical_lf=True):
        raise ValueError("the unseen scorer source differs from its release report")
    if report["jitter_seed"] != release.JITTER or report["seed_order"] != config["seeds"]:
        raise ValueError("unseen jitter seed or score-array seed order mismatch")
    observed, station, utc, coverage = _holdout(report)
    calibration, chart, prefix, downstreams, downstream_hashes = _calibration_and_downstreams(config, config["seeds"])
    mixture = calibration["mixture"]
    baseline = {seed: _model_losses(PhysicalReplay(chart, prefix, dataset, None, "none"), observed, mixture)
                for seed, dataset in downstreams.items()}
    records = {}
    with np.load(release.SCORES) as scores:
        if not np.array_equal(scores["station"], station) or not np.array_equal(scores["utc"], utc):
            raise ValueError("unseen score-array case keys differ from independently parsed cohort")
        for budget in config["budgets"]:
            frozen = scores[f"{budget}__frozen"]
            for seed_index, seed in enumerate(config["seeds"]):
                maximum = float(np.max(np.abs(baseline[seed] - frozen[seed_index])))
                if maximum >= LOSS_ATOL_FP64:
                    raise FloatingPointError(("frozen", seed, maximum))
                records[f"{budget}/frozen/{seed}"] = {"window_archive_max_error": maximum}
        for row in rows:
            arm, budget, seed = row["name"], row["budget"], row["seed"]
            scored = scores[f"{budget}__{arm}"][config["seeds"].index(seed)]
            result = _evaluate(scored, baseline[seed], row, config, chart, prefix, downstreams[seed], observed, mixture)
            archived = report["checkpoint_audits"][f"{budget}/{arm}/{seed}"]
            if max(result["window_archive_max_error"], abs(archived["mean_nll_nats_per_coord"] - scored.mean())) >= LOSS_ATOL_FP64:
                raise FloatingPointError((row["local_checkpoint"], result))
            records[f"{budget}/{arm}/{seed}"] = result
            print(row["local_checkpoint"], result["window_archive_max_error"], flush=True)
        adjudication = _adjudication(scores, station, utc, report)
    summary = {"device": "cpu", "audit_batch_size": BATCH, "unseen_windows": len(observed), "station_coverage": coverage,
               "checkpoint_count": len(rows), "score_archive_sha256": report["score_archive_sha256"],
               "subject_lock_sha256": locked_hash, "source_archive_hashes": {name: entry["sha256"] for name, entry in report["archive"]["archives"].items()},
               "historical_downstream_hashes": downstream_hashes,
               "prospective_metadata_sha256_lf": report["archive"]["prospective_metadata_sha256_lf"],
               "case_order_sha256": hashlib.sha256(json.dumps(list(zip(station, utc, strict=True))).encode()).hexdigest(),
               "maximum_per_window_error": max(result["window_archive_max_error"] for result in records.values()),
               "adjudication": adjudication, "per_arm_and_seed": records}
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
