import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from experiments import monomial_noaa_confirmation as parent
from experiments import noaa_monomial_placement as fit
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as signed_study
from experiments import stage_e_noaa_wind as wind
from experiments.noaa_ndbc_confirmation import _array_sha256, _intervals, file_sha256


STATIONS = ("46014", "46028", "46011")
YEARS = (2022, 2023, 2024, 2025)
CACHE = data.CACHE / "placement_unseen"
JITTER = 58109
BOOTSTRAP_SEED = 58117
BOOTSTRAP_DRAWS = 10000
RESULT = fit.OUTPUT / "unseen_confirmation.json"
SCORES = fit.OUTPUT / "unseen_confirmation_scores.npz"
METADATA = fit.ROOT / "experiments" / "results" / "noaa_external_placement_metadata.json"


def canonical(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def verify_lock():
    lock_path = fit.OUTPUT / "lock.json"
    local = canonical(lock_path)
    tracked = signed_study.command("show", "HEAD:" + lock_path.relative_to(fit.ROOT).as_posix())
    if local != tracked:
        raise ValueError("the placement lock must be committed before the unseen-site release")
    record = json.loads(tracked)
    settings = record["settings"]
    if settings != json.loads((fit.OUTPUT / "config.json").read_text(encoding="utf-8")):
        raise ValueError("configuration differs from the frozen fit")
    if signed_study.source_hash(settings["fit_python_paths"]) != settings["fit_python_sha256"]:
        raise ValueError("fitted code differs from the frozen fit")
    if file_sha256(fit.PROTOCOL) != settings["protocol_sha256"] or parent.verify_lock() != settings["locked_parent"]:
        raise ValueError("a governing protocol or parent lock changed")
    for location, archives in ((fit.BASE, settings["downstream_sha256"]), (fit.OUTPUT, record["checkpoints"])):
        if any(file_sha256(location / path) != checksum for path, checksum in archives.items()):
            raise ValueError("a fitted checkpoint or frozen calibration changed")
    evaluator = fit.ROOT / "experiments" / "noaa_monomial_placement_release.py"
    recorded_source = signed_study.command("show", record["source_commit"] + ":" + evaluator.relative_to(fit.ROOT).as_posix())
    if canonical(evaluator) != recorded_source:
        raise ValueError("release scorer changed after lock")
    recorded_receipt = signed_study.command("show", record["source_commit"] + ":" + METADATA.relative_to(fit.ROOT).as_posix())
    if canonical(METADATA) != recorded_receipt:
        raise ValueError("release metadata changed after lock")
    return record, hashlib.sha256(tracked).hexdigest(), hashlib.sha256(recorded_source).hexdigest()


def load_cohort(*, download=False):
    if set(STATIONS) & set(data.STATIONS):
        raise ValueError("confirmation contains seen stations")
    CACHE.mkdir(exist_ok=True, parents=True)
    archive_paths = {(station, year): data._archive_location(station, year) for station in STATIONS for year in YEARS}
    external = json.loads(METADATA.read_text(encoding="utf-8"))
    if tuple(external["primary_station_ids"]) != STATIONS or tuple(external["primary_years"]) != YEARS:
        raise ValueError("the metadata shortlist changed")
    expected = {(row["station"], row["year"]): row for row in external["requests"]}
    if download:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda location: data._download_file(CACHE, *location), archive_paths.values()))
    receipts, raw_windows, stats = {}, [], {}
    for station in STATIONS:
        observations = {}
        for year in YEARS:
            filename, url = archive_paths[station, year]
            head = expected[station, year]
            if url != head["archive_head_url"] or (CACHE / filename).stat().st_size != head["compressed_bytes"]:
                raise ValueError(f"{filename} differs from its fixed metadata receipt")
            hourly, receipts[filename] = data._read_file(CACHE, year, filename, url)
            if not observations.keys().isdisjoint(hourly):
                raise ValueError("overlapping hourly source calendars")
            observations.update(hourly)
        station_windows, possible = data._windows(observations, YEARS[0], YEARS[-1] + 1)
        if not station_windows:
            raise ValueError(f"{station} has no eligible complete windows")
        raw_windows.extend((start, station, values) for start, values in station_windows)
        station_dates = data.GRID_EPOCH + np.asarray([row[0] for row in station_windows], dtype="timedelta64[h]")
        month_labels, counts = np.unique(station_dates.astype("datetime64[M]").astype(str), return_counts=True)
        stats[station] = {"selected_valid_hours": len(observations), "grid_windows": possible,
                          "complete_windows": len(station_windows),
                          "complete_by_month": dict(zip(month_labels.tolist(), counts.tolist()))}
    raw_windows.sort(key=lambda row: row[:2])
    windows = torch.from_numpy(np.asarray([row[2] for row in raw_windows], dtype=np.float32))
    station_labels = np.asarray([row[1] for row in raw_windows])
    utc = data.GRID_EPOCH + np.asarray([row[0] for row in raw_windows], dtype="timedelta64[h]")
    observation = {"windows": windows, "stations": station_labels, "starts_utc": utc,
                   "months": utc.astype("datetime64[M]")}
    receipt = {"archives": receipts, "coverage": stats, "years": list(YEARS), "stations": list(STATIONS),
               "total_windows": len(raw_windows), "first_utc": str(utc[0]), "last_utc": str(utc[-1]),
               "prospective_metadata_sha256_lf": hashlib.sha256(canonical(METADATA)).hexdigest()}
    return observation, receipt


def balanced_interval(difference, indices, site, draws):
    month_counts = np.asarray([np.bincount(indices[site == location], minlength=draws.shape[-1])
                               for location in STATIONS])
    month_sums = np.asarray([np.bincount(indices[site == location], weights=difference[site == location],
                                        minlength=draws.shape[-1]) for location in STATIONS])
    sampled_n = month_counts[:, draws].sum(axis=-1)
    sampled_s = month_sums[:, draws].sum(axis=-1)
    represented = (sampled_n > 0).all(axis=0)
    estimates = (sampled_s[:, represented] / sampled_n[:, represented]).mean(axis=0)
    return np.percentile(estimates, [2.5, 97.5]).tolist(), int(represented.sum())


def contrasts(scores, cohort):
    calendar = np.arange(np.datetime64(f"{YEARS[0]}-01", "M"),
                         np.datetime64(f"{YEARS[-1] + 1}-01", "M"), dtype="datetime64[M]")
    indices = np.searchsorted(calendar, cohort["months"])
    counts = np.bincount(indices, minlength=len(calendar))
    if len(counts) != len(calendar):
        raise ValueError("window outside the target calendar")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(calendar), size=(BOOTSTRAP_DRAWS, len(calendar)))
    alternate = {}
    for block in (2, 3):
        start = rng.integers(len(calendar), size=(BOOTSTRAP_DRAWS, len(calendar) // block))
        alternate[str(block)] = ((start[..., None] + np.arange(block)) % len(calendar)).reshape(draws.shape)
    site = cohort["stations"]
    years = cohort["starts_utc"].astype("datetime64[Y]").astype(str)
    common = set.intersection(*(set(cohort["starts_utc"][site == station].tolist()) for station in STATIONS))
    common_mask = np.isin(cohort["starts_utc"], np.asarray(sorted(common), dtype="datetime64[h]"))
    result = {"month_counts": dict(zip(calendar.astype(str).tolist(), counts.tolist())),
              "station_counts": {name: int((site == name).sum()) for name in STATIONS},
              "year_counts": {str(year): int((years == str(year)).sum()) for year in YEARS},
              "common_time_windows": int(common_mask.sum())}
    for budget in fit.BUDGETS:
        arms = (*fit.NAMES, "frozen")
        point = {name: np.asarray(scores[budget, name]).mean(axis=0) for name in arms}
        refer = {f"pre_signed_minus_{name}": point["pre_signed"] - point[name] for name in arms
                 if name != "pre_signed"}
        refer["post_signed_minus_post_axis"] = point["post_signed"] - point["post_axis"]
        refer["factorial_interaction"] = refer["pre_signed_minus_pre_axis"] - refer["post_signed_minus_post_axis"]
        paired = {}
        for name, difference in refer.items():
            site_means = {station: float(difference[site == station].mean()) for station in STATIONS}
            balanced, balanced_draws = balanced_interval(difference, indices, site, draws)
            paired[name] = _intervals(difference, indices, counts, draws) | {
                "by_station": site_means,
                "by_year": {str(year): float(difference[years == str(year)].mean()) for year in YEARS},
                "circular_block_intervals": {size: _intervals(difference, indices, counts, trial)["two_sided_95"]
                                             for size, trial in alternate.items()},
                "equal_site_mean": float(np.mean(list(site_means.values()))),
                "equal_site_interval": balanced, "equal_site_bootstrap_draws": balanced_draws,
                "common_time_mean": float(difference[common_mask].mean()) if common else None,
                "without_station": {station: float(difference[site != station].mean()) for station in STATIONS},
            }
        result[budget] = {"nll": {name: float(per_window.mean()) for name, per_window in point.items()},
                          "paired": paired}
    tests = result["updates"]["paired"]
    result["prechart_joint_advantage"] = all(tests[name]["one_sided_95_upper"] < 0
                                              for name in ("pre_signed_minus_post_signed", "pre_signed_minus_pre_axis"))
    return result


def load_correction(model, row, lock):
    path = row["local_checkpoint"]
    key = f"{row['budget']}/{row['name']}/{row['seed']}"
    if lock["updates_name_seed"][key] != path or lock["checkpoints"][path] != row["checkpoint_sha256"]:
        raise ValueError("checkpoint mapping differs from the fit lock")
    model.correction.load_state_dict(torch.load(fit.OUTPUT / path, map_location="cpu", weights_only=True))


def main():
    torch.set_num_threads(3)
    if RESULT.exists() or SCORES.exists():
        raise FileExistsError("preserve the existing unseen-site results")
    lock, lock_hash, scorer_hash = verify_lock()
    cohort, receipt = load_cohort(download=True)
    physical = wind.jitter(cohort["windows"], JITTER).double()
    scale = lock["settings"]["scale_m_s"]
    indexed = {(row["budget"], row["name"], row["seed"]): row for row in fit.rows()}
    if set(indexed) != fit.expected_keys():
        raise ValueError("fitted arm keys changed")
    all_scores, audits = {}, {}
    for budget in fit.BUDGETS:
        for name in (*fit.NAMES, "frozen"):
            scores = []
            for seed in fit.SEEDS:
                model, prior = fit.build("post_signed" if name == "frozen" else name, seed, scale)
                if name != "frozen":
                    load_correction(model, indexed[budget, name, seed], lock)
                record = fit.evaluate(model, prior, physical)
                scores.append(record.pop("window_losses"))
                audits[f"{budget}/{name}/{seed}"] = record
                print(budget, name, seed, record["mean_nll_nats_per_coord"], flush=True)
            all_scores[budget, name] = np.asarray(scores, dtype=np.float64)
    arrays = {f"{budget}__{name}": values for (budget, name), values in all_scores.items()}
    np.savez_compressed(SCORES, **arrays, station=cohort["stations"], utc=cohort["starts_utc"].astype(str))
    report = {"placement_lock_sha256": lock_hash, "evaluation_source_sha256_lf": scorer_hash, "archive": receipt,
              "seed_order": list(fit.SEEDS), "score_archive_sha256": file_sha256(SCORES), "jitter_seed": JITTER,
              "raw_windows_sha256_le_f32": _array_sha256(cohort["windows"].numpy(), "<f4"),
              "jittered_windows_sha256_le_f32": _array_sha256(physical.float().numpy(), "<f4"),
              "checkpoint_audits": audits, "adjudication": contrasts(all_scores, cohort)}
    wind.write(RESULT, report)


if __name__ == "__main__":
    main()
