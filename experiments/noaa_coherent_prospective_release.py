import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from experiments import noaa_coherent_prospective_fit as fit
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as signed_study
from experiments import stage_e_noaa_wind as wind
from experiments.noaa_ndbc_confirmation import _array_sha256, _intervals, file_sha256


STATIONS = ("46027", "46050", "46054")
YEARS = (2022, 2023, 2024, 2025)
CACHE = data.CACHE / "coherent_unseen"
METADATA = fit.ROOT / "experiments" / "results" / "noaa_coherent_external_metadata.json"
JITTER, BOOTSTRAP_SEED, BOOTSTRAP_DRAWS = 58131, 58133, 10000
RESULT = fit.OUTPUT / "unseen_confirmation.json"
SCORES = fit.OUTPUT / "unseen_confirmation_scores.npz"
REFERENCE = "pre_detail_only"
PRIMARY = ("pre_detail_only_minus_post_detail_only", "pre_detail_only_minus_pre_affine")


def canonical(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def verify_lock():
    lock_file = fit.OUTPUT / "lock.json"
    lock_bytes = canonical(lock_file)
    if signed_study.command("show", "HEAD:" + lock_file.relative_to(fit.ROOT).as_posix()) != lock_bytes:
        raise ValueError("the trial must be committed before accessing the unseen data")
    lock = json.loads(lock_bytes)
    fit.verify_fit(lock["settings"])
    if lock["settings"] != json.loads((fit.OUTPUT / "config.json").read_text(encoding="utf-8")):
        raise ValueError("the released fit differs from its fixed configuration")
    if any(file_sha256(fit.OUTPUT / name) != checksum for name, checksum in lock["checkpoints"].items()):
        raise ValueError("a trained checkpoint changed")
    registered = {}
    for path in (fit.ROOT / "experiments" / "noaa_coherent_prospective_release.py", METADATA):
        relative = path.relative_to(fit.ROOT).as_posix()
        committed = signed_study.command("show", lock["source_commit"] + ":" + relative)
        if committed != canonical(path):
            raise ValueError(f"{path.name} differs from its pre-release commit")
        registered[path.name] = hashlib.sha256(committed).hexdigest()
    return lock, hashlib.sha256(lock_bytes).hexdigest(), registered


def load_cohort(*, download=False):
    external = json.loads(METADATA.read_text(encoding="utf-8"))
    if tuple(external["primary_station_ids"]) != STATIONS or tuple(external["primary_years"]) != YEARS:
        raise ValueError("the selected stations or years changed")
    if set(STATIONS) & (set(data.STATIONS) | set(external["old_held_station_ids"])):
        raise ValueError("the release includes a previously observed station")
    expected = {(row["station"], row["year"]): row for row in external["requests"]}
    paths = {(station, year): data._archive_location(station, year) for station in STATIONS for year in YEARS}
    for key, (_, url) in paths.items():
        if url != expected[key]["archive_head_url"] or expected[key]["archive_status"] != 200:
            raise ValueError("an expected archive path or status changed")
    if download:
        CACHE.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda location: data._download_file(CACHE, *location), paths.values()))
    archives, table, coverage = {}, [], {}
    for station in STATIONS:
        observations = {}
        for year in YEARS:
            filename, url = paths[station, year]
            if (CACHE / filename).stat().st_size != expected[station, year]["compressed_bytes"]:
                raise ValueError(f"{filename} differs from the predeclared metadata receipt")
            hourly, archives[filename] = data._read_file(CACHE, year, filename, url)
            if not observations.keys().isdisjoint(hourly):
                raise ValueError("overlapping hourly source calendars")
            observations.update(hourly)
        windows, possible = data._windows(observations, YEARS[0], YEARS[-1] + 1)
        if not windows:
            raise ValueError(f"no complete window at registered station {station}")
        table.extend((start, station, values) for start, values in windows)
        start = data.GRID_EPOCH + np.asarray([row[0] for row in windows], dtype="timedelta64[h]")
        months, counts = np.unique(start.astype("datetime64[M]").astype(str), return_counts=True)
        coverage[station] = {"selected_valid_hours": len(observations), "grid_windows": possible,
                             "complete_windows": len(windows), "complete_by_month": dict(zip(months.tolist(), counts.tolist()))}
    table.sort(key=lambda row: row[:2])
    utc = data.GRID_EPOCH + np.asarray([row[0] for row in table], dtype="timedelta64[h]")
    cohort = {"windows": torch.from_numpy(np.asarray([row[2] for row in table], dtype=np.float32)),
              "stations": np.asarray([row[1] for row in table]), "starts_utc": utc, "months": utc.astype("datetime64[M]")}
    receipt = {"archives": archives, "coverage": coverage, "stations": list(STATIONS), "years": list(YEARS),
               "total_windows": len(table), "first_utc": str(utc[0]), "last_utc": str(utc[-1]),
               "prospective_metadata_sha256_lf": hashlib.sha256(canonical(METADATA)).hexdigest()}
    return cohort, receipt


def equal_site_interval(delta, index, station, draws):
    site_sum = np.asarray([np.bincount(index[station == label], weights=delta[station == label],
                                       minlength=draws.shape[-1]) for label in STATIONS])
    site_n = np.asarray([np.bincount(index[station == label], minlength=draws.shape[-1]) for label in STATIONS])
    draws_n = site_n[:, draws].sum(axis=-1)
    supported = (draws_n > 0).all(axis=0)
    estimates = (site_sum[:, draws].sum(axis=-1)[:, supported] / draws_n[:, supported]).mean(axis=0)
    return np.percentile(estimates, [2.5, 97.5]).tolist(), int(supported.sum())


def contrasts(scores, cohort):
    calendar = np.arange(np.datetime64(f"{YEARS[0]}-01", "M"),
                         np.datetime64(f"{YEARS[-1] + 1}-01", "M"), dtype="datetime64[M]")
    month = np.searchsorted(calendar, cohort["months"])
    month_n = np.bincount(month, minlength=len(calendar))
    if len(month_n) != len(calendar):
        raise ValueError("a held window is outside the declared time range")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(calendar), size=(BOOTSTRAP_DRAWS, len(calendar)))
    alternate = {}
    for block in (2, 3):
        start = rng.integers(len(calendar), size=(BOOTSTRAP_DRAWS, len(calendar) // block))
        alternate[str(block)] = ((start[..., None] + np.arange(block)) % len(calendar)).reshape(draws.shape)
    station = cohort["stations"]
    years = cohort["starts_utc"].astype("datetime64[Y]").astype(str)
    common = set.intersection(*(set(cohort["starts_utc"][station == location].tolist()) for location in STATIONS))
    common_mask = np.isin(cohort["starts_utc"], np.asarray(sorted(common), dtype="datetime64[h]"))
    result = {"month_counts": dict(zip(calendar.astype(str).tolist(), month_n.tolist())),
              "station_counts": {name: int((station == name).sum()) for name in STATIONS},
              "year_counts": {str(year): int((years == str(year)).sum()) for year in YEARS},
              "common_time_windows": int(common_mask.sum())}
    for budget in fit.BUDGETS:
        means = {name: scores[budget, name].mean(axis=0) for name in (*fit.NAMES, "frozen")}
        differences = {f"{REFERENCE}_minus_{arm}": means[REFERENCE] - values for arm, values in means.items()
                       if arm != REFERENCE}
        differences["pre_joint_minus_post_joint"] = means["pre_joint"] - means["post_joint"]
        differences["pre_joint_minus_pre_axis"] = means["pre_joint"] - means["pre_axis"]
        differences["post_joint_minus_post_axis"] = means["post_joint"] - means["post_axis"]
        differences["factorial_interaction"] = differences["pre_joint_minus_pre_axis"] - differences["post_joint_minus_post_axis"]
        differences["post_monomial_minus_pre_affine"] = means["post_monomial"] - means["pre_affine"]
        differences["pre_window_phase_minus_pre_affine"] = means["pre_window_phase"] - means["pre_affine"]
        paired = {}
        for name, delta in differences.items():
            site_means = {label: float(delta[station == label].mean()) for label in STATIONS}
            balanced, support = equal_site_interval(delta, month, station, draws)
            paired[name] = _intervals(delta, month, month_n, draws) | {
                "by_station": site_means, "by_year": {str(year): float(delta[years == str(year)].mean()) for year in YEARS},
                "circular_block_intervals": {size: _intervals(delta, month, month_n, trial)["two_sided_95"]
                                             for size, trial in alternate.items()},
                "without_station": {label: float(delta[station != label].mean()) for label in STATIONS},
                "equal_site_mean": float(np.mean(list(site_means.values()))),
                "equal_site_interval": balanced, "equal_site_bootstrap_draws": support,
                "common_time_mean": float(delta[common_mask].mean()) if common else None,
            }
        result[budget] = {"nll": {name: float(per_window.mean()) for name, per_window in means.items()}, "paired": paired}
    tests = result["updates"]["paired"]
    result["pre_detail_joint_advantage"] = all(tests[name]["one_sided_95_upper"] < 0 for name in PRIMARY)
    return result


def load_correction(model, row, lock):
    key = f"{row['budget']}/{row['name']}/{row['seed']}"
    filename = row["local_checkpoint"]
    if lock["updates_name_seed"][key] != filename or lock["checkpoints"][filename] != row["checkpoint_sha256"]:
        raise ValueError("the checkpoint mapping changed after fitting")
    model.correction.load_state_dict(torch.load(fit.OUTPUT / filename, map_location="cpu", weights_only=True))


def main():
    torch.set_num_threads(3)
    if RESULT.exists() or SCORES.exists():
        raise FileExistsError("preserve the existing prospective results")
    lock, lock_sha, registered = verify_lock()
    cohort, receipt = load_cohort(download=True)
    jittered = wind.jitter(cohort["windows"], JITTER).double()
    rows = {(row["budget"], row["name"], row["seed"]): row for row in fit.rows()}
    if set(rows) != fit.expected_keys():
        raise ValueError("the fit key set changed")
    scale = lock["settings"]["scale_m_s"]
    audits, all_scores = {}, {}
    for name in (*fit.NAMES, "frozen"):
        for budget in fit.BUDGETS:
            scores = []
            for seed in fit.SEEDS:
                model, prior = fit.build("pre_joint" if name == "frozen" else name, seed, scale)
                if name != "frozen":
                    load_correction(model, rows[budget, name, seed], lock)
                details = fit.placement.evaluate(model, prior, jittered)
                scores.append(details.pop("window_losses"))
                audits[f"{budget}/{name}/{seed}"] = details
                print(budget, name, seed, details["mean_nll_nats_per_coord"], flush=True)
            all_scores[budget, name] = np.asarray(scores)
    np.savez_compressed(SCORES, **{f"{b}__{n}": x for (b, n), x in all_scores.items()},
                        station=cohort["stations"], utc=cohort["starts_utc"].astype(str))
    report = {"coherent_lock_sha256": lock_sha, "locked_release_files_sha256_lf": registered, "archive": receipt,
              "seed_order": list(fit.SEEDS), "score_archive_sha256": file_sha256(SCORES), "jitter_seed": JITTER,
              "raw_windows_sha256_le_f32": _array_sha256(cohort["windows"].numpy(), "<f4"),
              "jittered_windows_sha256_le_f32": _array_sha256(jittered.float().numpy(), "<f4"),
              "checkpoint_audits": audits, "adjudication": contrasts(all_scores, cohort)}
    wind.write(RESULT, report)


if __name__ == "__main__":
    main()
