import hashlib
import json
import pickletools
import shutil
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

from experiments import noaa_coherent_prospective_fit as fit
from experiments import noaa_coherent_prospective_release as release
from experiments import noaa_monomial_placement as placement
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as historical
from experiments import stage_e_noaa_wind as wind
from experiments.noaa_monomial_placement_audit import (
    BATCH,
    LOSS_ATOL_FP64,
    PhysicalReplay,
    _both_directions,
    _calibration_and_downstreams,
    _development,
    _file_sha256,
    _jitter,
    _model_losses,
    _read_json,
    _tensor_state_sha256,
    _window_sha256,
)


DEV_OUTPUT = fit.OUTPUT / "independent_coherent_checkpoint_audit.json"
HELD_OUTPUT = fit.OUTPUT / "independent_coherent_unseen_audit.json"
SCORE_ATOL = 3e-12


def _read_ledger():
    return [json.loads(line) for line in (fit.OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]


def _check_fit_lock(config, rows):
    path = fit.OUTPUT / "lock.json"
    lock = _read_json(path)
    if lock["settings"] != config:
        raise ValueError("the prospective config differs from the checkpoint lock")
    keys = [(row["budget"], row["name"], row["seed"]) for row in rows]
    required = {(budget, name, seed) for budget in fit.BUDGETS for name in fit.NAMES for seed in fit.SEEDS}
    if len(set(keys)) != len(keys) or set(keys) != required:
        raise ValueError("the fit ledger is incomplete or contains unregistered or duplicate entries")
    expected_names = {"/".join(map(str, key)): row["local_checkpoint"] for key, row in zip(keys, rows, strict=True)}
    expected_hashes = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
    if lock["updates_name_seed"] != expected_names or lock["checkpoints"] != expected_hashes or len(expected_hashes) != len(rows):
        raise ValueError("the checkpoint mapping differs from the frozen fit")
    source = hashlib.sha256()
    for relative in config["fit_python_paths"]:
        source.update(relative.encode() + b"\0" + bytes.fromhex(_file_sha256(fit.ROOT / relative, canonical_lf=True)))
    if source.hexdigest() != config["fit_python_sha256"] or _file_sha256(fit.PROTOCOL) != config["protocol_sha256"]:
        raise ValueError("the registered prospective code or protocol changed")
    prior_lock = placement.OUTPUT / "lock.json"
    if config["parent_lock_sha256"] != _file_sha256(prior_lock, canonical_lf=True):
        raise ValueError("the inherited placement checkpoint lock changed")
    inherited = _read_json(prior_lock)["settings"]
    if inherited["locked_parent"] != _file_sha256(historical.OUTPUT / "lock.json", canonical_lf=True):
        raise ValueError("the inherited legacy calibration lock changed")
    return _file_sha256(path, canonical_lf=True)


def _checkpoint_file(row):
    filename = row["local_checkpoint"]
    path = fit.OUTPUT / filename
    if path.resolve().parent != fit.OUTPUT.resolve() or _file_sha256(path) != row["checkpoint_sha256"]:
        raise ValueError(f"unmatched original correction bytes: {filename}")
    if "origin" in row:
        original = (fit.ROOT / row["origin"]).resolve()
        if not original.is_relative_to(fit.ROOT) or (original.exists() and _file_sha256(original) != row["checkpoint_sha256"]):
            raise ValueError(f"unmatched reused numerical origin: {filename}")
    return path


def _portable_files(paths):
    audit = {}
    with tempfile.TemporaryDirectory(prefix="coherent-checkpoint-audit-") as directory:
        for path in paths:
            with zipfile.ZipFile(path) as zipped:
                members = zipped.namelist()
                if any(name.startswith(("/", "\\")) or ".." in name.split("/") for name in members):
                    raise ValueError(f"unportable serialized member in {path.name}")
                pickle = zipped.read(next(name for name in members if name.endswith("/data.pkl")))
                strings = [value for _, value, _ in pickletools.genops(pickle) if isinstance(value, str)]
                if any(value.startswith(("/", "\\")) or ":\\" in value or ":/" in value for value in strings):
                    raise ValueError(f"filesystem path embedded in {path.name}")
            relocated = Path(directory) / "relocated.pt"
            shutil.copyfile(path, relocated)
            digest = _file_sha256(path)
            if _file_sha256(relocated) != digest:
                raise ValueError(f"relocated checkpoint is not a byte copy: {path.name}")
            observed = torch.load(relocated, map_location="cpu", weights_only=True)
            if not isinstance(observed, dict):
                raise ValueError(f"checkpoint lacks a portable state mapping: {path.name}")
            audit[path.relative_to(fit.ROOT).as_posix()] = {"sha256": digest, "bytes": path.stat().st_size,
                                                         "zip_members": len(members), "state_keys": len(observed)}
    return audit


def _model_bundle(row, config, chart, prefix, downstream, mixture):
    path = _checkpoint_file(row)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    correction = fit.make_correction(row["name"]).double().eval().requires_grad_(False)
    correction.load_state_dict(weights)
    before = row["name"].startswith("pre_")
    scale = config["scale_m_s"]
    replay = PhysicalReplay(chart, prefix, downstream, correction, "raw" if before else "residual",
                            scale if before else 1.0, score_attachment_inverse=False)
    production, prior = fit.build(row["name"], row["seed"], scale, exact=True)
    production.correction.load_state_dict(weights)
    if production.before != before or production.scale != scale:
        raise ValueError(f"production placement disagrees with the correction label: {path.name}")
    for section, state in (("prefix", prefix), ("downstream", downstream), ("correction", correction)):
        if _tensor_state_sha256(getattr(production, section)) != _tensor_state_sha256(state):
            raise ValueError(f"unexpected production {section} tensors in {path.name}")
    if set(mixture) != set(prior.state_dict()):
        raise ValueError(f"unexpected production base parameters in {path.name}")
    for name, value in mixture.items():
        if not torch.equal(prior.state_dict()[name], value.double()):
            raise ValueError(f"unexpected production base tensor {name} in {path.name}")
    frozen_chart = chart.state()
    eligible = {"spectral_center": frozen_chart["center"], "spectral_scale": frozen_chart["scale"],
                "spectral_logdet": frozen_chart["logdet"]}
    for part in ("position", "lag"):
        eligible.update({f"{part}.{name}": value for name, value in frozen_chart[part].items()})
    actual = production.chart.state_dict()
    if set(actual) != set(eligible) or any(not torch.equal(eligible[key].double(), actual[key]) for key in eligible):
        raise ValueError(f"production physical calibration differs from the frozen parent: {path.name}")
    return replay, production


def _score_check(reference, observed, mean):
    archived = np.asarray(reference, dtype=np.float64)
    if archived.shape != observed.shape or not np.isfinite(archived).all() or not np.isfinite(observed).all():
        raise ValueError("the scored windows have changed shape or contain nonfinite values")
    point = float(np.max(np.abs(observed - archived)))
    curve = float(abs(observed.mean() - mean))
    if max(point, curve) >= SCORE_ATOL:
        raise FloatingPointError((point, curve))
    return {"max_window_nll_error": point, "mean_nll_error": curve}


def _verify_development(rows, config, chart, prefix, downstreams, mixture):
    development, eligibility = _development(config)
    records = {}
    inherited = {}
    parent_runs = {(row["budget"], row["name"], row["seed"]): row for row in historical.rows()}
    for seed, downstream in downstreams.items():
        base = PhysicalReplay(chart, prefix, downstream, None, "none")
        observed = _model_losses(base, development, mixture)
        expected = parent_runs["updates", "signed_fused", seed]["validation"]["window_losses"]
        gap = float(np.max(np.abs(observed - expected)))
        if gap >= 8e-6:
            raise FloatingPointError((seed, "parent likelihood score", gap))
        inherited[str(seed)] = gap
    for row in rows:
        filename = row["local_checkpoint"]
        replay, production = _model_bundle(row, config, chart, prefix, downstreams[row["seed"]], mixture)
        observed = _model_losses(replay, development, mixture)
        validation = row["validation"]
        scores = _score_check(validation["window_losses"], observed, validation["mean_nll_nats_per_coord"])
        directions = _both_directions(replay, production, development[:24], mixture)
        records[filename] = scores | {"production_and_manual": directions}
        print(filename, scores["max_window_nll_error"], flush=True)
    return {"development_windows": len(development), "historical_development_input": eligibility,
            "inherited_locked_fp32_score_gap": inherited, "checkpoint_count": len(records),
            "max_window_nll_error": max(record["max_window_nll_error"] for record in records.values()),
            "per_checkpoint": records}


def _holdout(report):
    observed = report["archive"]
    stations, years = list(release.STATIONS), list(release.YEARS)
    if observed["stations"] != stations or observed["years"] != years:
        raise ValueError("the scorer's physical cohort differs from the predeclared site and year list")
    metadata = _read_json(release.METADATA)
    if metadata["primary_station_ids"] != stations or metadata["primary_years"] != years:
        raise ValueError("the metadata receipt specifies a different geographic cohort")
    if set(stations) & (set(data.STATIONS) | set(metadata["old_held_station_ids"])):
        raise ValueError("the prospective archive contains fitted or previous release sites")
    metadata_hash = _file_sha256(release.METADATA, canonical_lf=True)
    if metadata_hash != observed["prospective_metadata_sha256_lf"]:
        raise ValueError("the metadata receipt hash changed")
    heads = {(row["station"], row["year"]): row for row in metadata["requests"]}
    receipts, coverage, cases = {}, {}, []
    for station in stations:
        samples = {}
        for year in years:
            filename, url = data._archive_location(station, year)
            path = release.CACHE / filename
            head = heads[station, year]
            expected = observed["archives"][filename]
            if url != head["archive_head_url"] or head["archive_status"] != 200 or path.stat().st_size != head["compressed_bytes"]:
                raise ValueError(f"mismatched availability receipt: {filename}")
            if _file_sha256(path) != expected["sha256"]:
                raise ValueError(f"mismatched original cached observations: {filename}")
            hourly, receipts[filename] = data._read_file(release.CACHE, year, filename, url)
            if samples.keys() & hourly.keys():
                raise ValueError(f"calendar years overlap at station {station}")
            samples.update(hourly)
        station_windows, possible = data._windows(samples, years[0], years[-1] + 1)
        stamp = data.GRID_EPOCH + np.asarray([row[0] for row in station_windows], dtype="timedelta64[h]")
        months, sizes = np.unique(stamp.astype("datetime64[M]").astype(str), return_counts=True)
        coverage[station] = {"selected_valid_hours": len(samples), "grid_windows": possible,
                             "complete_windows": len(station_windows),
                             "complete_by_month": dict(zip(months.tolist(), sizes.tolist(), strict=True))}
        cases.extend((start, station, values) for start, values in station_windows)
    if json.loads(json.dumps(receipts)) != observed["archives"] or coverage != observed["coverage"]:
        raise ValueError("held source receipts or complete-case coverage mismatch")
    cases.sort(key=lambda row: row[:2])
    if len(cases) != observed["total_windows"] or len(set(row[:2] for row in cases)) != len(cases):
        raise ValueError("held keys are repeated or have a different count")
    hours, station, values = zip(*cases, strict=True)
    utc = (data.GRID_EPOCH + np.asarray(hours, dtype="timedelta64[h]")).astype(str)
    if str(utc[0]) != observed["first_utc"] or str(utc[-1]) != observed["last_utc"]:
        raise ValueError("held calendar endpoints differ")
    raw = torch.from_numpy(np.asarray(values, dtype=np.float32))
    jittered = _jitter(raw, release.JITTER, wind.JITTER_HALF_WIDTH)
    if _window_sha256(raw) != report["raw_windows_sha256_le_f32"] or _window_sha256(jittered) != report["jittered_windows_sha256_le_f32"]:
        raise ValueError("the physical wind array or independent jitter replay differs from archived input")
    return jittered, np.asarray(station), utc, coverage


def _contrast_delta(label, scores):
    if label == "factorial_interaction":
        return (scores["pre_joint"] - scores["pre_axis"]) - (scores["post_joint"] - scores["post_axis"])
    first, second = label.split("_minus_", maxsplit=1)
    return scores[first] - scores[second]


def _utc_weights(utc):
    months = utc.astype("datetime64[M]")
    origin = np.datetime64(f"{release.YEARS[0]}-01", "M")
    count = 12 * len(release.YEARS)
    index = (months - origin).astype(int)
    if index.min() < 0 or index.max() >= count:
        raise ValueError("the held keys contain months outside the frozen calendar")
    rng = np.random.default_rng(release.BOOTSTRAP_SEED)
    draws = rng.integers(count, size=(release.BOOTSTRAP_DRAWS, count))
    matrix = (draws[..., None] == np.arange(count)).sum(axis=1)
    variants = {}
    for length in (2, 3):
        starts = rng.integers(count, size=(len(draws), count // length))
        states = ((starts[..., None] + np.arange(length)) % count).reshape(draws.shape)
        variants[str(length)] = (states[..., None] == np.arange(count)).sum(axis=1)
    return index, matrix, variants


def _quantiles(delta, weights, quantiles):
    population = weights.sum(axis=-1)
    active = population > 0
    transformed = (weights[active] @ delta) / population[active]
    return np.quantile(transformed, quantiles)


def _paired_check(delta, observed, month_index, draws, alternatives, station, utc):
    weights = draws[:, month_index]
    comparison = [abs(delta.mean() - observed["candidate_minus_reference"])]
    if int(np.count_nonzero(weights.sum(axis=-1))) != observed["bootstrap_support"]:
        raise ValueError("pooled bootstrap support differs")
    estimated = _quantiles(delta, weights, [0.025, 0.95, 0.975])
    expected = [observed["two_sided_95"][0], observed["one_sided_95_upper"], observed["two_sided_95"][1]]
    comparison.append(np.max(np.abs(estimated - expected)))
    for size, limits in observed.get("circular_block_intervals", {}).items():
        replay = _quantiles(delta, alternatives[size][:, month_index], [0.025, 0.975])
        comparison.append(np.max(np.abs(replay - limits)))
    if "equal_site_interval" in observed:
        masks = [station == site for site in release.STATIONS]
        totals = np.stack([weights[:, mask] @ delta[mask] for mask in masks])
        counts = np.stack([weights[:, mask].sum(axis=-1) for mask in masks])
        eligible = (counts > 0).all(axis=0)
        centers = (totals[:, eligible] / counts[:, eligible]).mean(axis=0)
        comparison.append(np.max(np.abs(np.quantile(centers, [0.025, 0.975]) - observed["equal_site_interval"])))
        comparison.append(abs(np.mean([delta[mask].mean() for mask in masks]) - observed["equal_site_mean"]))
        if int(eligible.sum()) != observed["equal_site_bootstrap_draws"]:
            raise ValueError("equal-site bootstrap support differs")
    for site, mean in observed.get("by_station", {}).items():
        comparison.append(abs(delta[station == site].mean() - mean))
    for site, mean in observed.get("without_station", {}).items():
        comparison.append(abs(delta[station != site].mean() - mean))
    for year, mean in observed.get("by_year", {}).items():
        comparison.append(abs(delta[np.char.startswith(utc, year)].mean() - mean))
    common = set.intersection(*(set(utc[station == site]) for site in release.STATIONS))
    if common:
        comparison.append(abs(delta[np.isin(utc, list(common))].mean() - observed["common_time_mean"]))
    elif observed["common_time_mean"] is not None:
        raise ValueError("the archived scorer reports common-time means without common-time windows")
    return float(max(comparison))


def _statistics(archive, station, utc, report):
    index, draws, alternatives = _utc_weights(utc)
    table = report["adjudication"]
    calendar = np.arange(f"{release.YEARS[0]}-01", f"{release.YEARS[-1] + 1}-01", dtype="datetime64[M]")
    monthly = dict(zip(calendar.astype(str).tolist(), np.bincount(index, minlength=len(calendar)).tolist(), strict=True))
    if monthly != table["month_counts"]:
        raise ValueError("paired month coverage differs")
    if {site: int(np.count_nonzero(station == site)) for site in release.STATIONS} != table["station_counts"]:
        raise ValueError("paired station coverage differs")
    if {str(year): int(np.count_nonzero(np.char.startswith(utc, str(year)))) for year in release.YEARS} != table["year_counts"]:
        raise ValueError("paired year coverage differs")
    common = set.intersection(*(set(utc[station == site]) for site in release.STATIONS))
    if int(np.count_nonzero(np.isin(utc, list(common)))) != table["common_time_windows"]:
        raise ValueError("paired common-time coverage differs")
    errors = []
    for budget in fit.BUDGETS:
        scores = {name: archive[f"{budget}__{name}"].mean(axis=0) for name in (*fit.NAMES, "frozen")}
        expected = table[budget]
        errors.extend(abs(values.mean() - expected["nll"][name]) for name, values in scores.items())
        errors.extend(_paired_check(_contrast_delta(label, scores), observed, index, draws, alternatives, station, utc)
                      for label, observed in expected["paired"].items())
    if max(errors) >= 1e-14:
        raise FloatingPointError(("paired held means or intervals differ", max(errors)))
    primary = ("pre_detail_only_minus_post_detail_only", "pre_detail_only_minus_pre_affine")
    pairs = table["updates"]["paired"]
    decision = all(pairs[label]["one_sided_95_upper"] < 0 for label in primary)
    if tuple(release.PRIMARY) != primary or decision != table["pre_detail_joint_advantage"]:
        raise ValueError("the held decision differs from the frozen pair of primary contrasts")
    return {"max_mean_or_paired_quantile_error": float(max(errors)), "both_prespecified_upper_bounds_negative": decision,
            "registered_primary_upper_bounds": {label: pairs[label]["one_sided_95_upper"] for label in primary}}


def _verify_held(config, rows, locked_hash, chart, prefix, downstreams, mixture):
    report = _read_json(release.RESULT)
    if report["coherent_lock_sha256"] != locked_hash or report["score_archive_sha256"] != _file_sha256(release.SCORES):
        raise ValueError("unmatched unseen checkpoint lock or score-array checksum")
    frozen_release_files = {}
    source_commit = _read_json(fit.OUTPUT / "lock.json")["source_commit"]
    for path in (Path(release.__file__), release.METADATA):
        blob = historical.command("show", source_commit + ":" + path.relative_to(fit.ROOT).as_posix())
        digest = hashlib.sha256(blob).hexdigest()
        if digest != _file_sha256(path, canonical_lf=True):
            raise ValueError(f"unmatched release source or metadata at the fit lock: {path.name}")
        frozen_release_files[path.name] = digest
    if report["locked_release_files_sha256_lf"] != frozen_release_files:
        raise ValueError("the official unseen score report does not bind the frozen release files")
    if report["jitter_seed"] != release.JITTER or report["seed_order"] != list(fit.SEEDS):
        raise ValueError("the frozen score array uses a different jitter stream or seed order")
    observed, station, utc, coverage = _holdout(report)
    baseline = {seed: _model_losses(PhysicalReplay(chart, prefix, module, None, "none"), observed, mixture)
                for seed, module in downstreams.items()}
    records = {}
    with np.load(release.SCORES) as archive:
        if not np.array_equal(archive["station"], station) or not np.array_equal(archive["utc"], utc):
            raise ValueError("the stored per-window order differs from chronological station keys")
        for budget in fit.BUDGETS:
            for index, seed in enumerate(fit.SEEDS):
                name = f"{budget}/frozen/{seed}"
                expected = report["checkpoint_audits"][name]["mean_nll_nats_per_coord"]
                records[name] = _score_check(archive[f"{budget}__frozen"][index], baseline[seed], expected)
        for row in rows:
            budget, arm, seed = row["budget"], row["name"], row["seed"]
            name = f"{budget}/{arm}/{seed}"
            replay, production = _model_bundle(row, config, chart, prefix, downstreams[seed], mixture)
            reproduced = _model_losses(replay, observed, mixture)
            recorded = archive[f"{budget}__{arm}"][list(fit.SEEDS).index(seed)]
            expected = report["checkpoint_audits"][name]["mean_nll_nats_per_coord"]
            records[name] = _score_check(recorded, reproduced, expected)
            records[name]["production_and_manual"] = _both_directions(replay, production, observed[:24], mixture)
            print(name, records[name]["max_window_nll_error"], flush=True)
        conclusion = _statistics(archive, station, utc, report)
    return {"held_windows": len(observed), "station_coverage": coverage, "checkpoint_count": len(rows),
            "score_archive_sha256": report["score_archive_sha256"],
            "metadata_sha256_lf": report["archive"]["prospective_metadata_sha256_lf"],
            "source_archive_hashes": {name: value["sha256"] for name, value in report["archive"]["archives"].items()},
            "physical_key_order_sha256": hashlib.sha256(json.dumps(list(zip(station, utc, strict=True))).encode()).hexdigest(),
            "max_window_nll_error": max(record["max_window_nll_error"] for record in records.values()),
            "adjudication": conclusion, "per_arm_and_seed": records}


def _write_new(path, summary):
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(path, flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = _read_json(fit.OUTPUT / "config.json")
    rows = _read_ledger()
    locked_hash = _check_fit_lock(config, rows)
    calibration, chart, prefix, downstreams, downstream_hashes = _calibration_and_downstreams(config, list(fit.SEEDS))
    mixture = calibration["mixture"]
    base = {"device": "cpu", "audit_batch_size": BATCH, "fit_lock_sha256_lf": locked_hash,
            "historical_downstream_hashes": downstream_hashes,
            "orientation": "Independent physical composition with a forward attachment, historical downstream inverse for scoring and reversed composition for sampling."}
    if not DEV_OUTPUT.exists():
        portable = [_checkpoint_file(row) for row in rows] + [historical.OUTPUT / name for name in downstream_hashes]
        dev = _verify_development(rows, config, chart, prefix, downstreams, mixture)
        dev["relocated_weights_only_checkpoints"] = _portable_files(portable)
        _write_new(DEV_OUTPUT, base | dev)
    elif _read_json(DEV_OUTPUT)["fit_lock_sha256_lf"] != locked_hash:
        raise ValueError("an incompatible development audit already exists")
    if release.RESULT.exists() != release.SCORES.exists():
        raise ValueError("the official unseen score and report pair is incomplete")
    if release.RESULT.exists() and not HELD_OUTPUT.exists():
        held = _verify_held(config, rows, locked_hash, chart, prefix, downstreams, mixture)
        _write_new(HELD_OUTPUT, base | held)
    elif not release.RESULT.exists():
        print("The official unseen score archive is pending. Cached unseen data were not read.", flush=True)


if __name__ == "__main__":
    main()
