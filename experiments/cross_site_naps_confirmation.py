import json
import os

import numpy as np
import torch

from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_fit as study
from experiments import cross_site_naps_screen as screen
from experiments.cross_site_prsa_confirmation import (
    PhysicalScore, array_sha, checkpoint_name, git, load_state, normalized, relative, require_worktree, score_key, sha,
    spaced_windows, text_hashes_from_git,
)


LOCK = study.OUTPUT / "confirmation_lock.json"
RESULT = study.OUTPUT / "confirmation.json"
LOSSES = study.OUTPUT / "confirmation_log_densities.npz"
PENDING = LOSSES.with_suffix(".npz.part")
DEV_AUDIT = study.OUTPUT / "physical_score_audit.json"
FAILED_DEV_AUDIT = study.OUTPUT / "physical_score_audit_failed.json"
CLAIM = study.ROOT / "tmp" / "cross_site_naps_confirmation" / "attempt.json"
DEVELOPMENT = ("config.json", "capture_audit.json", "runs.jsonl", "transfer_128.json", "summary_64.json", "summary_128.json")
SCHEMA = "cross_site_naps_confirmation_v1"
DEV_SCORE_TOLERANCE = 2e-5
RECEIPTS = (study.AUDIT, screen.OUTPUT, study.PROTOCOL, study.ROOT / "experiments/results/cross_site_naps_confirmation_checks.json",
            study.ROOT / "research/cross_site_naps_confirmation_execution.md")
REQUIRED_SOURCE = ("cross_site_naps_screen.py", "cross_site_naps_data.py", "cross_site_naps_fit.py",
                   "cross_site_naps_confirmation.py", "cross_site_naps_replay.py", "cross_site_naps_confirmation_checks.py",
                   "cross_site_prsa_confirmation.py", "cross_site_prsa_replay.py")


def expected_keys():
    return {(budget, name, seed) for budget in study.BUDGETS for name in study.MODELS for seed in study.SEEDS}


def required_paths(commit):
    entries = git(("ls-tree", "-r", "--name-only", commit, "--", "src", "experiments")).decode("utf-8").splitlines()
    sources = {path for path in entries if path.endswith(".py")}
    if not {f"experiments/{name}" for name in REQUIRED_SOURCE} <= sources:
        raise ValueError("the NAPS source and score replay must be in the fitted source commit")
    receipts = {relative(study.OUTPUT / name) for name in DEVELOPMENT} | {relative(path) for path in (*RECEIPTS, DEV_AUDIT)}
    return {"sources": sources, "receipts": receipts, "calibrations": {relative(study.OUTPUT / "calibration.pt")},
            "checkpoints": {relative(study.OUTPUT / checkpoint_name(*key)) for key in expected_keys()}}


def design():
    manifest, receipt_sha = data.receipt()
    primary = str(screen.LENGTHS[0])
    eligible = manifest["all_four_channel_eligible_site_years"]["2024"]
    if not all(screen.pass_floor(eligible[site]["windows"][primary]) for site in manifest["station_selections"]["future_unseen"]):
        raise ValueError("a registered NAPS prospective station fails the pretraining coverage floor")
    return {"schema": SCHEMA, **study.source_evidence(), "candidate": study.MODEL, "primary_controls": list(study.PRIMARY),
            "mechanism_controls": list(study.SECONDARY), "eligibility_sha256": receipt_sha,
            "source_files_2024": manifest["source_files"]["2024"], "prospective_year": 2024,
            "prospective_cells": {name: manifest["cells"][name] for name in data.FUTURE_CELLS},
            "coverage_floors": manifest["eligibility_floors"], "state_tolerance": study.JACOBIAN_STATE_TOLERANCE,
            "logdet_tolerance": study.JACOBIAN_LOGDET_TOLERANCE}


def checked_archive():
    config = json.loads((study.OUTPUT / "config.json").read_bytes())
    if any(config.get(name) != value for name, value in study.source_evidence().items()):
        raise ValueError("the completed NAPS fit configuration differs from the frozen source registration")
    if json.loads(study.AUDIT.read_bytes())["registration"] != study.source_evidence():
        raise ValueError("the NAPS preparation audit does not match the fitted source")
    receipt, _ = data.receipt()
    primary, transfer = screen.LENGTHS
    by_length = {primary: study.archive_rows(study.OUTPUT / "runs.jsonl"),
                 transfer: json.loads((study.OUTPUT / "transfer_128.json").read_bytes())}
    for length, rows in by_length.items():
        samples = sum(receipt["complete_window_counts"][cell][str(length)] for cell in study.CELLS)
        keys = {(row["budget"], row["name"], row["seed"]) for row in rows}
        if keys != expected_keys() or len(keys) != len(rows):
            raise ValueError(f"{length}: the NAPS archive must contain every unique registered fit")
        for row in rows:
            budget, arm, seed = row["budget"], row["name"], row["seed"]
            held, elapsed = row["validation"], row["training_seconds"]
            valid_budget = row["updates"] == study.architecture.UPDATES if budget == "updates" else elapsed >= study.architecture.WALL_SECONDS
            scores = np.asarray(held["window_losses"])
            if (not valid_budget or row["updates"] <= 0 or not np.isfinite(elapsed) or not np.isfinite(row["training_loss"])
                    or row["local_checkpoint"] != checkpoint_name(budget, arm, seed) or scores.shape != (samples,)
                    or not np.isfinite(scores).all() or not 0 <= held["state_closure_max"] < study.JACOBIAN_STATE_TOLERANCE
                    or not 0 <= held["logdet_closure_max"] < study.JACOBIAN_LOGDET_TOLERANCE
                    or (length == transfer and row["transfer_length"] != transfer)):
                raise ValueError(f"{length}: invalid fitted result for {budget}, {arm}, {seed}")
    capture = json.loads((study.OUTPUT / "capture_audit.json").read_bytes())
    if set(capture) != set(study.MODELS) or any(set(row) != {"loss_max", "state_max", "logdet_max"}
                                                or not all(0 <= value < 2e-4 for value in row.values())
                                                for row in capture.values()):
        raise ValueError("the five NAPS arms need finite eager/CUDA-capture parity")
    return by_length


@torch.no_grad()
def checked_closure(scorer, physical):
    errors = scorer.closure(physical)
    standardized = scorer.chart.forward(physical)[0].to(device=scorer.device, dtype=torch.float32)
    reconstructed = scorer.model(scorer.model.inverse(standardized)[0])[0]
    errors["calibrated_absolute"] = float((reconstructed - standardized).abs().max())
    errors["closure_pass"] = errors["closure_pass"] and 0 <= errors["calibrated_absolute"] < study.JACOBIAN_STATE_TOLERANCE
    return errors


@torch.no_grad()
def audit_development():
    torch.set_num_threads(2)
    archive = checked_archive()
    calibration = study.OUTPUT / "calibration.pt"
    calibration_sha = sha(calibration.read_bytes())
    saved = load_state(calibration, calibration_sha)
    chart, prior = study.restore_calibration(saved)
    prior = prior.float()
    report, failures = {}, []
    for length, rows in archive.items():
        cohorts = data.load_development(length)
        raw = torch.cat([data.jitter(cohorts[cell]["windows"], data.EVALUATION_JITTER[cell]) for cell in study.CELLS])
        selected, probes, offset = [], [], 0
        for cell in study.CELLS:
            cohort = cohorts[cell]
            selected.extend((spaced_windows(cohort, 48) + offset).tolist())
            probes.extend((spaced_windows(cohort) + offset).tolist())
            offset += len(cohort["windows"])
        report[str(length)] = {}
        for row in rows:
            name = row["local_checkpoint"]
            path = study.OUTPUT / name
            checkpoint_sha = sha(path.read_bytes())
            scorer = PhysicalScore(path, row["name"], chart, prior, "cpu", checkpoint_sha)
            observed = -scorer.score(raw[selected]).numpy() / (length * study.FEATURES)
            expected = np.asarray(row["validation"]["window_losses"])[selected]
            deviation = float(np.max(np.abs(observed - expected)))
            closure = checked_closure(scorer, raw[probes])
            report[str(length)][name] = {"physical_score_gap": deviation, "score_samples": len(selected),
                                         "closure_samples": len(probes), "checkpoint_sha256": checkpoint_sha,
                                         "calibration_sha256": calibration_sha, **closure}
            if not 0 <= deviation < DEV_SCORE_TOLERANCE or not closure["closure_pass"]:
                failures.append({"length": length, "checkpoint": name, **report[str(length)][name]})
    if failures:
        study.write(FAILED_DEV_AUDIT, {"results": report, "failure_count": len(failures), "failures": failures})
        raise FloatingPointError(f"{len(failures)} NAPS development audits exceeded tolerance; see {FAILED_DEV_AUDIT}")
    study.write(DEV_AUDIT, report)
    print(DEV_AUDIT, flush=True)


def calibration_matches(expected):
    saved = load_state(study.OUTPUT / "calibration.pt", expected)
    fresh = study.fit_calibration(data.load_development(screen.LENGTHS[0])["train"]["windows"])
    if set(saved) != set(fresh) or any(set(saved[key]) != set(fresh[key]) for key in fresh):
        raise ValueError("incorrect NAPS saved calibration structure")
    for key, fields in fresh.items():
        for name, expected in fields.items():
            if not torch.allclose(saved[key][name], expected, rtol=5e-10, atol=5e-12):
                raise ValueError(f"the saved calibration does not reproduce from training: {key}/{name}")


def freeze():
    if any(path.exists() for path in (LOCK, CLAIM, RESULT, LOSSES, PENDING)):
        raise FileExistsError("a NAPS lock, attempt or result already exists")
    torch.set_num_threads(2)
    checked_archive()
    names = {checkpoint_name(*key) for key in expected_keys()}
    audit = json.loads(DEV_AUDIT.read_bytes())
    if (set(audit) != set(map(str, screen.LENGTHS)) or any(set(cell) != names for cell in audit.values())
            or any(not 0 <= row["physical_score_gap"] < DEV_SCORE_TOLERANCE or not row["closure_pass"]
                   for cells in audit.values() for row in cells.values())):
        raise ValueError("the independent CPU development audit is missing, incomplete or outside tolerance")
    calibration = study.OUTPUT / "calibration.pt"
    calibration_sha = sha(calibration.read_bytes())
    calibration_matches(calibration_sha)
    checkpoints = {}
    for key in expected_keys():
        path = study.OUTPUT / checkpoint_name(*key)
        checkpoint_sha = sha(path.read_bytes())
        if any(cell[path.name]["checkpoint_sha256"] != checkpoint_sha or cell[path.name]["calibration_sha256"] != calibration_sha
               for cell in audit.values()):
            raise ValueError(f"NAPS development scorer audited different binary bytes for {path.name}")
        state = load_state(path, checkpoint_sha)
        if not state or not all(value.isfinite().all() for value in state.values()):
            raise ValueError(f"invalid NAPS model state {path.name}")
        study.build(key[1]).load_state_dict(state)
        checkpoints[relative(path)] = checkpoint_sha
    fitted_commit = git(("rev-parse", "HEAD")).decode("ascii").strip()
    paths = required_paths(fitted_commit)
    text = {kind: text_hashes_from_git(fitted_commit, paths[kind]) for kind in ("sources", "receipts")}
    for values in text.values():
        require_worktree(values, text=True)
    binary = {"checkpoints": dict(sorted(checkpoints.items())), "calibrations": {relative(calibration): calibration_sha}}
    for values in binary.values():
        require_worktree(values, text=False)
    with LOCK.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(design() | {"source_commit": fitted_commit, **text, **binary}, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(LOCK, flush=True)


def verify_lock():
    archived = git(("show", f"HEAD:{relative(LOCK)}"))
    if normalized(archived) != normalized(LOCK.read_bytes()):
        raise ValueError("the local NAPS lock differs from the committed lock")
    contents = json.loads(archived)
    if any(contents.get(key) != expected for key, expected in design().items()):
        raise ValueError("the committed NAPS lock changes the prospective design")
    commit = git(("log", "-1", "--format=%H", "--", relative(LOCK))).decode("ascii").strip()
    source = contents["source_commit"]
    if source == commit:
        raise ValueError("the NAPS checkpoint/source evidence must predate the committed evaluation lock")
    git(("merge-base", "--is-ancestor", source, commit))
    for kind, expected in required_paths(source).items():
        digest = contents.get(kind)
        text = kind in ("sources", "receipts")
        if not isinstance(digest, dict) or set(digest) != expected:
            raise ValueError(f"the NAPS lock lacks the registered {kind}")
        if text and digest != text_hashes_from_git(source, expected):
            raise ValueError(f"the NAPS locked {kind} differ from their fitted Git blobs")
        require_worktree(digest, text)
    return contents | {"lock_commit": commit, "lock_sha256": sha(normalized(archived))}


def _release_2024(locked):
    if verify_lock() != locked:
        raise ValueError("the NAPS lock changed before prospective decoding")
    manifest, receipt_sha = data.receipt()
    if receipt_sha != locked["eligibility_sha256"]:
        raise ValueError("the NAPS physical parser requires a matching mask receipt")
    CLAIM.parent.mkdir(parents=True, exist_ok=True)
    with CLAIM.open("x", encoding="utf-8") as file:
        file.write(json.dumps({key: locked[key] for key in ("source_commit", "lock_commit", "lock_sha256")}) + "\n")
        file.flush()
        os.fsync(file.fileno())
    year = locked["prospective_year"]
    eligible_sites = manifest["all_four_channel_eligible_site_years"][str(year)]
    registered = {site for cell in data.FUTURE_CELLS for _, sites in manifest["cells"][cell] for site in sites}
    annual = {year: data._selected_values(year, sorted(registered & set(eligible_sites)), manifest)}
    cohorts = {length: {cell: data.assemble_cell(annual, manifest["cells"][cell], manifest, length)
                        for cell in data.FUTURE_CELLS} for length in screen.LENGTHS}
    for length, cells in cohorts.items():
        for cell, cohort in cells.items():
            if len(cohort["windows"]) != manifest["complete_window_counts"][cell][str(length)]:
                raise ValueError(f"{cell} N{length}: the frozen release window total changed")
    return cohorts, manifest


def observed_coverage(metadata, manifest):
    stations, months = np.asarray(metadata["station"]), np.asarray(metadata["months"])
    expected_sites = manifest["station_selections"]["future_unseen"]
    coverage = {}
    for site in expected_sites:
        at_site = months[stations == site]
        quart = np.bincount((np.asarray([int(m[-2:]) for m in at_site], dtype=np.int64) - 1) // 3, minlength=4)
        coverage[site] = {"eligible_windows": len(at_site), "months_occupied": len(set(at_site)),
                          "windows_by_utc_quarter": quart.tolist()}
    return {"sites": coverage, "pass": set(stations) == set(expected_sites) and all(map(screen.pass_floor, coverage.values()))}


def province_sensitivity(scores, stations, manifest):
    provinces = np.asarray([manifest["selected_site_metadata"][site]["province"] for site in stations])
    return {province: {"windows": int((provinces == province).sum()), "sites": sorted(set(stations[provinces == province])),
                       "candidate_minus_controls": {arm: float((scores[study.MODEL] - reference)[:, provinces == province].mean())
                                                    for arm, reference in scores.items() if arm != study.MODEL}}
            for province in np.unique(provinces)}


@torch.no_grad()
def evaluate(cohort, cell, length, chart, prior, device, checkpoint_hashes, manifest):
    raw = data.jitter(cohort["windows"], data.EVALUATION_JITTER[cell])
    selected = spaced_windows(cohort)
    meta = {"start": cohort["start"].astype(str).tolist(), "station": cohort["station"].tolist(),
            "months": cohort["months"].tolist(), "closure_positions": selected.tolist(),
            "jitter_seed": data.EVALUATION_JITTER[cell], "raw_sha256_le_f64": array_sha(cohort["windows"].numpy()),
            "jittered_sha256_le_f64": array_sha(raw.numpy())}
    values, summaries, closures = {}, {}, {}
    for budget in study.BUDGETS:
        by_arm = {}
        for name in study.MODELS:
            arm = []
            for seed in study.SEEDS:
                path = study.OUTPUT / checkpoint_name(budget, name, seed)
                scorer = PhysicalScore(path, name, chart, prior, device, checkpoint_hashes[relative(path)])
                physical = torch.cat([scorer.score(batch) for batch in raw.split(study.architecture.BATCH)]).numpy()
                if physical.shape != (len(raw),) or not np.isfinite(physical).all():
                    raise FloatingPointError((cell, length, name, seed))
                key = score_key(length, cell, budget, name, seed)
                closures[key] = checked_closure(scorer, raw[selected])
                values[key] = physical
                arm.append(-physical / (length * study.FEATURES))
            by_arm[name] = np.stack(arm)
        summaries[budget] = study.architecture.compare_cell(by_arm, cohort)
        summaries[budget]["province_sensitivity"] = province_sensitivity(by_arm, cohort["station"], manifest)
    return {"metadata": meta, "summaries": summaries, "closures": closures,
            "log_density_hashes": {key: array_sha(value) for key, value in values.items()}}, values


def decide(results, manifest):
    primary = results[str(screen.LENGTHS[0])]["future_unseen"]
    coverage = observed_coverage(primary["metadata"], manifest)
    closures = [item["closure_pass"] for cells in results.values() for cell in cells.values() for item in cell["closures"].values()]
    valid_numerics = len(closures) == len(expected_keys()) * len(screen.LENGTHS) * len(data.FUTURE_CELLS) and all(closures)
    comparisons = {budget: {reference: primary["summaries"][budget]["comparisons"][reference]["one_sided_95_upper"] <= study.MARGIN
                            for reference in study.PRIMARY} for budget in study.BUDGETS}
    return {"coverage": coverage, "closure_pass": valid_numerics, "primary_margin_checks": comparisons,
            "passes_all_primary": coverage["pass"] and valid_numerics and all(all(row.values()) for row in comparisons.values())}


def confirm():
    if any(path.exists() for path in (RESULT, LOSSES, PENDING, CLAIM)):
        raise FileExistsError("the NAPS prospective attempt has already started or completed")
    locked = verify_lock()
    if not torch.cuda.is_available():
        raise RuntimeError("the registered NAPS prospective evaluation requires CUDA")
    config = json.loads((study.OUTPUT / "config.json").read_bytes())
    if (str(torch.__version__), torch.version.cuda, torch.cuda.get_device_name()) != (config["torch"], config["cuda"], config["gpu"]):
        raise ValueError("the NAPS evaluation hardware and software differ from the fitted registration")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    calibration = study.OUTPUT / "calibration.pt"
    chart, prior = study.restore_calibration(load_state(calibration, locked["calibrations"][relative(calibration)]))
    device = "cuda"
    prior = prior.to(device=device, dtype=torch.float32)
    cohorts, manifest = _release_2024(locked)
    results, bundled = {}, {}
    for length, cells in cohorts.items():
        results[str(length)] = {}
        for cell, cohort in cells.items():
            results[str(length)][cell], arrays = evaluate(cohort, cell, length, chart, prior, device, locked["checkpoints"], manifest)
            bundled.update(arrays)
    with PENDING.open("xb") as file:
        np.savez_compressed(file, **bundled)
    if verify_lock() != locked:
        raise ValueError("the NAPS lock changed during prospective evaluation")
    PENDING.replace(LOSSES)
    study.write(RESULT, {"design": design(), "provenance": locked, "cuda": torch.version.cuda, "torch": str(torch.__version__),
                         "gpu": torch.cuda.get_device_name(), "log_density_archive": relative(LOSSES),
                         "log_density_archive_sha256": sha(LOSSES.read_bytes()), "lengths": results,
                         "decision": decide(results, manifest)})
    print(RESULT, flush=True)
