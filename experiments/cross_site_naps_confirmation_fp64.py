import json
import os

import numpy as np
import torch

from experiments import cross_site_naps_confirmation as registered
from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_fit as study
from experiments import cross_site_naps_precision as precision
from experiments import cross_site_naps_replay as replay
from experiments import cross_site_naps_screen as screen


LOCK = study.OUTPUT / "confirmation_fp64_lock.json"
RESULT = study.OUTPUT / "confirmation_fp64.json"
LOSSES = study.OUTPUT / "confirmation_fp64_log_densities.npz"
PENDING = LOSSES.with_suffix(".npz.part")
REPLAY = study.OUTPUT / "confirmation_fp64_replay.json"
CLAIM = study.ROOT / "tmp" / "cross_site_naps_confirmation_fp64" / "attempt.json"
PROTOCOL = study.ROOT / "research/cross_site_naps_confirmation_fp64.md"
SOURCE_PATHS = ("experiments/cross_site_naps_precision.py", "experiments/cross_site_naps_confirmation_fp64.py")


def design():
    prereg = registered.design()
    return prereg | {"schema": "cross_site_naps_confirmation_v2_fp64", "training_dtype": "float32",
                     "evaluation_dtype": "float64", "evaluation_spline_backend": "plain PyTorch reference",
                     "failed_fp32_development_sha256": registered.sha(registered.FAILED_DEV_AUDIT.read_bytes()),
                     "fp64_development_sha256": registered.sha(precision.AUDIT.read_bytes())}


def assert_original_failed_without_release():
    if any(path.exists() for path in (registered.LOCK, registered.DEV_AUDIT, registered.CLAIM, registered.RESULT,
                                      registered.LOSSES, registered.PENDING)):
        raise ValueError("a successful original CPU gate, original lock or original prospective attempt is present")
    if not json.loads(registered.FAILED_DEV_AUDIT.read_bytes())["failure_count"]:
        raise ValueError("missing original NAPS FP32 development failure evidence")


def required_paths(commit):
    paths = registered.required_paths(commit)
    if not set(SOURCE_PATHS) <= paths["sources"]:
        raise ValueError("both NAPS FP64 source modules must be in the fitted source commit")
    receipts = {registered.relative(path) for path in (precision.AUDIT, registered.FAILED_DEV_AUDIT, PROTOCOL)}
    paths["receipts"] = (paths["receipts"] - {registered.relative(registered.DEV_AUDIT)}) | receipts
    return paths


def checkpoint_receipts():
    checked = registered.checked_archive()
    audit = json.loads(precision.AUDIT.read_bytes())
    by_length = audit["cases"]
    calibration = study.OUTPUT / "calibration.pt"
    calibration_sha = registered.sha(calibration.read_bytes())
    if (audit["failure_count"] != 0 or audit["failures"] or audit["prospective_values_decoded"]
            or audit["precision_implementation_sha256"] != registered.sha(precision.SCORER_PATH.read_bytes())
            or audit["failed_fp32_audit_sha256"] != registered.sha(registered.FAILED_DEV_AUDIT.read_bytes())
            or set(by_length) != set(map(str, screen.LENGTHS))):
        raise ValueError("the full FP64 CPU audit is incomplete, differs from the scorer or failed")
    checkpoints = {}
    for length, rows in checked.items():
        current = by_length[str(length)]
        if set(current) != {row["local_checkpoint"] for row in rows}:
            raise ValueError(f"N{length} FP64 audit does not contain every checkpoint")
        for row in rows:
            name, arm = row["local_checkpoint"], row["name"]
            path = study.OUTPUT / name
            binary_sha = registered.sha(path.read_bytes())
            evidence = current[name]
            if (not 0 <= evidence["physical_score_gap"] < registered.DEV_SCORE_TOLERANCE or not evidence["closure_pass"]
                    or evidence["checkpoint_sha256"] != binary_sha or evidence["calibration_sha256"] != calibration_sha
                    or evidence["score_samples"] != len(row["validation"]["window_losses"])):
                raise ValueError(f"N{length} FP64 comparison did not audit the same full development archive: {name}")
            replay.audit_numerics({key: evidence[key] for key in ("physical_relative", "latent_absolute", "calibrated_absolute",
                                                                   "physical_logdet", "latent_logdet", "closure_pass")}, name)
            if length == screen.LENGTHS[0]:
                state = registered.load_state(path, binary_sha)
                if not state or not all(value.isfinite().all() for value in state.values()):
                    raise ValueError(f"invalid NAPS fitted checkpoint: {name}")
                study.build(arm).load_state_dict(state)
            checkpoints[registered.relative(path)] = binary_sha
    registered.calibration_matches(calibration_sha)
    return {"calibrations": {registered.relative(calibration): calibration_sha}, "checkpoints": dict(sorted(checkpoints.items()))}


def freeze():
    if any(path.exists() for path in (LOCK, CLAIM, RESULT, LOSSES, PENDING, REPLAY)):
        raise FileExistsError("a NAPS FP64 lock, attempt or result already exists")
    assert_original_failed_without_release()
    torch.set_num_threads(2)
    binary = checkpoint_receipts()
    fitted_commit = registered.git(("rev-parse", "HEAD")).decode("ascii").strip()
    paths = required_paths(fitted_commit)
    text = {kind: registered.text_hashes_from_git(fitted_commit, paths[kind]) for kind in ("sources", "receipts")}
    for kind, values in (text | binary).items():
        if set(values) != paths[kind]:
            raise ValueError(f"NAPS FP64 fitted evidence differs in {kind} coverage")
        registered.require_worktree(values, text=kind in text)
    with LOCK.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(design() | {"source_commit": fitted_commit, **text, **binary}, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    print(LOCK, flush=True)


def verify_lock():
    assert_original_failed_without_release()
    relative = registered.relative(LOCK)
    archived = registered.git(("show", f"HEAD:{relative}"))
    if registered.normalized(archived) != registered.normalized(LOCK.read_bytes()):
        raise ValueError("the local NAPS FP64 lock differs from the committed lock")
    body = json.loads(archived)
    if any(body.get(key) != expected for key, expected in design().items()):
        raise ValueError("the committed NAPS FP64 lock changes the prospective design")
    commit = registered.git(("log", "-1", "--format=%H", "--", relative)).decode("ascii").strip()
    source = body["source_commit"]
    if source == commit:
        raise ValueError("the NAPS FP64 fitted source must predate the committed evaluation lock")
    registered.git(("merge-base", "--is-ancestor", source, commit))
    for kind, expected in required_paths(source).items():
        values = body.get(kind)
        text = kind in ("sources", "receipts")
        if not isinstance(values, dict) or set(values) != expected:
            raise ValueError(f"the NAPS FP64 lock lacks the registered {kind}")
        if text and values != registered.text_hashes_from_git(source, expected):
            raise ValueError(f"the NAPS FP64 locked {kind} differ from their fitted Git blobs")
        registered.require_worktree(values, text)
    return body | {"lock_commit": commit, "lock_sha256": registered.sha(registered.normalized(archived))}


def _release_2024(locked):
    if verify_lock() != locked:
        raise ValueError("the NAPS FP64 lock changed before prospective decoding")
    manifest, receipt_sha = data.receipt()
    if receipt_sha != locked["eligibility_sha256"]:
        raise ValueError("the NAPS FP64 parser requires the matching mask receipt")
    CLAIM.parent.mkdir(parents=True, exist_ok=True)
    with CLAIM.open("x", encoding="utf-8") as file:
        file.write(json.dumps({key: locked[key] for key in ("source_commit", "lock_commit", "lock_sha256")}) + "\n")
        file.flush()
        os.fsync(file.fileno())
    year = locked["prospective_year"]
    available = manifest["all_four_channel_eligible_site_years"][str(year)]
    stations = {site for cell in data.FUTURE_CELLS for _, sites in manifest["cells"][cell] for site in sites}
    annual = {year: data._selected_values(year, sorted(stations & set(available)), manifest)}
    cohorts = {length: {cell: data.assemble_cell(annual, manifest["cells"][cell], manifest, length)
                        for cell in data.FUTURE_CELLS} for length in screen.LENGTHS}
    for length, cells in cohorts.items():
        for cell, cohort in cells.items():
            if len(cohort["windows"]) != manifest["complete_window_counts"][cell][str(length)]:
                raise ValueError(f"{cell} N{length}: the NAPS FP64 release window total changed")
    return cohorts, manifest


@torch.no_grad()
def evaluate(cohort, cell, length, chart, prior, device, checkpoint_hashes, manifest):
    raw = data.jitter(cohort["windows"], data.EVALUATION_JITTER[cell])
    selected = registered.spaced_windows(cohort)
    meta = {"start": cohort["start"].astype(str).tolist(), "station": cohort["station"].tolist(),
            "months": cohort["months"].tolist(), "closure_positions": selected.tolist(),
            "jitter_seed": data.EVALUATION_JITTER[cell], "raw_sha256_le_f64": registered.array_sha(cohort["windows"].numpy()),
            "jittered_sha256_le_f64": registered.array_sha(raw.numpy())}
    arrays, summaries, closures = {}, {}, {}
    for budget in study.BUDGETS:
        by_arm = {}
        for name in study.MODELS:
            arm = []
            for seed in study.SEEDS:
                path = study.OUTPUT / registered.checkpoint_name(budget, name, seed)
                scorer = precision.PhysicalScoreFP64(path, name, chart, prior, device, checkpoint_hashes[registered.relative(path)])
                physical = torch.cat([scorer.score(chunk) for chunk in raw.split(study.architecture.BATCH)]).numpy()
                if physical.shape != (len(raw),) or not np.isfinite(physical).all():
                    raise FloatingPointError((cell, length, name, seed))
                key = registered.score_key(length, cell, budget, name, seed)
                arrays[key] = physical
                closures[key] = scorer.measured_closure(raw[selected])
                arm.append(-physical / (length * study.FEATURES))
            by_arm[name] = np.stack(arm)
        summaries[budget] = study.architecture.compare_cell(by_arm, cohort)
        summaries[budget]["province_sensitivity"] = registered.province_sensitivity(by_arm, cohort["station"], manifest)
    return {"metadata": meta, "summaries": summaries, "closures": closures,
            "log_density_hashes": {key: registered.array_sha(value) for key, value in arrays.items()}}, arrays


def confirm():
    if any(path.exists() for path in (RESULT, LOSSES, PENDING, CLAIM)):
        raise FileExistsError("the NAPS FP64 prospective attempt has already started or completed")
    locked = verify_lock()
    if not torch.cuda.is_available():
        raise RuntimeError("the registered NAPS FP64 prospective evaluation requires CUDA")
    config = json.loads((study.OUTPUT / "config.json").read_bytes())
    if (str(torch.__version__), torch.version.cuda, torch.cuda.get_device_name()) != (config["torch"], config["cuda"], config["gpu"]):
        raise ValueError("the NAPS FP64 evaluation hardware/software differ from the fitted registration")
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    calibration = study.OUTPUT / "calibration.pt"
    chart, prior = study.restore_calibration(registered.load_state(calibration, locked["calibrations"][registered.relative(calibration)]))
    device = "cuda"
    prior = prior.to(device=device, dtype=torch.float64)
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
        raise ValueError("the NAPS FP64 lock changed during prospective evaluation")
    PENDING.replace(LOSSES)
    study.write(RESULT, {"design": design(), "provenance": locked, "cuda": torch.version.cuda, "torch": str(torch.__version__),
                         "gpu": torch.cuda.get_device_name(), "log_density_archive": registered.relative(LOSSES),
                         "log_density_archive_sha256": registered.sha(LOSSES.read_bytes()), "lengths": results,
                         "decision": registered.decide(results, manifest)})
    print(RESULT, flush=True)


def replay_archive():
    lock = verify_lock()
    manifest, receipt_sha = data.receipt()
    encoded = RESULT.read_bytes()
    body = json.loads(encoded)
    if receipt_sha != lock["eligibility_sha256"] or body["log_density_archive"] != registered.relative(LOSSES):
        raise ValueError("NAPS FP64 replay received the wrong mask receipt or score path")
    result = replay.replay(body, LOSSES.read_bytes(), lock, manifest, design())
    study.write(REPLAY, result | {"confirmation_json_sha256": registered.sha(encoded)})
    print(REPLAY, flush=True)
