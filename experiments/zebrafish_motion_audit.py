import csv
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.zebrafish_physical_replay import CholeskyReplay, RawVelocityReplay, compare_directions, physical_losses
from experiments.zebrafish_trial_statistics import TrialDesign, ordered_keys, score_order_hash


ROOT = Path(__file__).resolve().parents[1]
SCORE_ATOL = 3e-10
BOOTSTRAP_SEED = 94111
BOOTSTRAP_DRAWS = 10000
JITTER_HALF_WIDTH_M_S = 0.0015
JITTER_SEEDS = {"train": 75061, "development": 75073, "held": 75083}
DEVELOPMENT_AUDIT = fit.OUTPUT / "independent_zebrafish_development_audit.json"
HELD_AUDIT = fit.OUTPUT / "independent_zebrafish_held_audit.json"


def _file_sha256(path, canonical_lf=False):
    blob = Path(path).read_bytes()
    return hashlib.sha256(blob.replace(b"\r\n", b"\n") if canonical_lf else blob).hexdigest()


def _read(path):
    return json.loads(Path(path).read_bytes())


def _array_hash(array):
    canonical = np.ascontiguousarray(array, dtype="<f8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _velocity_jitter(raw, split):
    original = torch.from_numpy(raw).double()
    rng = torch.Generator(device="cpu").manual_seed(JITTER_SEEDS[split])
    unit = torch.rand(original.shape, dtype=torch.float64, generator=rng)
    return original + ((2 * unit - 1) * JITTER_HALF_WIDTH_M_S)


def _locked_source_metadata():
    manifest = data.load_manifest()
    archive = data.CACHE / data.ARCHIVE_NAME
    expected_hash = manifest["source"]["sha256"]
    if not archive.is_file() or _file_sha256(archive) != expected_hash:
        raise ValueError("the independently audited physical source requires the exact cached published archive")
    trials = {}
    strata = {}
    counts = dict.fromkeys(("train", "development", "held"), 0)
    for row in manifest["trials"]:
        name = row["trial_id"]
        if name in trials or name != row["inner_member"]:
            raise ValueError("the dataset manifest contains a duplicate or modified canonical trial identifier")
        key = row["group_size"], row["illumination"]
        digest = hashlib.sha256(name.encode("ascii")).hexdigest()
        if digest != row["assignment_sha256"]:
            raise ValueError(f"unmatched registered split digest for {name}")
        strata.setdefault(key, []).append((digest, name))
        trials[name] = row
        counts[row["split"]] += 1
    if len(strata) != 6 or counts != manifest["allocation"]["counts"] or len(trials) != 58:
        raise ValueError("the frozen physical split has missing trials or cells")
    for rows in strata.values():
        for rank, (_, name) in enumerate(sorted(rows)):
            expected = "train" if rank < 5 else "development" if rank < 7 else "held"
            if trials[name]["split"] != expected or trials[name]["assignment_rank"] != rank:
                raise ValueError(f"the registered split does not follow its prospective SHA rule for {name}")
    return manifest, trials, archive


def _direct_velocity_check(archive, trials, keys, raw):
    checked = []
    selected = {i for i in np.linspace(0, len(keys) - 1, num=6, dtype=int)}
    with ZipFile(archive) as outer:
        for index in sorted(selected):
            trial_name, first, fish = keys[index]
            row = trials[trial_name]
            with ZipFile(io.BytesIO(outer.read(row["outer_member"]))) as inner:
                with inner.open(row["inner_member"]) as binary:
                    csv_rows = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8-sig"), delimiter=";")
                    requested = set(range(first, first + 49, 3))
                    sampled = [(float(value["Time"]), float(value[f"X_Arena0_Ind{fish}"]), float(value[f"Y_Arena0_Ind{fish}"]))
                               for value in csv_rows if int(value["Frame"]) in requested]
            if len(sampled) != 17:
                raise ValueError(f"missing sampled source rows for registered case {keys[index]}")
            array = np.asarray(sampled, dtype=np.float64)
            distance_px = array[1:, 1:] - array[:-1, 1:]
            velocity = (distance_px / 34.13) / 100 / 0.1
            errors = np.abs(velocity - raw[index])
            if np.max(errors) >= 1e-12:
                raise FloatingPointError((keys[index], float(np.max(errors))))
            checked.append({"trial": trial_name, "start_frame": first, "fish": fish,
                            "max_velocity_error_m_s": float(np.max(errors)),
                            "max_observed_three_frame_interval_error_s": float(np.max(np.abs(np.diff(array[:, 0]) - .1)))})
    return checked


def _load_cases(split, trials, archive, lock_path=None):
    if split == "held" and lock_path is None:
        raise PermissionError("cached held replay requires the committed prospective fit lock")
    cohort = data.load_split(split, lock_path=lock_path)
    keys = ordered_keys(cohort.trial_ids, cohort.start_frames, cohort.fish_indices)
    definitions = {name: (row["group_size"], row["illumination"]) for name, row in trials.items() if row["split"] == split}
    if set(cohort.trial_ids) != set(definitions) or set(cohort.quality) != set(definitions):
        raise ValueError(f"trial coverage differs from the frozen {split} assignment")
    if len(keys) != len(cohort.velocities) or cohort.velocities.shape[1:] != (16, 2):
        raise ValueError("the scorer needs exactly 16 Cartesian velocities per registered window")
    trial_coverage = {}
    for trial, (size, light) in definitions.items():
        indices = cohort.trial_ids == trial
        if not (np.all(cohort.group_sizes[indices] == size) and np.all(cohort.illuminations[indices] == light)):
            raise ValueError(f"unmatched group or illumination metadata for {trial}")
        fish, starts = cohort.fish_indices[indices], cohort.start_frames[indices]
        if fish.min() < 0 or fish.max() >= size or np.any(np.diff(np.unique(starts)) < 49):
            raise ValueError(f"invalid fish indices or overlapping displacement windows for {trial}")
        expected = cohort.quality[trial]["accepted_windows_per_fish"]
        observed = np.bincount(fish, minlength=size).tolist()
        if observed != expected:
            raise ValueError(f"the count ledger differs from accepted complete windows in {trial}")
        trial_coverage[trial] = observed
    raw = cohort.velocities
    jittered = _velocity_jitter(raw, split)
    design = TrialDesign(cohort.trial_ids, definitions, BOOTSTRAP_SEED, BOOTSTRAP_DRAWS)
    if len(design.strata) != 6:
        raise ValueError("the preregistered equal-stratum target needs all six design cells")
    receipt = {"trial_design": design.metadata(), "per_fish_trial_window_counts": trial_coverage,
               "ordered_case_key_sha256": score_order_hash(keys), "raw_velocity_sha256_le_f64": _array_hash(raw),
               "jittered_velocity_sha256_le_f64": _array_hash(jittered.numpy()),
               "direct_pixel_to_velocity_replays": _direct_velocity_check(archive, trials, keys, raw)}
    return cohort, jittered, design, receipt


def _calibration(bundle, training=None, training_design=None):
    result = CholeskyReplay(bundle["center"], bundle["coloring"])
    size = len(result.mean)
    eye = torch.eye(size, dtype=torch.float64)
    expected_analysis = torch.linalg.solve_triangular(result.factor, eye, upper=False)
    observed_analysis = bundle["analysis"].double()
    error = float((expected_analysis - observed_analysis).abs().amax())
    ld_error = float((result.logdet - bundle["score_logdet"]).abs())
    if max(error, ld_error) >= 1e-9:
        raise FloatingPointError(("stored analysis and score logdet disagree with the coloring factor", error, ld_error))
    audit = {"independent_analysis_max_abs_error": error, "raw_chart_logdet_error": ld_error,
             "raw_chart_logdet": float(result.logdet), "training_rms_speed_m_s": bundle["rms_m_s"]}
    if training is not None:
        total = len(training_design.strata)
        mass = np.zeros(len(training_design.trial_ids), dtype=np.float64)
        for trials in training_design.strata.values():
            mass[trials] = 1 / (total * len(trials))
        weight = torch.from_numpy(mass[training_design.rows] / training_design.windows_per_trial[training_design.rows])
        flat = training.flatten(-2)
        mean = (weight[:, None] * flat).sum(dim=0)
        centered = flat - mean
        cov = centered.mT @ (weight[:, None] * centered)
        variance = cov.diagonal()
        stabilized = .95 * cov + .05 * torch.diag(variance) + 1e-4 * variance.mean() * eye
        rms = float(((training.square().sum(-1).mean(-1) * weight).sum()).sqrt())
        mean_error = float((mean - result.mean).abs().amax())
        cov_error = float((stabilized - result.factor @ result.factor.mT).abs().amax())
        rms_error = abs(rms - bundle["rms_m_s"])
        if max(mean_error, cov_error, rms_error) >= 1e-10:
            raise FloatingPointError(("frozen Cholesky or scalar RMS disagrees with balanced train windows",
                                      mean_error, cov_error, rms_error))
        audit.update({"recomputed_train_center_max_abs_error": mean_error, "recomputed_train_covariance_max_abs_error": cov_error,
                      "recomputed_train_rms_error": rms_error})
        draw_index = torch.multinomial(weight, min(20000, len(weight)), replacement=True,
                                       generator=torch.Generator(device="cpu").manual_seed(94123))
        norms = result.forward(training[draw_index])[0].square().sum(dim=(-2, -1))
        components = 12
        scale = torch.quantile(norms / size, (torch.arange(components, dtype=torch.float64) + .5) / components).clamp_min(1e-5)
        mixing = torch.full((components,), 1 / components, dtype=torch.float64)
        for _ in range(100):
            densities = mixing.log() - .5 * size * scale.log() - .5 * norms[:, None] / scale
            posterior = densities.softmax(dim=-1)
            mass = posterior.sum(dim=0).clamp_min(1e-10)
            mixing = mass / mass.sum()
            scale = ((norms[:, None] * posterior).sum(dim=0) / (size * mass)).clamp_min(1e-5)
        given = bundle["mixture"]
        log_weight_error = float((mixing.log() - given["log_weights"]).abs().amax())
        variance_error = float((scale - given["variances"]).abs().amax())
        if max(log_weight_error, variance_error) >= 1e-8:
            raise FloatingPointError(("train-only balanced radial mixture did not reproduce", log_weight_error, variance_error))
        audit.update({"recomputed_train_mixture_logweight_max_abs_error": log_weight_error,
                      "recomputed_train_mixture_variance_max_abs_error": variance_error})
    return result, audit


def _validate_config(config):
    source = hashlib.sha256()
    for path in config["fit_python_paths"]:
        source.update(path.encode() + b"\0" + bytes.fromhex(_file_sha256(ROOT / path, canonical_lf=True)))
    hashes = {"manifest_sha256": _file_sha256(data.MANIFEST), "fit_python_sha256": source.hexdigest(),
              "protocol_sha256": _file_sha256(fit.PROTOCOL), "calibration_sha256": _file_sha256(fit.OUTPUT / "calibration.pt")}
    if any(config[key] != checksum for key, checksum in hashes.items()):
        raise ValueError("the motion fit does not match the registered source, manifest or calibration")
    if config["jitter_seeds"] != JITTER_SEEDS or config["jitter_width_m_s"] != JITTER_HALF_WIDTH_M_S:
        raise ValueError("the registered jitter has changed")
    if config["tokens"] != 16 or config["joint_dimension"] != 32:
        raise ValueError("the m/s likelihood must have exactly 16 Cartesian velocities")


def _verify_lock(config, rows, baseline):
    path = fit.OUTPUT / "lock.json"
    local = path.read_bytes().replace(b"\r\n", b"\n")
    reference = subprocess.check_output(("git", "-C", str(ROOT), "show", "HEAD:" + path.relative_to(ROOT).as_posix()))
    if local != reference:
        raise ValueError("independent held replay requires the exact committed lock")
    lock = _read(path)
    mapping = {(row["budget"], row["name"], row["seed"]): row for row in rows}
    if set(mapping) != fit.expected_keys() or len(mapping) != len(rows):
        raise ValueError("duplicated, missing or unexpected fit keys")
    keys = {"/".join(map(str, key)): row["local_checkpoint"] for key, row in mapping.items()}
    checkpoints = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
    checkpoints.update({f"common_{seed}.pt": baseline[str(seed)]["checkpoint_sha256"] for seed in fit.SEEDS})
    if lock["settings"] != config or lock["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError("the pre-held fit lock does not bind this dataset/configuration")
    if lock["updates_name_seed"] != keys or lock["checkpoints"] != checkpoints:
        raise ValueError("the pre-held fit lock does not bind every correction/common checkpoint")
    if lock["recorded_source_sha256_lf"] != _file_sha256(fit.OUTPUT / "runs.jsonl", canonical_lf=True):
        raise ValueError("the fit ledger bytes changed after its receipt")
    if any(_file_sha256(fit.OUTPUT / filename) != sha256 for filename, sha256 in checkpoints.items()):
        raise ValueError("a frozen correction or common checkpoint changed")
    return hashlib.sha256(local).hexdigest()


def _weights(module, path, checksum):
    if path.resolve().parent != fit.OUTPUT.resolve() or _file_sha256(path) != checksum:
        raise ValueError(f"unmatched original model bytes: {path.name}")
    dictionary = torch.load(path, map_location="cpu", weights_only=True)
    module.load_state_dict(dictionary)
    return dictionary


def _common(baseline):
    output = {}
    for seed in fit.SEEDS:
        filename = f"common_{seed}.pt"
        module = fit.common_flow().double().eval().requires_grad_(False)
        _weights(module, fit.OUTPUT / filename, baseline[str(seed)]["checkpoint_sha256"])
        output[seed] = module
    return output


def _make_replay(name, seed, chart, common, bundle, row=None):
    correction = None
    saved = None
    if row is not None:
        correction = fit.make_correction(name).double().eval().requires_grad_(False)
        saved = _weights(correction, fit.OUTPUT / row["local_checkpoint"], row["checkpoint_sha256"])
    before = name.startswith("pre_")
    replay = RawVelocityReplay(chart, common, correction, bundle["rms_m_s"], before)
    production, prior = fit.build(name, seed, bundle, exact=True)
    if saved is not None:
        production.correction.load_state_dict(saved)
    if production.before != before or production.scale != bundle["rms_m_s"]:
        raise ValueError("the scoring placement differs from its fixed treatment assignment")
    for key, expected in common.state_dict().items():
        torch.testing.assert_close(production.common.state_dict()[key], expected, atol=0, rtol=0)
    for key, expected in bundle["mixture"].items():
        torch.testing.assert_close(prior.state_dict()[key], expected, atol=0, rtol=0)
    for key, actual in production.chart.state_dict().items():
        torch.testing.assert_close(actual, bundle[key], atol=0, rtol=0)
    return replay, production


def _score_and_match(replay, production, physical, mixture, archived, documented_mean):
    retrieved = physical_losses(replay, physical, mixture)
    expected = np.asarray(archived, dtype=np.float64)
    if expected.shape != retrieved.shape or not np.isfinite(expected).all():
        raise ValueError("the archive lacks one finite raw per-vector loss per registered window")
    per_window = float(np.max(np.abs(retrieved - expected)))
    mean_gap = float(abs(retrieved.mean() - documented_mean))
    if max(per_window, mean_gap) >= SCORE_ATOL:
        raise FloatingPointError((per_window, mean_gap))
    directions = compare_directions(replay, production, physical[:32], mixture)
    return {"largest_per_vector_nll_error": per_window, "score_mean_error": mean_gap, "directions": directions}


def _replay_development(config, rows, baseline, trials, archive, chart, common, bundle):
    observed, physical, _, coverage = _load_cases("development", trials, archive)
    if len(physical) != config["development_windows"]:
        raise ValueError("independent development window count differs from the frozen fit")
    audit = _read(fit.OUTPUT / "development_data_audit.json")
    if observed.quality != audit["development"]:
        raise ValueError("the independent development eligibility receipt changed")
    mixture = bundle["mixture"]
    results = {}
    for seed in fit.SEEDS:
        replay, production = _make_replay("frozen", seed, chart, common[seed], bundle)
        expected = baseline[str(seed)]["validation"]
        results[f"frozen/{seed}"] = _score_and_match(replay, production, physical, mixture, expected["window_losses"],
                                                       expected["mean_nll_nats_per_vector"])
    for row in rows:
        name, seed = row["name"], row["seed"]
        expected = row["validation"]
        replay, production = _make_replay(name, seed, chart, common[seed], bundle, row)
        results[row["local_checkpoint"]] = _score_and_match(replay, production, physical, mixture, expected["window_losses"],
                                                              expected["mean_nll_nats_per_vector"])
        print(row["local_checkpoint"], results[row["local_checkpoint"]]["largest_per_vector_nll_error"], flush=True)
    return {"baseline_and_checkpoint_count": len(results), "coverage": coverage,
            "max_nll_error": max(run["largest_per_vector_nll_error"] for run in results.values()),
            "fits_and_frozen_models": results}


def _stat_error(reproduced, observed):
    if isinstance(observed, dict):
        if not isinstance(reproduced, dict) or set(observed) != set(reproduced):
            raise ValueError("the trial statistic labels do not match the preregistered archive")
        return max((_stat_error(reproduced[key], value) for key, value in observed.items()), default=0.0)
    if isinstance(observed, list):
        return float(np.max(np.abs(np.asarray(reproduced) - observed)))
    return abs(float(reproduced) - float(observed))


def _arm_and_pair_error(archive, design, expected, arm_names, registered_pairs):
    error = {}
    for budget in fit.BUDGETS:
        branch = expected[budget]
        arms = {name: archive[f"{budget}__{name}"] for name in arm_names}
        if set(arms) != set(branch["nll"]):
            raise ValueError("the archive is missing a preregistered matched arm")
        for arm, scores in arms.items():
            actual = design.arm(scores)
            cells = {}
            for name, pair in zip(design.trial_ids, design.stratum_by_trial, strict=True):
                cells.setdefault(f"{pair[0]}/{pair[1]}", []).append(actual["by_trial"][name])
            actual_record = {"equal_strata_mean": actual["equal_stratum_mean"], "trial_weighted_mean": actual["trial_mean"],
                             "by_stratum": {key: float(np.mean(cell)) for key, cell in cells.items()}}
            error[f"{budget}/{arm}"] = _stat_error(actual_record, branch["nll"][arm])
        if set(branch["paired"]) != registered_pairs:
            raise ValueError("the archived contrast set differs from the frozen design")
        for label, recorded in branch["paired"].items():
            first, second = label.split("_minus_", maxsplit=1)
            actual = design.contrast(arms[first], arms[second])
            actual_record = {
                "candidate_minus_reference": actual["equal_stratum_mean"],
                "trial_weighted_mean": actual["trial_mean"],
                "two_sided_95": actual["equal_stratum_two_sided_95"],
                "one_sided_95_upper": actual["equal_stratum_one_sided_95_upper"],
                "by_stratum": actual["by_stratum"],
                "by_trial": actual["by_trial"],
                "leave_one_trial_out": actual["leave_one_trial_out"],
            }
            error[f"{budget}/{label}"] = _stat_error(actual_record, recorded)
    maximum = max(error.values())
    if maximum >= 1e-10:
        raise FloatingPointError(("stratified whole-trial confidence interval or effect differs", maximum))
    return maximum, error


def _replay_paired(archive, design, report):
    if release.SEED != BOOTSTRAP_SEED or release.DRAWS != BOOTSTRAP_DRAWS:
        raise ValueError("the stratified bootstrap changed its registered random stream")
    expected = report["adjudication"]
    metadata = design.metadata()
    if expected["trials"] != metadata["trials"] or expected["trial_window_counts"] != metadata["windows_per_trial"]:
        raise ValueError("the score archive has changed the whole-trial counts")
    if expected["by_cell_trial_counts"] != metadata["strata"]:
        raise ValueError("the archived estimator uses different stratum trial counts")
    arms = (*fit.NAMES, "frozen")
    registered_pairs = {f"pre_phase_minus_{arm}" for arm in arms if arm != "pre_phase"}
    registered_pairs |= {"post_phase_minus_frozen", "post_temporal_minus_post_dense_spline"}
    maximum, error = _arm_and_pair_error(archive, design, expected, arms, registered_pairs)
    primary = ("pre_phase_minus_post_phase", "pre_phase_minus_pre_affine")
    upper = {key: expected["updates"]["paired"][key]["one_sided_95_upper"] for key in primary}
    decision = all(value < 0 for value in upper.values())
    if tuple(release.PRIMARY) != primary or decision != expected["pre_phase_joint_advantage"]:
        raise ValueError("the 600-update pair of primary contrasts differs")
    return {"largest_trial_statistic_discrepancy": maximum, "pre_phase_joint_advantage": decision,
            "preregistered_one_sided_95_upper_bounds": upper, "arm_and_contrast_replay_errors": error}


def _replay_held(locked_hash, config, rows, trials, archive_path, chart, common, bundle):
    report = _read(release.RESULT)
    if report["fit_lock_sha256"] != locked_hash or report["score_archive_sha256"] != _file_sha256(release.SCORES):
        raise ValueError("the official held scores do not bind the frozen trial checkpoint lock")
    path = Path(release.__file__)
    committed = _read(fit.OUTPUT / "lock.json")["source_commit"]
    fixed_source = subprocess.check_output(("git", "-C", str(ROOT), "show", committed + ":" + path.relative_to(ROOT).as_posix()))
    digest = hashlib.sha256(fixed_source).hexdigest()
    if report["scorer_sha256_lf"] != digest or _file_sha256(path, canonical_lf=True) != digest:
        raise ValueError("the official held release scorer does not match the frozen source")
    if report["seed_order"] != list(fit.SEEDS) or report["data"]["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError("mismatched held manifest or seed identities")
    held, physical, design, data_receipt = _load_cases("held", trials, archive_path, lock_path=fit.OUTPUT / "lock.json")
    if held.quality != report["data"]["trial_quality"] or len(physical) != report["windows"]:
        raise ValueError("held trial quality or count differs")
    if report["data"]["archive"] != _read(data.MANIFEST)["source"]:
        raise ValueError("the held records differ from the original dataset manifest")
    for quantity in ("raw", "jittered"):
        field = f"{quantity}_velocity_sha256_le_f64"
        if data_receipt[field] != report[field]:
            raise ValueError(f"{quantity} physical velocities disagree with the official archived bytes")
    key_arrays = {"trial": held.trial_ids, "fish": held.fish_indices, "start_frame": held.start_frames,
                  "illumination": held.illuminations, "group_size": held.group_sizes}
    output = {}
    mixture = bundle["mixture"]
    with np.load(release.SCORES) as scores:
        for name, array in key_arrays.items():
            if not np.array_equal(array, scores[name]):
                raise ValueError(f"unmatched held window-order key {name}")
        ordered_keys(scores["trial"], scores["start_frame"], scores["fish"])
        for seed_index, seed in enumerate(fit.SEEDS):
            replay, production = _make_replay("frozen", seed, chart, common[seed], bundle)
            observed = physical_losses(replay, physical, mixture)
            for budget in fit.BUDGETS:
                label = f"{budget}/frozen/{seed}"
                expected = report["checkpoint_audits"][label]["mean_nll_nats_per_vector"]
                per = float(np.max(np.abs(observed - scores[f"{budget}__frozen"][seed_index])))
                mean = float(abs(observed.mean() - expected))
                if max(per, mean) >= SCORE_ATOL:
                    raise FloatingPointError((label, per, mean))
                output[label] = {"largest_per_vector_nll_error": per, "score_mean_error": mean}
            directions = compare_directions(replay, production, physical[:32], mixture)
            output[f"updates/frozen/{seed}"]["directions"] = directions
        for row in rows:
            budget, arm, seed = row["budget"], row["name"], row["seed"]
            label = f"{budget}/{arm}/{seed}"
            replay, production = _make_replay(arm, seed, chart, common[seed], bundle, row)
            expected = report["checkpoint_audits"][label]["mean_nll_nats_per_vector"]
            output[label] = _score_and_match(replay, production, physical, mixture,
                                             scores[f"{budget}__{arm}"][list(fit.SEEDS).index(seed)], expected)
            print(label, output[label]["largest_per_vector_nll_error"], flush=True)
        paired = _replay_paired(scores, design, report)
    return {"device": "cpu", "fit_lock_sha256_lf": locked_hash, "score_archive_sha256": report["score_archive_sha256"],
            "fits_and_frozen_scores": len(output), "data": data_receipt, "trial_inference": paired,
            "largest_per_vector_nll_error": max(value["largest_per_vector_nll_error"] for value in output.values()),
            "per_checkpoint": output}


def _write_once(path, document):
    with path.open("x", encoding="utf-8") as file:
        file.write(json.dumps(document, indent=2, allow_nan=False) + "\n")
    print(path, flush=True)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    config = _read(fit.OUTPUT / "config.json")
    _validate_config(config)
    rows = fit.ledger()
    baseline = _read(fit.OUTPUT / "common_fits.json")
    locked_hash = _verify_lock(config, rows, baseline)
    manifest, trials, archive_path = _locked_source_metadata()
    bundle = torch.load(fit.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True)
    common = _common(baseline)
    if not DEVELOPMENT_AUDIT.exists():
        training, physical, design, train_receipt = _load_cases("train", trials, archive_path)
        if len(physical) != config["training_windows"] or training.quality != _read(fit.OUTPUT / "development_data_audit.json")["train"]:
            raise ValueError("training input counts or complete-case receipt changed")
        chart, calibration = _calibration(bundle, physical, design)
        result = _replay_development(config, rows, baseline, trials, archive_path, chart, common, bundle)
        _write_once(DEVELOPMENT_AUDIT, {"device": "cpu", "fit_lock_sha256_lf": locked_hash, "source": manifest["source"],
                                        "training_input": train_receipt, "weighted_train_only_calibration": calibration} | result)
    else:
        if _read(DEVELOPMENT_AUDIT)["fit_lock_sha256_lf"] != locked_hash:
            raise ValueError("an incompatible development audit already exists")
        chart, _ = _calibration(bundle)
    if release.RESULT.exists() != release.SCORES.exists():
        raise ValueError("the authoritative held archive and report are not yet both present")
    if release.RESULT.exists() and not HELD_AUDIT.exists():
        _write_once(HELD_AUDIT, _replay_held(locked_hash, config, rows, trials, archive_path, chart, common, bundle))
    elif not release.RESULT.exists():
        print("Awaiting the official held report. No held tracks were opened.", flush=True)


if __name__ == "__main__":
    main()
