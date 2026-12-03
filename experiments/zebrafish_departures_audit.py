import hashlib
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from experiments import zebrafish_hybrid_capacity_controls as hybrid
from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_ordered_development as ordered
from experiments.zebrafish_physical_replay import CholeskyReplay, RawVelocityReplay, compare_directions, physical_losses


REPO = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_zebrafish_departures_v1"
ARCHIVE = REPO / "tmp" / "zebrafish_departures_archive" / "record_1470446_data.zip"
PIN = "d9c5c49"
SEEDS = (4511, 4517, 4523)
RANDOM_SEED = 1470446
DRAWS = 10_000
JITTER = .00375
RATE = 15
STRIDE = 2
WINDOW = 16
RAW_BLOCK = STRIDE * WINDOW + 1
FULL_REPLAY = False
ARMS = {
    "phase": (capacity, "pre_phase_wide"),
    "temporal": (capacity, "pre_temporal"),
    "circular": (hybrid, "pre_circular_independent_width20"),
    "ordered_prefix": (ordered, "prefix"),
    "ordered_neighbor": (ordered, "neighbor"),
    "ordered_blend": (ordered, "prefix_neighbor"),
}
CONTRASTS = (
    ("circular", "phase"), ("circular", "temporal"), ("ordered_prefix", "circular"),
    ("ordered_neighbor", "circular"), ("ordered_blend", "circular"), ("ordered_blend", "temporal"),
)
TRIAD = re.compile(r"data/3AB/identNogaps-(\d{4}-\d{2}-\d{2})T\d{6}-orientation\d+formated[.]txt")
FIELDS = ("#", "TimeStep", "fish0X", "fish0Y", "direction0", "fish1X", "fish1Y", "direction1",
          "fish2X", "fish2Y", "direction2")


def sha(path, *, canonical=False):
    content = path.read_bytes()
    return hashlib.sha256(content.replace(b"\r\n", b"\n") if canonical else content).hexdigest()


def locked_blob(path):
    location = path.relative_to(REPO).as_posix()
    return subprocess.check_output(("git", "-C", str(REPO), "show", f"{PIN}:{location}"))


def check_receipt(report):
    lock_path = OUTPUT / "lock.json"
    receipt = json.loads(locked_blob(lock_path))
    if hashlib.sha256(locked_blob(lock_path)).hexdigest() != report["lock_sha256_lf"]:
        raise ValueError("report is unlinked from the prerelease commit")
    if receipt != json.loads(lock_path.read_text(encoding="utf-8")) or sha(ARCHIVE) != receipt["archive_sha256"]:
        raise ValueError("workspace lock or public trajectory bytes differ from the prerelease commit")
    if (receipt["seed"], receipt["bootstrap_draws"], receipt["rate"], receipt["stride"],
            receipt["jitter_half_width_m_s"]) != (RANDOM_SEED, DRAWS, RATE, STRIDE, JITTER):
        raise ValueError("benchmark settings differ from the independent audit")
    for location, expected in receipt["sources"].items():
        path = REPO / location
        if sha(path, canonical=True) != expected or hashlib.sha256(locked_blob(path)).hexdigest() != expected:
            raise ValueError(f"incorrect locked source {location}")
    if set(receipt["models"]) != set(ARMS):
        raise ValueError("the prerelease arm names changed")
    for model in receipt["models"].values():
        if set(model) != set(map(str, SEEDS)):
            raise ValueError("the prerelease seed set changed")
        for value in model.values():
            if sha(REPO / value["checkpoint"]) != value["sha256"]:
                raise ValueError(f"checkpoint digest disagrees for {value['checkpoint']}")
    for folder, name in ((fit.OUTPUT, "source_calibration_lock"), (capacity.ROOT, "source_capacity_lock")):
        path = folder / "lock.json"
        if sha(path, canonical=True) != receipt[name] or hashlib.sha256(locked_blob(path)).hexdigest() != receipt[name]:
            raise ValueError(f"the inherited lock changed for {folder.name}")
    old = json.loads((fit.OUTPUT / "lock.json").read_text(encoding="utf-8"))
    if sha(fit.OUTPUT / "calibration.pt") != old["settings"]["calibration_sha256"]:
        raise ValueError("source calibration changed")
    for seed in SEEDS:
        name = f"common_{seed}.pt"
        if sha(fit.OUTPUT / name) != old["checkpoints"][name]:
            raise ValueError(f"the inherited frozen state changed for seed {seed}")
    return receipt


def parse_trial(archive, name):
    header, *body = archive.read(name).decode("ascii").splitlines()
    if tuple(header.split()) != FIELDS:
        raise ValueError(f"unrecognized track fields in {name}")
    rows = [line.split() for line in body if line.strip()]
    if not rows or any(len(row) != 10 for row in rows):
        raise ValueError(f"bad raw row width in {name}")
    tracks = np.array(rows, dtype=np.float64)
    timestamps = tracks[:, 0]
    frames = np.floor(RATE * timestamps + .5).astype(np.int64)
    timing_error = np.max(np.abs(timestamps - frames / RATE))
    if not np.isfinite(timestamps).all() or timing_error > .00051 or np.any(frames[1:] <= frames[:-1]):
        raise ValueError(f"nonmonotone or off-grid timestamp in {name}")
    positions = np.stack((tracks[:, (1, 2)], tracks[:, (4, 5)], tracks[:, (7, 8)]), axis=1)
    velocities = []
    fish_windows = np.zeros(3, dtype=np.int64)
    for start in range(0, len(frames) - RAW_BLOCK + 1, RAW_BLOCK):
        stop = start + RAW_BLOCK
        if frames[stop - 1] - frames[start] != RAW_BLOCK - 1:
            continue
        for fish in range(3):
            used = positions[start:stop:STRIDE, fish, :]
            if np.isfinite(used).all() and (used.min() >= -.05 and used.max() <= 1.05):
                velocities.append((used[1:] - used[:-1]) * (RATE / STRIDE))
                fish_windows[fish] += 1
    blocks, remainder = divmod(len(frames), RAW_BLOCK)
    confidence = tracks[:, (3, 6, 9)]
    physical = np.asarray(velocities, dtype=np.float64)
    speeds = np.hypot(physical[..., 0], physical[..., 1])
    positions_finite = np.isfinite(positions)
    scaled = 1000 * positions[positions_finite]
    rounded = np.rint(scaled)
    metadata = {"source_frames": len(frames), "boundary_frames": remainder, "candidate_windows": 3 * blocks,
                "eligible_windows": len(velocities), "missing_or_outside_or_irregular": 3 * blocks - len(velocities)}
    diagnostics = {"timestamp_max_grid_error_s": float(timing_error), "start_time_s": float(timestamps[0]),
                   "end_time_s": float(timestamps[-1]), "nonconsecutive_frame_steps": int(np.count_nonzero(np.diff(frames) != 1)),
                   "position_min_xy_m_if_meter_scale": np.nanmin(positions, axis=(0, 1)).tolist(),
                   "position_max_xy_m_if_meter_scale": np.nanmax(positions, axis=(0, 1)).tolist(),
                   "coordinate_max_1mm_grid_residual_mm": float(np.max(np.abs(scaled - rounded))),
                   "direction_field_min_max": [float(np.nanmin(confidence)), float(np.nanmax(confidence))],
                   "direction_field_negative_count": int(np.count_nonzero(confidence < 0)),
                   "eligible_windows_by_fish": fish_windows.tolist(),
                   "speed_median_p95_p99_m_s_if_meter_scale": np.quantile(speeds, [.5, .95, .99]).tolist()}
    return physical, metadata, diagnostics


def read_physical(receipt, report):
    with ZipFile(ARCHIVE) as archive:
        names = sorted(name for name in archive.namelist() if TRIAD.fullmatch(name))
        if len(set(names)) != 12 or names != receipt["archive_trials"]:
            raise ValueError("raw 3AB membership differs from the predeclared selection")
        parsed = [parse_trial(archive, name) for name in names]
    metadata = {name: result[1] for name, result in zip(names, parsed, strict=True)}
    if metadata != report["trial_exclusions"]:
        raise ValueError("the independent parse did not reproduce all window counts")
    diagnostics = {name: result[2] for name, result in zip(names, parsed, strict=True)}
    boundaries = np.add.accumulate([len(result[0]) for result in parsed], dtype=np.int64)
    raw = torch.from_numpy(np.concatenate([result[0] for result in parsed]))
    generator = torch.Generator(device="cpu").manual_seed(RANDOM_SEED)
    uniforms = torch.rand(raw.shape, dtype=torch.float64, generator=generator)
    physical = raw + JITTER * (2 * uniforms - 1)
    diagnostics["cohort"] = {
        "coordinates_schema": FIELDS,
        "window_length_vectors": WINDOW,
        "seconds_per_vector": STRIDE / RATE,
        "jitter_half_width_m_s": JITTER,
        "all_eligible_windows": int(boundaries[-1]),
        "direction_columns": "The archive describes identification confidence but the formatted direction fields contain negative codes. These fields are ignored in the locked Cartesian-position analysis.",
        "assumption": "Interpreting the released coordinates in metres is consistent with the calibrated 100 cm tank and the one-millimetre lattice. The archive description specifies positions but omits their unit.",
        "dataset": "https://doi.org/10.5281/zenodo.1470446",
        "acquisition_methods": "https://doi.org/10.1371/journal.pone.0216798",
        "raw_float64_sha256": hashlib.sha256(raw.numpy().astype("<f8", copy=False).tobytes()).hexdigest(),
        "jittered_float64_sha256": hashlib.sha256(physical.numpy().astype("<f8", copy=False).tobytes()).hexdigest(),
    }
    return names, boundaries, physical, diagnostics


def multiplicities(random, groups):
    indexes = random.integers(groups, size=(DRAWS, groups))
    return (indexes[..., None] == np.arange(groups)).sum(axis=1)


def reproduce_statistics(frozen, report, names, boundaries):
    np.testing.assert_array_equal(frozen["trials"], names)
    np.testing.assert_array_equal(frozen["seeds"], SEEDS)
    np.testing.assert_array_equal(report["seeds"], SEEDS)
    np.testing.assert_array_equal(frozen["boundaries"], boundaries)
    group = np.repeat(np.arange(len(names)), np.diff(boundaries, prepend=0))
    means = {}
    for arm in ARMS:
        scores = frozen[arm]
        if scores.shape != (len(SEEDS), boundaries[-1]) or not np.isfinite(scores).all():
            raise ValueError(f"invalid per-window scores for {arm}")
        means[arm] = np.stack([scores[:, group == index].mean(axis=1) for index in range(len(names))], axis=1)
        np.testing.assert_allclose(means[arm], report["trial_means_by_seed"][arm], rtol=0, atol=1e-12)
        np.testing.assert_allclose(means[arm].mean(), report["mean_by_arm"][arm], rtol=0, atol=1e-12)
    dates = np.array([TRIAD.fullmatch(name).group(1) for name in names])
    days = sorted(set(dates))
    random = np.random.default_rng(RANDOM_SEED)
    trials = multiplicities(random, len(names))
    date_boot = multiplicities(random, len(days))
    reconstructed = {}
    for left, right in CONTRASTS:
        effect = means[left].mean(axis=0) - means[right].mean(axis=0)
        within_day = np.array([effect[dates == day].mean() for day in days])
        sample = trials @ effect / len(names)
        date_sample = date_boot @ within_day / len(days)
        values = {"mean": float(effect.mean()), "upper_one_sided_95": float(np.quantile(sample, .95)),
                  "two_sided_95": np.quantile(sample, [.025, .975]).tolist(),
                  "equal_date_mean": float(within_day.mean()),
                  "equal_date_two_sided_95": np.quantile(date_sample, [.025, .975]).tolist(),
                  "favorable_trials": int(np.count_nonzero(effect < 0))}
        key = f"{left}_minus_{right}"
        for statistic, value in values.items():
            np.testing.assert_allclose(value, report["contrasts"][key][statistic], rtol=0, atol=1e-12)
        np.testing.assert_allclose(effect, [report["contrasts"][key]["trial_contrasts"][name] for name in names],
                                   rtol=0, atol=1e-12)
        reconstructed[key] = values
    primary = reconstructed["circular_minus_phase"]["upper_one_sided_95"] < 0
    if primary != report["primary_pass"]:
        raise ValueError("the preregistered decision changed")
    return {"contrasts": reconstructed, "primary_pass": primary, "trials_by_acquisition_date": {
        day: int(np.count_nonzero(dates == day)) for day in days}, "all_trial_and_seed_means_agree": True}


@torch.no_grad()
def replay_frozen(frozen, receipt, physical, boundaries):
    bundle = torch.load(fit.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True)
    chart = CholeskyReplay(bundle["center"], bundle["coloring"])
    torch.testing.assert_close(chart.logdet, bundle["score_logdet"], rtol=1e-12, atol=1e-12)
    offsets = np.concatenate(([0], boundaries))
    if FULL_REPLAY:
        selected = np.arange(len(physical))
    else:
        selected = np.concatenate([np.linspace(start, stop - 1, 9, dtype=np.int64)
                                   for start, stop in zip(offsets[:-1], offsets[1:], strict=True)])
    observed = physical[selected]
    check_rows = observed[np.linspace(0, len(observed) - 1, 36, dtype=np.int64)]
    results = {}
    for arm, (module, geometry) in ARMS.items():
        archived = frozen[arm]
        for seed_index, seed in enumerate(SEEDS):
            model, _ = module.build(geometry, seed, bundle, exact=True)
            if not model.before or model.scale != bundle["rms_m_s"]:
                raise ValueError(f"invalid source-scale placement for {arm}/{seed}")
            path = REPO / receipt["models"][arm][str(seed)]["checkpoint"]
            model.correction.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            replay = RawVelocityReplay(chart, model.common, model.correction, model.scale, before=True)
            actual = physical_losses(replay, observed, bundle["mixture"])
            discrepancy = float(np.max(np.abs(actual - archived[seed_index, selected])))
            if discrepancy > 1e-10:
                raise ValueError(f"recomputed FP64 score differs for {arm}/{seed}: {discrepancy}")
            closure = compare_directions(replay, model, check_rows, bundle["mixture"])
            results[f"{arm}/{seed}"] = {"max_score_discrepancy_nats_per_vector": discrepancy, **closure}
            print(arm, seed, discrepancy, flush=True)
    return {"full": FULL_REPLAY, "windows_per_checkpoint": len(selected), "checkpoints": results}


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    official = OUTPUT / "external_results.json"
    scores = OUTPUT / "window_scores.npz"
    report = json.loads(official.read_text(encoding="utf-8"))
    receipt = check_receipt(report)
    names, boundaries, physical, diagnostics = read_physical(receipt, report)
    with np.load(scores, allow_pickle=False) as frozen:
        statistics = reproduce_statistics(frozen, report, names, boundaries)
        print("archive and whole-trial statistics verified", len(physical), flush=True)
        replay = replay_frozen(frozen, receipt, physical, boundaries)
    result = {"prerelease_commit": PIN, "lock_sha256_lf": report["lock_sha256_lf"], "archive_sha256": receipt["archive_sha256"],
              "official_report_sha256": sha(official), "saved_scores_sha256": sha(scores),
              "raw_independent_parse": diagnostics, "reproduced_trial_statistics": statistics, "independent_fp64_replay": replay}
    (OUTPUT / "independent_audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
