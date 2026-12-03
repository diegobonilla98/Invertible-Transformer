import csv
import hashlib
import io
import json
import re
import stat
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np


DOI = "10.5281/zenodo.15351451"
ARCHIVE_NAME = "IntermittentExploration-v1.0.0.zip"
ARCHIVE_URL = f"https://zenodo.org/records/15351451/files/swarmintelligencelab/{ARCHIVE_NAME}"
ARCHIVE_ROOT = "swarmintelligencelab-IntermittentExploration-2eb7fdd/"
ARCHIVE_SIZE = 43_557_219
ARCHIVE_MD5 = "e7ad3384b1c00015cceb4980b978edee"
ARCHIVE_SHA256 = "3ccdfcafe4165b9a867ff3e1908fc32b415f9bcdfa08b1a5fed5784190e00f9f"
CACHE = Path(__file__).resolve().parents[1] / ".cache" / "zebrafish_motion"
MANIFEST = Path(__file__).resolve().parent / "results" / "zebrafish_motion_manifest_v2.json"
MANIFEST_PATH = MANIFEST
GROUPS = {1: "Singles", 2: "Pairs", 3: "Triads"}
ILLUMINATIONS = ("bright", "dark")
SPLITS = ("train", "development", "held")
EXPECTED_TRIALS = {(g, light): 9 if light == "bright" and g > 1 else 10
                   for g in GROUPS for light in ILLUMINATIONS}
FPS = 30
STRIDE = 3
LENGTH = 16
FRAMES_PER_BLOCK = STRIDE * LENGTH + 1
STEP_SECONDS = STRIDE / FPS
RELATIVE_TIME_TOLERANCE_SECONDS = 0.010000001
PIXELS_PER_CENTIMETER = 34.13
MISSING = frozenset(("", "na", "n/a", "nan", "none", "null"))


@dataclass(frozen=True)
class MotionBatch:
    velocities: np.ndarray
    trial_ids: np.ndarray
    fish_indices: np.ndarray
    start_frames: np.ndarray
    group_sizes: np.ndarray
    illuminations: np.ndarray
    quality: dict


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _validate_archive(path):
    if path.stat().st_size != ARCHIVE_SIZE or file_sha256(path) != ARCHIVE_SHA256:
        raise ValueError(f"archive does not match the pinned Zenodo bytes: {path}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != ARCHIVE_MD5:
            raise ValueError(f"archive does not match the published Zenodo MD5: {path}")


def acquire_archive(cache=CACHE):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ARCHIVE_NAME
    if path.is_file():
        _validate_archive(path)
        return path
    with NamedTemporaryFile(dir=cache, prefix="download-", suffix=".part", delete=False) as pending:
        pending_path = Path(pending.name)
    try:
        with urlopen(ARCHIVE_URL, timeout=60) as source, pending_path.open("wb") as target:
            for block in iter(lambda: source.read(1 << 20), b""):
                target.write(block)
                if target.tell() > ARCHIVE_SIZE:
                    raise ValueError("Zenodo response exceeds the pinned archive size")
        _validate_archive(pending_path)
        pending_path.replace(path)
    finally:
        pending_path.unlink(missing_ok=True)
    return path


def _regular_members(archive):
    files = {}
    seen = set()
    for member in archive.infolist():
        name = member.filename
        components = name.removesuffix("/").split("/")
        mode = stat.S_IFMT(member.external_attr >> 16)
        expected_mode = stat.S_IFDIR if member.is_dir() else stat.S_IFREG
        if (any(part in ("", ".", "..") for part in components) or any(c in name for c in "\\:\x00")
                or name != member.orig_filename or name in seen or member.flag_bits & 1
                or mode not in (0, expected_mode)):
            raise ValueError(f"unsafe, encrypted, or duplicate ZIP member: {name!r}")
        seen.add(name)
        if not member.is_dir():
            files[name] = member
    return files


def _nested_name(group_size):
    return f"{ARCHIVE_ROOT}{GROUPS[group_size]}.zip"


def _collect_trial_metadata(path):
    trials = []
    stamps = set()
    with ZipFile(path) as outer:
        expected_outer = {_nested_name(g) for g in GROUPS} | {f"{ARCHIVE_ROOT}{f}" for f in ("README.md", "LICENSE")}
        if set(_regular_members(outer)) != expected_outer:
            raise ValueError("unexpected members in pinned release")
        for group_size, group_name in GROUPS.items():
            nested_name = _nested_name(group_size)
            pattern = re.compile(rf"{group_name}-(Bright|Dark)/temp-([0-9]{{14}})_Corrected\.csv")
            with ZipFile(io.BytesIO(outer.read(nested_name))) as inner:
                for member_name, member in _regular_members(inner).items():
                    match = pattern.fullmatch(member_name)
                    if match is None or member.file_size <= 0 or member.file_size > 3_000_000:
                        raise ValueError(f"unexpected trial member: {member_name!r}")
                    stamp = datetime.strptime(match[2], "%m%d%Y%H%M%S")
                    if stamp in stamps:
                        raise ValueError(f"duplicate recording timestamp: {stamp}")
                    stamps.add(stamp)
                    trials.append({"trial_id": member_name, "inner_member": member_name,
                                   "outer_member": nested_name, "group_size": group_size,
                                   "illumination": match[1].lower(), "filename_timestamp": stamp.isoformat(),
                                   "member_bytes": member.file_size, "member_crc32": f"{member.CRC:08x}",
                                   "assignment_sha256": hashlib.sha256(member_name.encode("ascii")).hexdigest()})
    counts = Counter((trial["group_size"], trial["illumination"]) for trial in trials)
    if counts != EXPECTED_TRIALS:
        raise ValueError(f"unexpected trial counts: {counts}")
    return trials


def _build_manifest(path):
    cells = defaultdict(list)
    for trial in _collect_trial_metadata(path):
        cells[trial["group_size"], trial["illumination"]].append(trial)
    trials = []
    for cell in cells.values():
        for rank, trial in enumerate(sorted(cell, key=lambda row: (row["assignment_sha256"], row["trial_id"]))):
            trial["split"] = "train" if rank < 5 else "development" if rank < 7 else "held"
            trial["assignment_rank"] = rank
            trials.append(trial)
    return {"source": {"doi": DOI, "version": "v1.0.0", "license": "CC0-1.0", "url": ARCHIVE_URL,
                       "bytes": ARCHIVE_SIZE, "md5": ARCHIVE_MD5, "sha256": ARCHIVE_SHA256},
            "preprocessing_revision": {"prior_frozen_manifest": "zebrafish_motion_manifest_v1.json",
                                       "prior_sha256": "4a67997acd484c619af13006c59faafa437dba60c7731d536c202aa372e2ef61",
                                       "scope": "Same trial assignment. Train-only schema inspection established raw image "
                                                "pixels and centisecond timestamps before model fitting or held parsing."},
            "allocation": {"unit": "whole trial; no fish was used in more than one trial",
                           "strata": ["group_size", "illumination"],
                           "sex": "not available per trial in this release",
                           "rule": "Order by SHA-256 of exact ASCII inner CSV member path within each stratum. "
                                   "Assign ranks [0,5) train, [5,7) development, [7,n) held.",
                           "timestamp": "From the member filename; no clock or time zone offset is inferred.",
                           "counts": {split: sum(row["split"] == split for row in trials) for split in SPLITS}},
            "windows": {"source_frame_rate_hz": FPS, "stride_frames": STRIDE, "time_step_s": STEP_SECONDS,
                        "relative_time_error_tolerance_s": RELATIVE_TIME_TOLERANCE_SECONDS,
                        "velocity_vectors": LENGTH, "raw_frames_per_block": FRAMES_PER_BLOCK,
                        "exported_position_units": "px", "calibration_px_per_cm": PIXELS_PER_CENTIMETER,
                        "velocity_units": "m/s", "time_quantum_s": 0.01,
                        "source_units_reference": "https://pmc.ncbi.nlm.nih.gov/articles/PMC12187415/",
                        "rule": "Anchor raw frame blocks at the first exported frame. Use only complete "
                                "consecutive blocks of 49 rows with strictly increasing timestamps and nominal "
                                "30 Hz progression within two halves of the centisecond rounding quantum "
                                "plus a floating-point tolerance. Require finite positions throughout each "
                                "fish block. Take positions on every third frame, convert pixels to m, and "
                                "difference at the nominal 0.1 s interval. Do not reuse raw frames."},
            "assignment_source": "ZIP central directory metadata only; same allocation as the preread v1 manifest",
            "trials": sorted(trials, key=lambda trial: trial["trial_id"])}


def freeze_manifest(cache=CACHE):
    manifest = _build_manifest(acquire_archive(cache))
    encoded = (json.dumps(manifest, indent=2, ensure_ascii=True) + "\n").encode("ascii")
    if MANIFEST.is_file():
        if MANIFEST.read_bytes() != encoded:
            raise ValueError(f"frozen manifest disagrees with archive metadata: {MANIFEST}")
    else:
        with MANIFEST.open("xb") as stream:
            stream.write(encoded)
    return manifest


def load_manifest():
    return json.loads(MANIFEST.read_bytes())


def _require_fit_lock(lock_path):
    if lock_path is None:
        raise PermissionError("held CSV members require a frozen fit lock")
    lock = json.loads(Path(lock_path).read_bytes())
    if lock.get("manifest_sha256") != file_sha256(MANIFEST):
        raise PermissionError("fit lock manifest SHA-256 does not match the frozen zebrafish trial manifest")


def _source_number(value):
    value = value.strip()
    return np.nan if value.casefold() in MISSING else float(value)


def _read_trial(inner, trial):
    group_size = trial["group_size"]
    name = trial["inner_member"]
    member = inner.getinfo(name)
    if member.file_size != trial["member_bytes"] or f"{member.CRC:08x}" != trial["member_crc32"]:
        raise ValueError(f"CSV member identity does not match manifest: {name}")
    expected = ["Frame", "Time"] + [f"{axis}_Arena0_Ind{i}" for i in range(group_size) for axis in ("X", "Y")]
    rows = []
    with inner.open(member) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, delimiter=";", strict=True)
        header = next(reader, None)
        if header is None or len(header) != len(set(header)) or set(header) != set(expected):
            raise ValueError(f"unexpected columns in {name}: {header!r}")
        columns = [header.index(column) for column in expected]
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"invalid column count at line {reader.line_num} in {name}")
            rows.append((int(row[columns[0]]), *(_source_number(row[i]) for i in columns[1:])))
    if not rows:
        raise ValueError(f"empty trial CSV: {name}")
    data = np.asarray(rows, dtype=np.float64)
    frames = data[:, 0].astype(np.int64)
    if frames[0] < 0 or np.any(np.diff(frames) <= 0):
        raise ValueError(f"source frames must be nonnegative and strictly increasing: {name}")
    times = data[:, 1]
    positions = data[:, 2:].reshape(len(frames), group_size, 2)
    return frames, times, positions


def _trial_windows(frames, times, positions):
    group_size = positions.shape[1]
    starts = np.arange(frames[0], frames[-1] - FRAMES_PER_BLOCK + 2, FRAMES_PER_BLOCK, dtype=np.int64)
    nominal_offsets = np.arange(FRAMES_PER_BLOCK, dtype=np.int64)
    requested = starts[:, None] + nominal_offsets
    indices = np.searchsorted(frames, requested)
    full_frames = (frames[indices] == requested).all(axis=1)
    block_times = times[indices]
    relative_error = np.abs(block_times - block_times[:, :1] - nominal_offsets / FPS)
    positive_time = (np.diff(block_times, axis=1) > 0).all(axis=1)
    valid_time = full_frames & positive_time & (relative_error <= RELATIVE_TIME_TOLERANCE_SECONDS).all(axis=1)
    block_positions = positions[indices]
    valid_positions = np.isfinite(block_positions).all(axis=(1, 3))
    eligible = valid_time[:, None] & valid_positions
    selected_block, selected_fish = np.nonzero(eligible)
    sampled = block_positions[selected_block, ::STRIDE, selected_fish]
    velocities = np.diff(sampled, axis=1) / (100 * PIXELS_PER_CENTIMETER * STEP_SECONDS)
    valid_residuals = relative_error[full_frames[:, None] & np.isfinite(relative_error)]
    sampled_residuals = np.abs(np.diff(block_times[valid_time, ::STRIDE], axis=1) - STEP_SECONDS)
    count_raw = int(frames[-1] - frames[0] + 1)
    quality = {"csv_rows": len(frames), "first_frame": int(frames[0]), "last_frame": int(frames[-1]),
               "missing_raw_frames": count_raw - len(frames), "nonfinite_timestamps": int((~np.isfinite(times)).sum()),
               "nonfinite_position_rows_per_fish": (~np.isfinite(positions).all(axis=-1)).sum(axis=0).tolist(),
               "unused_tail_frames_on_grid": count_raw % FRAMES_PER_BLOCK,
               "candidate_frame_blocks": len(starts), "blocks_rejected_for_frame_gaps": int((~full_frames).sum()),
               "blocks_rejected_for_timestamps": int((full_frames & ~valid_time).sum()),
               "fish_blocks_rejected_for_positions_after_timing_qc": int((valid_time[:, None] & ~valid_positions).sum()),
               "accepted_windows_per_fish": np.bincount(selected_fish, minlength=group_size).tolist(),
               "max_finite_relative_time_error_s": float(valid_residuals.max()) if valid_residuals.size else None,
               "max_accepted_sample_step_error_s": float(sampled_residuals.max()) if sampled_residuals.size else None}
    return velocities, selected_fish, starts[selected_block], quality


def load_split(split, group_size=None, illumination=None, lock_path=None, cache=CACHE):
    if (split not in SPLITS or group_size not in (None, *GROUPS)
            or illumination not in (None, *ILLUMINATIONS)):
        raise ValueError("use a named split, group size 1–3, and illumination bright or dark")
    if split == "held":
        _require_fit_lock(lock_path)
    manifest = freeze_manifest(cache)
    selected = defaultdict(list)
    for trial in manifest["trials"]:
        if (trial["split"] == split and group_size in (None, trial["group_size"])
                and illumination in (None, trial["illumination"])):
            selected[trial["outer_member"]].append(trial)
    batches = []
    with ZipFile(Path(cache) / ARCHIVE_NAME) as outer:
        for nested_name, trials in selected.items():
            with ZipFile(io.BytesIO(outer.read(nested_name))) as inner:
                for trial in trials:
                    batch = _trial_windows(*_read_trial(inner, trial))
                    if not len(batch[0]):
                        raise ValueError(f"trial has no eligible windows: {trial['trial_id']}")
                    batches.append((trial, batch))
    if not batches:
        raise ValueError("no trials match requested split and filters")
    batches.sort(key=lambda result: result[0]["trial_id"])
    trial_ids, velocities, fish_indices, start_frames, group_sizes, illuminations = [], [], [], [], [], []
    quality = {}
    for trial, (trial_v, trial_fish, trial_starts, trial_quality) in batches:
        trial_id = trial["trial_id"]
        trial_ids.extend([trial_id] * len(trial_v))
        group_sizes.extend([trial["group_size"]] * len(trial_v))
        illuminations.extend([trial["illumination"]] * len(trial_v))
        velocities.append(trial_v)
        fish_indices.append(trial_fish)
        start_frames.append(trial_starts)
        quality[trial_id] = trial_quality
    if not trial_ids:
        raise ValueError("no eligible windows across requested trials")
    return MotionBatch(np.concatenate(velocities), np.asarray(trial_ids, dtype=str),
                       np.concatenate(fish_indices), np.concatenate(start_frames),
                       np.asarray(group_sizes, dtype=np.int64), np.asarray(illuminations, dtype=str), quality)


if __name__ == "__main__":
    freeze_manifest()
    print(file_sha256(MANIFEST))
