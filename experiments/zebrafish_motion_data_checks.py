import csv
import hashlib
import io
import json
import stat
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

import numpy as np

from experiments import zebrafish_motion_data as data


OUTPUT = Path(__file__).parent / "results" / "zebrafish_motion_data_checks_v1.json"


def _validate_rejected_paths():
    rejected = []
    for name in ("../outside.csv", "/absolute.csv", "C:/outside.csv", "a\\..\\outside.csv", "safe/symlink.csv"):
        buffer = io.BytesIO()
        member = ZipInfo(name)
        if "symlink" in name:
            member.create_system = 3
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
        with ZipFile(buffer, "w") as archive:
            archive.writestr(member, b"destination")
        with ZipFile(buffer) as archive:
            try:
                data._regular_members(archive)
            except ValueError:
                rejected.append(name)
            else:
                raise AssertionError(f"unsafe archive member would be admitted: {name}")
    return rejected


def _validate_held_lock_rejection():
    with TemporaryDirectory() as directory:
        invalid_lock = Path(directory) / "wrong-lock.json"
        invalid_lock.write_text(json.dumps({"manifest_sha256": "0" * 64}), encoding="ascii")
        for path in (None, invalid_lock):
            with patch.object(data, "acquire_archive", side_effect=AssertionError("held request accessed archive")):
                try:
                    data.load_split("held", lock_path=path)
                except PermissionError:
                    continue
                raise AssertionError("held request did not reject missing or mismatched lock")


def _check_fixture(trial, batch):
    first = np.flatnonzero(batch.trial_ids == trial["trial_id"])[0]
    start = int(batch.start_frames[first])
    fish = int(batch.fish_indices[first])
    with ZipFile(data.acquire_archive()) as outer:
        with ZipFile(io.BytesIO(outer.read(trial["outer_member"]))) as nested:
            with nested.open(trial["inner_member"]) as member:
                reader = csv.DictReader(io.TextIOWrapper(member, encoding="utf-8-sig", newline=""), delimiter=";")
                positions = []
                timestamps = []
                for row in reader:
                    frame = int(row["Frame"])
                    if start <= frame <= start + 48 and (frame - start) % 3 == 0:
                        positions.append([float(row[f"{axis}_Arena0_Ind{fish}"]) / 3413. for axis in ("X", "Y")])
                        timestamps.append(float(row["Time"]))
                    if frame == start + 48:
                        break
    observed = np.diff(np.asarray(positions), axis=0) / np.diff(timestamps)[:, None]
    error = float(np.max(np.abs(observed - batch.velocities[first])))
    if error > 1e-12:
        raise AssertionError(f"independent conversion and actual time intervals disagree by {error}")
    return {"trial_id": trial["trial_id"], "fish_index": fish, "start_frame": start, "absolute_m_s_error": error}


def _summarize_batch(batch, expected_trials):
    trial_lookup = {trial["trial_id"]: trial for trial in expected_trials}
    assert set(batch.trial_ids) == set(trial_lookup) == set(batch.quality)
    assert np.isfinite(batch.velocities).all() and batch.velocities.shape == (len(batch.trial_ids), 16, 2)
    assert np.array_equal(np.lexsort((batch.fish_indices, batch.start_frames, batch.trial_ids)),
                          np.arange(len(batch.trial_ids)))
    for name, trial in trial_lookup.items():
        selected = batch.trial_ids == name
        assert np.all(batch.group_sizes[selected] == trial["group_size"])
        assert np.all(batch.illuminations[selected] == trial["illumination"])
        for fish in range(trial["group_size"]):
            starts = batch.start_frames[selected & (batch.fish_indices == fish)]
            assert np.all(np.diff(starts) >= 49) and len(starts) == batch.quality[name]["accepted_windows_per_fish"][fish]
    values = np.asarray(batch.velocities, dtype="<f8", order="C")
    return {"windows": int(values.shape[0]), "trials": len(trial_lookup),
            "shape": list(values.shape), "velocities_sha256_le_f64": hashlib.sha256(values.tobytes()).hexdigest(),
            "windows_by_cell": {f"{g}_{light}": count for (g, light), count in
                                sorted(Counter(zip(batch.group_sizes, batch.illuminations)).items())},
            "speed_quantile_probabilities": [0., .01, .5, .95, .99, 1.],
            "speed_quantiles_m_s": np.quantile(np.linalg.norm(values, axis=-1), [0., .01, .5, .95, .99, 1.]).tolist(),
            "quality_by_trial": batch.quality}


def run():
    prior = data.MANIFEST.with_name("zebrafish_motion_manifest_v1.json")
    manifest = data.freeze_manifest()
    assert json.loads(prior.read_bytes())["trials"] == manifest["trials"]
    trials = manifest["trials"]
    opened = []
    csv_trial_ids = {row["trial_id"]: row["split"] for row in trials}
    original_open = ZipFile.open

    def track_open(archive, member, *args, **kwargs):
        name = member.filename if isinstance(member, ZipInfo) else member
        if name in csv_trial_ids:
            if csv_trial_ids[name] == "held":
                raise AssertionError(f"held measurement attempted in training audit: {name}")
            opened.append(name)
        return original_open(archive, member, *args, **kwargs)

    summaries = {}
    for split in ("train", "development"):
        selected = [row for row in trials if row["split"] == split]
        with patch.object(ZipFile, "open", track_open):
            batch = data.load_split(split)
        assert Counter(opened) == Counter(trial["trial_id"] for trial in selected)
        opened.clear()
        summaries[split] = _summarize_batch(batch, selected)
        with patch.object(ZipFile, "open", track_open):
            summaries[split]["independent_first_window_reconstruction"] = _check_fixture(selected[0], batch)
        assert opened == [selected[0]["trial_id"]]
        opened.clear()

    _validate_held_lock_rejection()
    paths = _validate_rejected_paths()
    return {"manifest_sha256": data.file_sha256(data.MANIFEST), "same_metadata_assignment_as_v1": True,
            "held_csv_members_opened": 0, "held_no_lock_rejected_before_archive_access": True,
            "held_wrong_lock_rejected_before_archive_access": True, "unsafe_member_cases_rejected": paths,
            "development_and_training": summaries}


if __name__ == "__main__":
    result = run()
    encoded = (json.dumps(result, indent=2, ensure_ascii=True) + "\n").encode("ascii")
    if OUTPUT.is_file():
        if OUTPUT.read_bytes() != encoded:
            raise RuntimeError(f"replayed checks disagree with {OUTPUT}")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(encoded)
    print(data.file_sha256(OUTPUT))
