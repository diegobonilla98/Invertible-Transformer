import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd

from experiments import uci_electricity_data as data


def _spool_confirmation(source, destination, expected):
    digest = hashlib.sha256()
    start = data.HOLD_FROM.encode("ascii")
    receipt = {"raw_rows": 0}
    previous = b""
    with ZipFile(source) as archive, archive.open(data.MEMBER) as stream, destination.open("wb") as target:
        target.write(next(stream))
        for line in stream:
            stamp = line[:line.index(b";")].strip(b'"')
            if len(stamp) != 19 or stamp <= previous:
                raise ValueError(f"noncanonical or duplicate source timestamp {stamp!r}")
            previous = stamp
            if stamp[:10] >= start:
                label = stamp.decode("ascii")
                receipt.setdefault("first_raw_label", label)
                receipt["last_raw_label"] = label
                receipt["raw_rows"] += 1
                digest.update(line)
                target.write(line)
    receipt["raw_line_sha256"] = digest.hexdigest()
    if receipt != expected:
        raise ValueError("the confirmation raw-line digest or timestamp receipt differs before parsing")
    return receipt


def _decode_hourly(path, meters):
    selected = pd.read_csv(path, sep=";", decimal=",", usecols=["Unnamed: 0", *meters])
    dates = pd.to_datetime(selected["Unnamed: 0"], format="%Y-%m-%d %H:%M:%S").to_numpy(dtype="datetime64[s]")
    origin = np.datetime64(data.HOLD_FROM, "h")
    stop = np.datetime64(data.HOLD_UNTIL, "h")
    hours = np.arange(origin, stop, dtype="datetime64[h]")
    in_split = (dates > origin) & (dates < stop)
    offsets = (dates[in_split] - origin).astype(np.int64)
    positions = (offsets - 15 * 60) // (15 * 60)
    if ((offsets % (15 * 60)) != 0).any() or (np.diff(positions) <= 0).any():
        raise ValueError("confirmation observations must use a unique increasing quarter-hour schedule")
    values = selected.loc[in_split, meters].to_numpy(dtype=np.float64, copy=True)
    invalid = ~np.isfinite(values) | (values < 0)
    values[invalid] = np.nan
    expected = np.full((len(hours) * 4, len(meters)), np.nan, dtype=np.float64)
    expected[positions] = values
    aggregated = expected.reshape(len(hours), 4, -1).mean(axis=1).astype(np.float32)
    transition = data._transition_days(int(data.HOLD_FROM[:4]), int(data.HOLD_UNTIL[:4]))
    excluded = np.isin(hours.astype("datetime64[D]"), np.asarray(transition, dtype="datetime64[D]"))
    aggregated[excluded] = np.nan
    receipt = {"raw_boundary_rows_embargoed": int((~in_split).sum()),
               "invalid_quarter_meter_values": int(invalid.sum()),
               "transition_days_removed": transition, "calendar_hours": len(hours),
               "removed_transition_hours": int(excluded.sum()),
               "absent_quarter_rows_before_calendar_exclusion": int(len(hours) * 4 - len(positions))}
    return aggregated, hours, receipt


def load_confirmation(*, verify_lock, cache=data.CACHE, length=data.LENGTHS[0]):
    if length not in data.LENGTHS:
        raise ValueError("use one of the registered sequence lengths")
    if not callable(verify_lock) or not verify_lock():
        raise PermissionError("a successful confirmation lock callback is required before reserve access")
    manifest_bytes = data.OUTPUT.read_bytes()
    manifest = json.loads(manifest_bytes)
    if (manifest["dataset"] != data.DATASET or manifest["source_url"] != data.URL or manifest["member"] != data.MEMBER
            or manifest["confirmation_intended"] != [data.HOLD_FROM, data.HOLD_UNTIL]
            or manifest["evaluated_lengths"] != list(data.LENGTHS)):
        raise ValueError("the eligibility receipt does not match the registered UCI source and confirmation split")
    meters = manifest["panel"]["selected_meters"]
    scales = np.asarray(manifest["panel"]["selected_median_training_kw"], dtype=np.float32)
    if (len(meters) < 2 or len(meters) % 2 or len(set(meters)) != len(meters)
            or scales.shape != (len(meters),) or not np.isfinite(scales).all() or (scales <= 0).any()):
        raise ValueError("the frozen training meter panel or scale is invalid")
    cache = Path(cache)
    source = cache / data.ARCHIVE
    if data._file_sha256(source) != manifest["archive_sha256"] or source.stat().st_size != manifest["archive_bytes"]:
        raise ValueError("the original UCI ZIP no longer matches the eligibility receipt")
    with TemporaryDirectory(dir=cache) as directory:
        staging = Path(directory)
        raw = staging / "confirmation.csv"
        verified = _spool_confirmation(source, raw, manifest["partitions"]["confirmation"])
        physical, hours, parsing = _decode_hourly(raw, meters)
        cache_receipt = data._write_split(staging / "confirmation_hourly.npz", physical, hours, meters, scales)
        cohort, eligibility = data._load_cached(staging, "confirmation", length)
    return cohort, {"authorization_callback_passed": True,
                    "eligibility_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                    "source_archive_sha256": manifest["archive_sha256"], "verified_before_decoding": verified,
                    "derived_hourly_content": cache_receipt, "held_split": [data.HOLD_FROM, data.HOLD_UNTIL],
                    "window_length": length, "frozen_meters_in_order": meters,
                    "frozen_training_median_kw": scales.tolist(),
                    "hourly_parsing": parsing, "eligibility": eligibility}
