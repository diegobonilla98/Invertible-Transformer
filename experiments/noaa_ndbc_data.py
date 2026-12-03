import gzip
import hashlib
import json
import math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch


STATIONS = ("46013", "46026", "46042")
SPLITS = {"train": (2012, 2020), "development": (2020, 2022)}
RESERVED_YEARS = (2022, 2023)
YEARS = tuple(year for left, right in SPLITS.values() for year in range(left, right))
LENGTH = 128
ANCHOR = datetime(2012, 1, 1, tzinfo=timezone.utc)
HOUR = timedelta(hours=1)
GRID_EPOCH = np.datetime64("2012-01-01T00", "h")
ARCHIVE_ROOT = "https://www.ndbc.noaa.gov/data/historical/stdmet"
CACHE = Path(__file__).resolve().parents[1] / "tmp" / "data" / "noaa_ndbc_stdmet"
AUDIT = Path(__file__).parent / "results" / "noaa_ndbc_wind_eligibility_v1.json"
FIELDS = ("YY", "MM", "DD", "hh", "mm", "WDIR", "WSPD")
VARIABLE_CODES = frozenset(("VRB", "VAR", "VARIABLE", "V"))
MISSING_CODES = frozenset(("MM", "-", "--", "---"))


def _archive(station, year):
    if station not in STATIONS or year not in YEARS:
        raise ValueError("the archive allowlist is limited to the specified stations and development or training years")
    return _archive_location(station, year)


def _archive_location(station, year):
    filename = f"{station}h{year}.txt.gz"
    return filename, f"{ARCHIVE_ROOT}/{filename}"


def _get_archive(cache, station, year):
    _download_file(cache, *_archive(station, year))


def _download_file(cache, filename, url):
    target = cache / filename
    if target.is_file():
        return
    with urlopen(url, timeout=30) as response:
        payload = response.read()
    _columns(gzip.decompress(payload).splitlines()[0].decode("ascii"))
    pending = target.with_suffix(".part")
    pending.write_bytes(payload)
    pending.replace(target)


def download_development(cache=CACHE):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    tasks = [(station, year) for station in STATIONS for year in YEARS]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda task: _get_archive(cache, *task), tasks))


def _columns(header):
    names = header.strip().lstrip("#").split()
    if "YYYY" in names and "YY" not in names:
        names[names.index("YYYY")] = "YY"
    if not set(FIELDS).issubset(names):
        raise ValueError(f"unrecognized NDBC standard meteorological header {header!r}")
    return tuple(names.index(name) for name in FIELDS)


def _quantity(text):
    if text.upper() in VARIABLE_CODES | MISSING_CODES:
        return math.nan
    return float(text)


def _hour(year, month=1, day=1, hour=0):
    return (datetime(year, month, day, hour, tzinfo=timezone.utc) - ANCHOR) // HOUR


def _wind_components(direction, speed):
    angle = math.radians(direction % 360)
    return -speed * math.sin(angle), -speed * math.cos(angle)


def _read_archive(cache, station, year):
    return _read_file(cache, year, *_archive(station, year))


def _read_file(cache, year, filename, url):
    data = (Path(cache) / filename).read_bytes()
    text = gzip.decompress(data).decode("ascii").splitlines()
    columns = _columns(text[0])
    selected = {}
    seen_timestamps = set()
    counts = Counter({name: 0 for name in ("rows", "off_year_rows", "valid_wind_rows", "discarded_wind_rows",
                                          "invalid_direction_rows", "variable_direction_rows", "invalid_speed_rows",
                                          "extra_exact_minute_rows", "extra_valid_hour_rows")})
    for line in text[1:]:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        y, month, day, h, minute, direction, speed = (fields[index] for index in columns)
        stamp = tuple(map(int, (y, month, day, h, minute)))
        counts["rows"] += 1
        if stamp[0] != year:
            counts["off_year_rows"] += 1
            continue
        if not 0 <= stamp[-1] < 60:
            raise ValueError(f"invalid minute in {filename}: {line}")
        if stamp in seen_timestamps:
            counts["extra_exact_minute_rows"] += 1
        seen_timestamps.add(stamp)
        angle, velocity = _quantity(direction), _quantity(speed)
        direction_valid = math.isfinite(angle) and 0 <= angle <= 360
        speed_valid = math.isfinite(velocity) and 0 <= velocity < 99
        counts["invalid_direction_rows"] += not direction_valid
        counts["variable_direction_rows"] += direction.upper() in VARIABLE_CODES
        counts["invalid_speed_rows"] += not speed_valid
        if not (direction_valid and speed_valid):
            counts["discarded_wind_rows"] += 1
            continue
        counts["valid_wind_rows"] += 1
        slot = _hour(*stamp[:-1])
        current = selected.get(slot)
        if current is not None:
            counts["extra_valid_hour_rows"] += 1
        if current is None or stamp[-1] > current[0]:
            selected[slot] = stamp[-1], _wind_components(angle, velocity), velocity == 0
    assert counts["valid_wind_rows"] - counts["extra_valid_hour_rows"] == len(selected)
    assert counts["rows"] == counts["valid_wind_rows"] + counts["discarded_wind_rows"] + counts["off_year_rows"]
    info = {"url": url, "sha256": hashlib.sha256(data).hexdigest(), "gzip_bytes": len(data), **dict(counts),
            "expected_hours": _hour(year + 1) - _hour(year), "selected_valid_hours": len(selected),
            "selected_minutes": dict(sorted(Counter(item[0] for item in selected.values()).items())),
            "selected_calm_hours": sum(item[2] for item in selected.values())}
    return selected, info


def _windows(observations, first_year, end_year):
    first, end = _hour(first_year), _hour(end_year)
    start = ((first + LENGTH - 1) // LENGTH) * LENGTH
    candidates = range(start, end - LENGTH + 1, LENGTH)
    output = []
    for beginning in candidates:
        values = [observations.get(hour) for hour in range(beginning, beginning + LENGTH)]
        if all(value is not None for value in values):
            output.append((beginning, [value[1] for value in values]))
    return output, len(candidates)


def load_development(cache=CACHE):
    return _load_cohorts(cache, SPLITS, _read_archive)


def _load_cohorts(cache, splits, read_archive):
    records = {split: [] for split in splits}
    cohorts = {split: {} for split in splits}
    files = {}
    for station in STATIONS:
        for split, (left, right) in splits.items():
            obs = {}
            for year in range(left, right):
                selected, files[f"{station}h{year}.txt.gz"] = read_archive(cache, station, year)
                assert obs.keys().isdisjoint(selected)
                obs.update(selected)
            samples, candidates = _windows(obs, left, right)
            records[split].extend((start, station, data) for start, data in samples)
            counts = Counter(str(GRID_EPOCH + np.timedelta64(start, "h"))[:4] for start, _ in samples)
            cohorts[split][station] = {"expected_hours": _hour(right) - _hour(left), "selected_valid_hours": len(obs),
                                       "candidate_windows": candidates, "eligible_windows": len(samples),
                                       "dropped_windows": candidates - len(samples), "windows_by_start_year": dict(counts)}
    split_data = {}
    for split, sampled in records.items():
        sampled.sort(key=lambda row: row[:2])
        starts = np.asarray([row[0] for row in sampled], dtype="timedelta64[h]") + GRID_EPOCH
        windows = np.asarray([row[2] for row in sampled], dtype=np.float32).reshape(-1, LENGTH, 2)
        split_data[split] = {"windows": torch.from_numpy(windows), "stations": np.asarray([row[1] for row in sampled]),
                             "starts_utc": starts, "months": starts.astype("datetime64[M]").astype(str)}
    audit = {"archive_root": ARCHIVE_ROOT, "stations": list(STATIONS), "chronology": {key: list(value) for key, value in splits.items()},
             "reserved_years": list(RESERVED_YEARS), "grid_anchor_utc": "2012-01-01T00:00:00Z", "window_hours": LENGTH,
             "wind_components": ["eastward_m_s", "northward_m_s"],
             "cohorts": cohorts, "eligible_totals": {key: len(value["windows"]) for key, value in split_data.items()},
             "files": files}
    return split_data, audit


def main():
    download_development()
    _, audit = load_development()
    assert np.allclose([_wind_components(direction, 2) for direction in (0, 90, 180, 270, 360)],
                       [(0, -2), (-2, 0), (0, 2), (2, 0), (0, -2)], atol=1e-14)
    AUDIT.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(audit["eligible_totals"])
    print(AUDIT)


if __name__ == "__main__":
    main()
