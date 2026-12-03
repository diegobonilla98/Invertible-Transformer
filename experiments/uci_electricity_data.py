import calendar
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp" / "data" / "uci_electricity_321"
OUTPUT = Path(__file__).parent / "results" / "uci_electricity_eligibility_v1.json"
URL = "https://archive.ics.uci.edu/static/public/321/electricityloaddiagrams20112014.zip"
DATASET = "https://doi.org/10.24432/C58C86"
ARCHIVE = "electricityloaddiagrams20112014.zip"
MEMBER = "LD2011_2014.txt"
SPLITS = {"train": ("2011-01-01", "2013-01-01"), "development": ("2013-01-01", "2014-01-01")}
HOLD_FROM = "2014-01-01"
HOLD_UNTIL = "2015-01-01"
ANCHOR = np.datetime64("2011-01-01T00", "h")
LENGTHS = (128, 64)
PANEL_CAP = 128
MIN_POSITIVE = 0.95
JITTER_RELATIVE_HALF_WIDTH = 0.01
TRAIN_JITTER_SEEDS = (33017, 33018, 33019, 33020)
DEVELOPMENT_JITTER_SEED = 33029
CONFIRMATION_JITTER_SEED = 33043


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(cache=CACHE):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / ARCHIVE
    if not path.is_file():
        temporary = path.with_suffix(".part")
        with urlopen(URL, timeout=60) as source, temporary.open("wb") as target:
            shutil.copyfileobj(source, target, 1024**2)
        with ZipFile(temporary) as archive:
            archive.getinfo(MEMBER)
        temporary.replace(path)
    return path


def _route_source(archive_path, staging):
    files = {name: staging / f"{name}.csv" for name in SPLITS}
    development_start = SPLITS["development"][0].encode("ascii")
    hold_start = HOLD_FROM.encode("ascii")
    held = hashlib.sha256()
    receipts = {name: {"raw_rows": 0} for name in (*SPLITS, "confirmation")}
    previous = b""
    with ZipFile(archive_path) as archive, archive.open(MEMBER) as source, files["train"].open("wb") as train, files["development"].open("wb") as development:
        header = next(source)
        for stream in (train, development):
            stream.write(header)
        for line in source:
            key = line[:line.index(b";")].strip(b'"')
            if len(key) != 19 or key <= previous:
                raise ValueError(f"noncanonical or duplicate timestamp {key!r}")
            previous = key
            destination = "confirmation" if key[:10] >= hold_start else "development" if key[:10] >= development_start else "train"
            receipt = receipts[destination]
            stamp = key.decode("ascii")
            receipt.setdefault("first_raw_label", stamp)
            receipt["last_raw_label"] = stamp
            receipt["raw_rows"] += 1
            if destination == "confirmation":
                held.update(line)
            elif destination == "train":
                train.write(line)
            else:
                development.write(line)
        member = archive.getinfo(MEMBER)
    receipts["confirmation"]["raw_line_sha256"] = held.hexdigest()
    return files, receipts, {"member": MEMBER, "member_bytes": member.file_size, "member_crc32": f"{member.CRC:08x}"}


def _transition_days(first, end):
    output = []
    for year in range(first, end):
        for month in (3, 10):
            sundays = [week[calendar.SUNDAY] for week in calendar.Calendar().monthdayscalendar(year, month)]
            output.append(date(year, month, max(sundays)).isoformat())
    return output


def _hourly(path, split, meters=None):
    left, right = SPLITS[split]
    with path.open("r", encoding="ascii") as stream:
        header = stream.readline()
    fields = header.rstrip().split(";")
    if len(fields) != 371:
        raise ValueError("the UCI source must have one timestamp and 370 meter fields")
    chosen = None if meters is None else ["Unnamed: 0", *meters]
    data = pd.read_csv(path, sep=";", decimal=",", usecols=chosen)
    if data.columns[0] != "Unnamed: 0" or any(not name.startswith("MT_") for name in data.columns[1:]):
        raise ValueError("unexpected UCI meter or timestamp header")
    dates = pd.to_datetime(data.iloc[:, 0], format="%Y-%m-%d %H:%M:%S").to_numpy(dtype="datetime64[s]")
    start, stop = np.datetime64(left, "h"), np.datetime64(right, "h")
    hours = np.arange(start, stop, dtype="datetime64[h]")
    source_eligible = (dates > start) & (dates < stop)
    indices = ((dates[source_eligible] - start).astype(np.int64) - 15 * 60) // (15 * 60)
    if (((dates[source_eligible] - start).astype(np.int64) % (15 * 60)) != 0).any() or (np.diff(indices) <= 0).any():
        raise ValueError("UCI observations must use a unique increasing quarter-hour schedule")
    table = data.iloc[:, 1:]
    if meters is not None:
        table = table.loc[:, meters]
    selected = table.to_numpy(dtype=np.float64, copy=True)[source_eligible]
    invalid = ~np.isfinite(selected) | (selected < 0)
    selected[invalid] = np.nan
    values = np.full((len(hours) * 4, len(table.columns)), np.nan, dtype=np.float64)
    values[indices] = selected
    aggregate = values.reshape(len(hours), 4, -1).mean(axis=1).astype(np.float32)
    transition = _transition_days(int(left[:4]), int(right[:4]))
    calendar_eligible = ~np.isin(hours.astype("datetime64[D]"), np.asarray(transition, dtype="datetime64[D]"))
    aggregate[~calendar_eligible] = np.nan
    audit = {"raw_boundary_rows_embargoed": int((~source_eligible).sum()), "invalid_quarter_meter_values": int(invalid.sum()),
             "transition_days_removed": transition, "calendar_hours": len(hours), "removed_transition_hours": int((~calendar_eligible).sum()),
             "absent_quarter_rows_before_calendar_exclusion": int(len(hours) * 4 - len(indices))}
    return aggregate, hours, calendar_eligible, list(table.columns), audit


def _fit_panel(values, dates, valid_calendar, names):
    year = dates.astype("datetime64[Y]").astype(str)
    eligible = np.ones(len(names), dtype=bool)
    for season in sorted(set(year)):
        kept = (year == season) & valid_calendar
        eligible &= (np.isfinite(values[kept]) & (values[kept] > 0)).mean(axis=0) >= MIN_POSITIVE
    matching = np.flatnonzero(eligible)
    if len(matching) < 2:
        raise ValueError("the training activity rule yielded fewer than two meters")
    medians = np.nanmedian(values[:, matching], axis=0)
    ranked = matching[np.lexsort((np.asarray(names)[matching], medians))]
    selected_size = min(PANEL_CAP, len(ranked)) // 2 * 2
    if selected_size < len(ranked):
        ranked = ranked[np.rint(np.linspace(0, len(ranked) - 1, selected_size)).astype(np.int64)]
    return ranked, int(eligible.sum())


def _write_split(path, values, hours, meters, scales):
    pending = path.with_suffix(".part")
    with pending.open("wb") as output:
        np.savez_compressed(output, values=values, hours=hours, meters=np.asarray(meters), scales=scales)
    pending.replace(path)
    return {"sha256": _file_sha256(path), "bytes": path.stat().st_size}


def _load_cached(cache, split, length):
    with np.load(Path(cache) / f"{split}_hourly.npz", allow_pickle=False) as archive:
        values, hours, meters, scales = (archive[field] for field in ("values", "hours", "meters", "scales"))
    start = int((hours[0] - ANCHOR).astype(np.int64))
    pairs = meters.reshape(-1, 2)
    names = np.asarray([f"{a}/{b}" for a, b in pairs])
    windows, window_pair, window_start = [], [], []
    first = (-start) % length
    possible = range(first, len(hours) - length + 1, length)
    for index in possible:
        blocks = values[index:index + length].reshape(length, len(pairs), 2).transpose(1, 0, 2)
        complete = np.isfinite(blocks).all(axis=(1, 2))
        windows.extend(blocks[complete])
        window_pair.extend(np.flatnonzero(complete))
        window_start.extend([hours[index]] * int(complete.sum()))
    pair_index = np.asarray(window_pair, dtype=np.int64)
    starts = np.asarray(window_start, dtype="datetime64[h]")
    data = {"windows": torch.from_numpy(np.asarray(windows, dtype=np.float32).reshape(-1, length, 2)),
            "pair_ids": names[pair_index], "pair_index": pair_index, "starts_local": starts,
            "months": starts.astype("datetime64[M]").astype(str), "meters": pairs,
            "median_training_kw": scales.reshape(-1, 2)}
    diagnostics = {"eligible_windows": len(starts), "candidate_pair_windows": len(possible) * len(pairs),
                   "eligible_unique_time_blocks": len(np.unique(starts)), "pairs": len(pairs)}
    return data, diagnostics


def load_development(cache=CACHE, *, length=LENGTHS[0]):
    if length not in LENGTHS:
        raise ValueError("use one of the registered sequence lengths")
    return {name: _load_cached(cache, name, length)[0] for name in SPLITS}


def jitter(cohort, seed):
    observations = cohort["windows"].detach().cpu().double()
    widths = JITTER_RELATIVE_HALF_WIDTH * torch.from_numpy(cohort["median_training_kw"][cohort["pair_index"]]).double()
    random = torch.Generator(device="cpu").manual_seed(seed)
    noise = 2 * torch.rand(observations.shape, dtype=torch.float64, generator=random) - 1
    return (observations + noise * widths[:, None, :]).float()


def partition_archive(cache=CACHE):
    cache = Path(cache)
    archive_path = download_archive(cache)
    with TemporaryDirectory(dir=cache) as directory:
        paths, receipts, member = _route_source(archive_path, Path(directory))
        train, train_dates, mask, available, train_audit = _hourly(paths["train"], "train")
        matched, count = _fit_panel(train, train_dates, mask, available)
        meters = [available[index] for index in matched]
        train = train[:, matched]
        scales = np.nanmedian(train, axis=0)
        development, dev_dates, _, actual, dev_audit = _hourly(paths["development"], "development", meters)
        if actual != meters:
            raise ValueError("development meter ordering differs from training")
        cache_receipts = {
            "train": _write_split(cache / "train_hourly.npz", train, train_dates, meters, scales),
            "development": _write_split(cache / "development_hourly.npz", development, dev_dates, meters, scales),
        }
    audit = {"dataset": DATASET, "source_url": URL, "archive_sha256": _file_sha256(archive_path),
             "archive_bytes": archive_path.stat().st_size, **member, "splits": SPLITS,
             "confirmation_intended": [HOLD_FROM, HOLD_UNTIL], "partitions": receipts, "panel": {
                 "train_only_eligible_meters": count, "minimum_positive_hour_fraction_per_training_year": MIN_POSITIVE,
                 "selected_meters": meters, "selected_median_training_kw": scales.tolist()},
             "units": "hourly average kW", "time_grid": "published Portuguese civil labels with 15-minute right-end convention",
             "evaluated_lengths": list(LENGTHS), "cache_receipts": cache_receipts,
             "development_to_training_median_kw_ratio_quantiles": np.quantile(
                 np.nanmedian(development, axis=0) / scales, (0, 0.25, 0.5, 0.75, 1)).tolist(),
             "continuous_jitter": {"relative_half_width": JITTER_RELATIVE_HALF_WIDTH,
                                   "training_seeds": list(TRAIN_JITTER_SEEDS), "development_seed": DEVELOPMENT_JITTER_SEED,
                                   "confirmation_seed": CONFIRMATION_JITTER_SEED},
             "cohorts": {}}
    for name, state, report in (("train", train, train_audit), ("development", development, dev_audit)):
        finite = np.isfinite(state)
        audit["cohorts"][name] = report | {
            "valid_hour_meter_values": int(finite.sum()), "zero_hour_meter_values": int((state == 0).sum()),
            "hourly_cache_shape": list(state.shape),
            "eligibility_by_length": {length: _load_cached(cache, name, length)[1] for length in LENGTHS}}
    return audit


def main():
    audit = partition_archive()
    OUTPUT.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, detail in audit["cohorts"].items():
        print(label, detail["eligibility_by_length"])
    print(OUTPUT)


if __name__ == "__main__":
    main()
