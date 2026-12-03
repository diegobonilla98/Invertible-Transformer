import csv
import hashlib
import io
import json
import os
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp" / "data" / "cross_site_prsa_501" / "uci_501.zip"
OUTPUT = Path(__file__).parent / "results" / "cross_site_prsa_eligibility.json"
URL = "https://archive.ics.uci.edu/static/public/501/beijing%2Bmulti%2Bsite%2Bair%2Bquality%2Bdata.zip"
DATASET = "https://doi.org/10.24432/C5RK5G"
SOURCE_SHA256 = "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
INNER_ARCHIVE = "PRSA2017_Data_20130301-20170228.zip"
MEMBER_STEM = "PRSA_Data_20130301-20170228/PRSA_Data_"
MEMBER_SUFFIX = "_20130301-20170228.csv"
FIELDS = ("No", "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP",
          "PRES", "DEWP", "RAIN", "wd", "WSPM", "station")
CHANNELS = ("PM2.5", "SO2", "NO2", "O3")
FIT_SITES = ("Aotizhongxin", "Guanyuan", "Gucheng", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu")
UNSEEN_DEVELOPMENT_SITES = ("Changping", "Dongsi")
RESERVE_SITES = ("Dingling", "Huairou", "Wanshouxigong")
ANCHOR = "2013-03-01T00"
DEVELOPMENT_START = "2015-03-01T00"
RESERVE_START = "2016-03-01T00"
END = "2017-03-01T00"
OPEN_PARTS = {
    "train": (ANCHOR, DEVELOPMENT_START, FIT_SITES),
    "development_seen": (DEVELOPMENT_START, RESERVE_START, FIT_SITES),
    "development_unseen": (DEVELOPMENT_START, RESERVE_START, UNSEEN_DEVELOPMENT_SITES),
}
RESERVE_PARTS = {
    "future_seen": (RESERVE_START, END, FIT_SITES),
    "future_unseen": (RESERVE_START, END, RESERVE_SITES),
}
LENGTHS = (64, 128)
TRAIN_JITTER_SEEDS = (49101, 49102, 49103, 49104)
DEVELOPMENT_JITTER_SEED = 49111
FUTURE_JITTER_SEEDS = {"future_seen": 49121, "future_unseen": 49122}
JITTER_HALF_WIDTH = 0.5


def verified_archive(path=CACHE):
    path = Path(path)
    if path.is_file():
        payload = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as source:
            payload = source.read()
        if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
            raise ValueError("the official Beijing archive changed from the fixed source")
        path.parent.mkdir(parents=True, exist_ok=True)
        pending = path.with_suffix(".part")
        pending.write_bytes(payload)
        os.replace(pending, path)
    if hashlib.sha256(payload).hexdigest() != SOURCE_SHA256:
        raise ValueError("the cached Beijing archive disagrees with the fixed source")
    return payload


def hours_after_anchor(raw_date):
    stamp = datetime(*raw_date)
    base = datetime.fromisoformat(ANCHOR)
    return int((stamp - base).total_seconds() // 3_600)


def hour_index(label):
    return int((np.datetime64(label, "h") - np.datetime64(ANCHOR, "h")).astype(np.int64))


def labeled_lines(stream, site):
    header = tuple(next(csv.reader([next(stream).decode("ascii")])))
    if header != FIELDS:
        raise ValueError(f"{site}: unexpected station CSV schema")
    previous = -1
    last = hour_index(END)
    for line in stream:
        parts = line.split(b",", 5)
        if len(parts) != 6:
            raise ValueError(f"{site}: malformed timestamp prefix")
        index = hours_after_anchor(tuple(int(piece.strip(b' "')) for piece in parts[1:5]))
        if not previous < index < last:
            raise ValueError(f"{site}: duplicate, unordered or out-of-period archive label")
        previous = index
        yield index, line


def decode_concentrations(line, site):
    row = next(csv.reader([line.decode("ascii")]))
    if len(row) != len(FIELDS) or row[-1] != site:
        raise ValueError(f"{site}: data row disagrees with its station member")
    values = []
    for channel in CHANNELS:
        value = row[FIELDS.index(channel)].strip()
        number = float(value) if value not in ("", "NA") else np.nan
        values.append(number if np.isfinite(number) and number >= 0 else np.nan)
    return values


def read_open_member(stream, site):
    if site not in (*FIT_SITES, *UNSEEN_DEVELOPMENT_SITES):
        raise ValueError("prospective site data are unavailable to the development loader")
    stop = hour_index(RESERVE_START)
    opening = 0 if site in FIT_SITES else hour_index(DEVELOPMENT_START)
    values = np.full((stop, len(CHANNELS)), np.nan, dtype=np.float64)
    present = np.zeros(stop, dtype=bool)
    counts = {"parsed": 0, "predevelopment_excluded": 0, "future_hashed_only": 0}
    hold = hashlib.sha256()
    for index, line in labeled_lines(stream, site):
        if index >= stop:
            hold.update(line)
            counts["future_hashed_only"] += 1
            continue
        if index < opening:
            counts["predevelopment_excluded"] += 1
            continue
        values[index] = decode_concentrations(line, site)
        present[index] = True
        counts["parsed"] += 1
    return values, present, counts | {"future_raw_line_sha256": hold.hexdigest()}


def directory_and_open_data(path=CACHE):
    payload = verified_archive(path)
    with ZipFile(io.BytesIO(payload)) as outer:
        nested_payload = outer.read(INNER_ARCHIVE)
    sites = {*FIT_SITES, *UNSEEN_DEVELOPMENT_SITES, *RESERVE_SITES}
    records, present, routing, metadata = {}, {}, {}, {}
    with ZipFile(io.BytesIO(nested_payload)) as inner:
        expected = {f"{MEMBER_STEM}{site}{MEMBER_SUFFIX}" for site in sites}
        csv_names = [name for name in inner.namelist() if name.endswith(".csv")]
        if set(csv_names) != expected or len(csv_names) != len(expected):
            raise ValueError("official Beijing station membership differs from the fixed design")
        for site in sorted(sites):
            member = inner.getinfo(f"{MEMBER_STEM}{site}{MEMBER_SUFFIX}")
            metadata[site] = {"member": member.filename, "crc32": f"{member.CRC:08x}",
                              "bytes": member.file_size, "compressed_bytes": member.compress_size}
            if site in RESERVE_SITES:
                routing[site] = {"payload_opened": False, "member_directory_inspected": True}
                continue
            with inner.open(member) as stream:
                records[site], present[site], routing[site] = read_open_member(stream, site)
                routing[site]["payload_opened"] = True
    hashes = {"outer_bytes": len(payload), "outer_sha256": hashlib.sha256(payload).hexdigest(),
              "nested_bytes": len(nested_payload), "nested_sha256": hashlib.sha256(nested_payload).hexdigest()}
    return records, present, metadata, routing, hashes


def collect_windows(data, present, start, end, sites, length):
    first, last = hour_index(start), hour_index(end)
    starts = np.arange(first + (-first) % length, last - length + 1, length)
    grid = starts[:, None] + np.arange(length)
    windows, subjects, times = [], [], []
    summary = {}
    for site in sites:
        values = data[site]
        candidate = values[grid]
        eligible = np.isfinite(candidate).all(axis=(-1, -2))
        windows.append(candidate[eligible])
        subjects.extend([site] * int(eligible.sum()))
        times.extend(starts[eligible].tolist())
        interval = values[first:last]
        summary[site] = {"candidate_windows": len(starts), "eligible_windows": int(eligible.sum()),
                         "hours": last - first, "source_slots_present": int(present[site][first:last].sum()),
                         "joint_valid_hours": int(np.isfinite(interval).all(axis=1).sum()),
                         "channel_invalid_hours": (~np.isfinite(interval)).sum(axis=0).tolist()}
    concatenated = np.concatenate(windows, axis=0)
    labels = np.asarray(subjects, dtype=str)
    time_ids = np.asarray(times, dtype=np.int64)
    order = np.lexsort((labels, time_ids))
    civil_hour = np.datetime64(ANCHOR, "h") + time_ids[order].astype("timedelta64[h]")
    cohort = {"windows": torch.from_numpy(concatenated[order]), "station": labels[order], "start": civil_hour,
              "months": civil_hour.astype("datetime64[M]").astype(str)}
    details = {"eligible_windows": len(times), "distinct_time_blocks": len(np.unique(time_ids)),
               "per_site": summary, "start_on_lattice": str(np.datetime64(ANCHOR, "h") + np.timedelta64(int(starts[0]), "h"))}
    return cohort, details


def load_development(length=LENGTHS[0], cache=CACHE):
    if length not in LENGTHS:
        raise ValueError("use one of the two frozen cross-site window lengths")
    records, present, _, _, _ = directory_and_open_data(cache)
    return {name: collect_windows(records, present, start, end, sites, length)[0]
            for name, (start, end, sites) in OPEN_PARTS.items()}


def jitter(windows, seed):
    values = windows.detach().cpu().double()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = 2 * torch.rand(values.shape, dtype=torch.float64, generator=generator) - 1
    return values + JITTER_HALF_WIDTH * noise


def exact_window_digests(windows):
    return {hashlib.sha256(np.ascontiguousarray(window, dtype="<f8").tobytes()).hexdigest()
            for window in windows.numpy()}


class PhysicalConcentrationChart:
    def __init__(self, scales):
        self.scales = torch.as_tensor(scales, dtype=torch.float64)
        if self.scales.shape != (len(CHANNELS),) or not torch.isfinite(self.scales).all() or not (self.scales > 0).all():
            raise ValueError("the physical chart requires one finite positive scale per pollutant")

    @classmethod
    def fit(cls, training_windows):
        data = training_windows.detach().cpu().double().flatten(0, -2)
        return cls(data.median(dim=0).values.clamp_min(1))

    def forward(self, physical):
        physical = physical.double()
        scales = self.scales.to(physical)
        return (physical / scales).asinh(), -torch.hypot(physical, scales).log().sum(dim=(-2, -1))

    def inverse(self, charted):
        charted = charted.double()
        scales = self.scales.to(charted)
        physical = scales * charted.sinh()
        return physical, torch.hypot(physical, scales).log().sum(dim=(-2, -1))


def screen(cache=CACHE):
    records, present, metadata, routing, hashes = directory_and_open_data(cache)
    results = {}
    for length in LENGTHS:
        cohorts, counts = {}, {}
        for name, (start, end, sites) in OPEN_PARTS.items():
            cohorts[name], counts[name] = collect_windows(records, present, start, end, sites, length)
        train = cohorts["train"]
        cutoff = np.datetime64(DEVELOPMENT_START, "h")
        if not ((train["start"] + np.timedelta64(length, "h") <= cutoff).all()
                and set(train["station"]) == set(FIT_SITES)
                and set(train["station"]).isdisjoint(cohorts["development_unseen"]["station"])):
            raise ValueError("chronological and site separation did not reproduce")
        chart = PhysicalConcentrationChart.fit(jitter(train["windows"], TRAIN_JITTER_SEEDS[0]))
        seen_starts = cohorts["development_seen"]["start"]
        unseen_starts = cohorts["development_unseen"]["start"]
        fingerprints = {name: exact_window_digests(cell["windows"]) for name, cell in cohorts.items()}
        identical = {
            "train_and_development_seen": len(fingerprints["train"] & fingerprints["development_seen"]),
            "train_and_development_unseen": len(fingerprints["train"] & fingerprints["development_unseen"]),
            "development_seen_and_unseen": len(fingerprints["development_seen"] & fingerprints["development_unseen"]),
        }
        results[length] = {"cells": counts, "train_only_asinh_scales_ug_m3": chart.scales.tolist(),
                           "exact_duplicate_window_contents_by_cross_cell_pair": identical,
                           "development_common_starts_at_least_one_site_per_cell": len(np.intersect1d(seen_starts, unseen_starts))}
    return {"dataset": DATASET, "source_url": URL, "license": "CC BY 4.0", "archive": hashes, "members": metadata,
            "routing": routing, "channels_in_tensor_order": CHANNELS, "units": "ug/m^3",
            "partitions_parsed": OPEN_PARTS, "prospective_partitions": RESERVE_PARTS, "fixed_grid_anchor": ANCHOR,
            "jitter_half_width_ug_m3": JITTER_HALF_WIDTH, "training_jitter_seeds": TRAIN_JITTER_SEEDS,
            "development_jitter_seed": DEVELOPMENT_JITTER_SEED, "future_jitter_seeds": FUTURE_JITTER_SEEDS,
            "results": results}


def main():
    audit = screen()
    OUTPUT.write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for length, records in audit["results"].items():
        print(length, {key: value["eligible_windows"] for key, value in records["cells"].items()}, flush=True)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
