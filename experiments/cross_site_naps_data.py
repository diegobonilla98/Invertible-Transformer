import csv
import hashlib
import io
import json

import numpy as np
import torch

from experiments import cross_site_naps_screen as screen


OPEN_CELLS = ("train", "development_seen", "development_unseen")
FUTURE_CELLS = ("future_seen", "future_unseen")
NATIVE_UNITS = ("µg/m³", "ppb", "ppb", "ppb")
JITTER_HALF_WIDTH = (0.5, 0.1, 0.5, 0.5)
TRAIN_JITTER = (50701, 50702, 50703, 50704)
EVALUATION_JITTER = {"development_seen": 50711, "development_unseen": 50712,
                     "future_seen": 50721, "future_unseen": 50722}


def receipt():
    raw = screen.OUTPUT.read_bytes()
    value = json.loads(raw)
    if (not value["passed_panel_readiness_gate"] or value["numeric_concentrations_decoded"]
            or tuple(value["channels"]) != screen.POLLUTANTS or tuple(value["years"]) != screen.YEARS
            or tuple(value["lengths"]) != screen.LENGTHS or value["anchor_utc"] != str(screen.ANCHOR)):
        raise ValueError("the ECCC data receipt does not match the fixed mask-only panel")
    groups = value["station_selections"]
    fit, dev, reserve = (groups[name] for name in ("fit", "development_unseen", "future_unseen"))
    expected_cells = {"train": [[2021, fit], [2022, fit]], "development_seen": [[2023, fit]],
                      "development_unseen": [[2023, dev]], "future_seen": [[2024, fit]],
                      "future_unseen": [[2024, reserve]]}
    metadata = value["selected_site_metadata"]
    all_sites = fit + dev + reserve
    held_provinces = (*screen.UNSEEN_DEVELOPMENT_PROVINCES, *screen.RESERVE_PROVINCES)
    if (expected_cells != value["cells"] or len(all_sites) != len(set(all_sites)) or set(metadata) != set(all_sites)
            or any(metadata[site]["province"] in held_provinces for site in fit)
            or any(metadata[site]["province"] not in screen.UNSEEN_DEVELOPMENT_PROVINCES for site in dev)
            or {metadata[site]["province"] for site in reserve} != set(screen.RESERVE_PROVINCES)):
        raise ValueError("the NAPS receipt has an inconsistent station partition")
    return value, hashlib.sha256(raw).hexdigest()


def values_on_grid(payload, filename, year, pollutant, allowlisted_methods):
    origin = np.datetime64(f"{year}-01-01", "D")
    days = int((np.datetime64(f"{year + 1}-01-01", "D") - origin).astype(np.int64))
    values = {site: np.full((days, 24), np.nan, dtype=np.float64) for site in allowlisted_methods}
    seen_days = {site: set() for site in allowlisted_methods}
    with io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header, _ = screen.day_header(reader, pollutant)
        station_i, date_i = header.index("NAPS ID"), header.index("Date")
        method_i = header.index("Method Code") if "Method Code" in header else None
        columns = tuple(header.index(f"H{hour:02d}") for hour in range(1, 25))
        for row in reader:
            if not row or not any(row):
                continue
            if len(row) != len(header):
                raise ValueError(f"{filename}: malformed station-day row length")
            site = screen.station_key(row[station_i])
            if site not in allowlisted_methods:
                continue
            method = row[method_i].strip() if method_i is not None else ""
            if method != allowlisted_methods[site]:
                continue
            day = int((np.datetime64(row[date_i].strip(), "D") - origin).astype(np.int64))
            if not 0 <= day < days:
                raise ValueError(f"{filename}: timestamp outside its annual file")
            if day in seen_days[site]:
                values[site][day] = np.nan
            else:
                seen_days[site].add(day)
                values[site][day] = [float(row[index]) if screen.available_token(row[index]) else np.nan
                                     for index in columns]
    return {site: annual.reshape(-1) for site, annual in values.items()}


def shift_values_utc(local, offset):
    shifted = np.full_like(local, np.nan)
    hours = int(offset)
    if hours <= 0:
        shifted[-hours:] = local[:len(local) + hours]
    else:
        shifted[:len(local) - hours] = local[hours:]
    return shifted


def _selected_values(year, sites, manifest):
    if not sites:
        return {}
    records = manifest["all_four_channel_eligible_site_years"][str(year)]
    locations = manifest["selected_site_metadata"]
    channels = {}
    for physical in screen.POLLUTANTS:
        path, observed = screen.concentration_file(year, physical)
        expected = manifest["source_files"][str(year)][physical]
        if any(observed[key] != expected[key] for key in ("official_url", "bytes", "sha256")):
            raise ValueError(f"{physical} {year}: source changed after the availability screen")
        payload = path.read_bytes()
        if len(payload) != expected["bytes"] or hashlib.sha256(payload).hexdigest() != expected["sha256"]:
            raise ValueError(f"{physical} {year}: bytes changed after source verification")
        chosen = {site: records[site]["selected_methods"][physical] for site in sites}
        channels[physical] = values_on_grid(payload, path.name, year, physical, chosen)
    cohort = {}
    for site in sites:
        aligned = np.stack([shift_values_utc(channels[pollutant][site], locations[site]["utc_offset_hours"])
                            for pollutant in screen.POLLUTANTS], axis=-1)
        valid = np.isfinite(aligned)
        joint = valid.all(axis=-1)
        profile = records[site]
        if (hashlib.sha256(np.packbits(joint).tobytes()).hexdigest() != profile["mask_sha256"]
                or int(joint.sum()) != profile["joint_utc_hours"]
                or any(int(valid[:, index].sum()) != profile["valid_utc_hours_by_channel"][pollutant]
                       for index, pollutant in enumerate(screen.POLLUTANTS))):
            raise ValueError(f"{year} {site}: physical observations do not reproduce the pretraining availability mask")
        cohort[site] = aligned
    return cohort


def assemble_cell(annual, intervals, manifest, length):
    windows, labels, starts = [], [], []
    for year, sites in intervals:
        year_start = np.datetime64(f"{year}-01-01T00", "h")
        offset = int((year_start - screen.ANCHOR).astype(np.int64))
        for site in sites:
            values = annual.get(year, {}).get(site)
            if values is None:
                continue
            indices = np.arange((-offset) % length, len(values) - length + 1, length)
            grid = indices[:, None] + np.arange(length)
            window = values[grid]
            use = np.isfinite(window).all(axis=(1, 2))
            ordering = indices[use]
            registration = manifest["all_four_channel_eligible_site_years"][str(year)][site]["windows"][str(length)]
            tag = hashlib.sha256(ordering.astype("<i8").tobytes()).hexdigest()
            if len(ordering) != registration["eligible_windows"] or tag != registration["start_hour_offsets_sha256_le_i64"]:
                raise ValueError(f"{year} {site}: decoded windows differ from the frozen mask lattice")
            windows.extend(window[use])
            starts.extend(year_start + ordering.astype("timedelta64[h]"))
            labels.extend([site] * len(ordering))
    timestamps = np.asarray(starts, dtype="datetime64[h]")
    stations = np.asarray(labels, dtype=str)
    order = np.lexsort((stations, timestamps))
    return {"windows": torch.from_numpy(np.asarray(windows, dtype=np.float64).reshape(-1, length, len(NATIVE_UNITS))[order]),
            "station": stations[order], "start": timestamps[order],
            "months": timestamps[order].astype("datetime64[M]").astype(str)}


def _assemble_selected(cells, manifest, length):
    if length not in screen.LENGTHS:
        raise ValueError("use a registered NAPS window length")
    required = {}
    for cell in cells:
        for year, sites in manifest["cells"][cell]:
            required.setdefault(year, set()).update(sites)
    by_year = {year: _selected_values(year, sorted(sites & set(manifest["all_four_channel_eligible_site_years"][str(year)])),
                                      manifest) for year, sites in sorted(required.items())}
    cohorts = {cell: assemble_cell(by_year, manifest["cells"][cell], manifest, length) for cell in cells}
    if any(len(part["windows"]) != manifest["complete_window_counts"][cell][str(length)] for cell, part in cohorts.items()):
        raise ValueError("decoded partitions do not have their fixed eligible-window counts")
    return cohorts


def load_development(length=64):
    manifest, _ = receipt()
    if any(year >= 2024 for cell in OPEN_CELLS for year, _ in manifest["cells"][cell]):
        raise PermissionError("development contains an unauthorized prospective year")
    return _assemble_selected(OPEN_CELLS, manifest, length)


def jitter(windows, seed):
    values = windows.detach().cpu().double()
    width = values.new_tensor(JITTER_HALF_WIDTH)
    random = torch.Generator(device="cpu").manual_seed(seed)
    noise = 2 * torch.rand(values.shape, dtype=torch.float64, generator=random) - 1
    return values + noise * width
