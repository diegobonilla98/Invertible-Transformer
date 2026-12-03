import csv
import hashlib
import json
import math
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from urllib.request import urlopen
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "tmp" / "data" / "cross_site_naps_2021_2024"
OUTPUT = Path(__file__).parent / "results" / "cross_site_naps_eligibility.json"
CATALOGUE = "https://data-donnees.az.ec.gc.ca/api/file?path="
CATALOGUE_ROOT = "/air/monitor/national-air-pollution-surveillance-naps-program"
HOURLY = "ContinuousData-DonneesContinu/HourlyData-DonneesHoraires"
METADATA = "StationsNAPS-StationsSNPA.csv"
METADATA_PATH = f"{CATALOGUE_ROOT}/ProgramInformation-InformationProgramme/{METADATA}"
YEARS = (2021, 2022, 2023, 2024)
POLLUTANTS = ("PM25", "SO2", "NO2", "O3")
EXPECTED_UNITS = {"PM25": "µg/m3", "SO2": "ppb", "NO2": "ppb", "O3": "ppb"}
LENGTHS = (64, 128)
ANCHOR = np.datetime64("2021-01-01T00", "h")
UNSEEN_DEVELOPMENT_PROVINCES = ("ALBERTA",)
RESERVE_PROVINCES = ("BRITISH COLUMBIA", "QUEBEC")
MIN_WINDOWS = 36
MIN_MONTHS = 10
MIN_QUARTER_WINDOWS = 4
MIN_DISTANCE_KM = 100
MIN_FIT_SITES = 5
MIN_DEVELOPMENT_UNSEEN_SITES = 2
MIN_FUTURE_UNSEEN_SITES = 4
DECIMAL = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]{1,2})?\Z")
MISSING = re.compile(r"-9999?(?:\.0*)?(?:[eE][+-]?0+)?\Z")


def source_url(path):
    return CATALOGUE + quote(path, safe="")


def open_file(path, name):
    destination = CACHE / name
    url = source_url(path)
    if not destination.is_file():
        CACHE.mkdir(parents=True, exist_ok=True)
        pending = destination.with_suffix(".part")
        with urlopen(url, timeout=90) as response, pending.open("wb") as target:
            shutil.copyfileobj(response, target, 1024**2)
        os.replace(pending, destination)
    sha = hashlib.sha256()
    with destination.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            sha.update(chunk)
    return destination, {"official_url": url, "bytes": destination.stat().st_size, "sha256": sha.hexdigest()}


def concentration_file(year, pollutant):
    file = f"{pollutant}_{year}.csv"
    return open_file(f"{CATALOGUE_ROOT}/Data-Donnees/{year}/{HOURLY}/{file}", file)


def station_key(value):
    return str(int(value.strip())).zfill(6)


def metadata(path):
    holders = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(row for row in reader if row and row[0] == "NAPS_ID")
        keys = {value: index for index, value in enumerate(header)}
        for row in reader:
            if row and row[0] == "Identifiant_SNPA":
                continue
            if not row or not row[0].strip().isdigit():
                break
            station = station_key(row[0])
            if station in holders:
                raise ValueError(f"{station}: duplicate official station metadata row")
            city = row[keys["City"]].strip()
            province = row[keys["Province/Territory_EN"]].strip().upper()
            area = re.match(r"^\s*([0-9]{3})\.", row[keys["CMA/CA"]])
            offset = row[keys["Timezone_UTC"]].strip()
            lat, lon = row[keys["Latitude"]].strip(), row[keys["Longitude"]].strip()
            aliases = sorted({station_key(value) for value in re.findall(r"(?<![0-9])[0-9]{5,6}(?![0-9])",
                                                                       row[keys["Combined_Stations"]])})
            holders[station] = {"city": city, "province": province, "site_name": row[keys["Station_Name"]].strip(),
                                "metro": f"CMA:{area.group(1)}" if area else f"CITY:{province}:{city.upper()}",
                                "utc_offset_hours": float(offset) if offset else None,
                                "lat_lon": [float(lat), float(lon)] if lat and lon else None, "combined_site_ids": aliases}
    if not holders:
        raise ValueError("the official station catalogue did not yield station metadata")
    return holders


def day_header(reader, pollutant):
    units, generated, notes = None, None, []
    for row in reader:
        if not row:
            continue
        prefix = row[0].strip()
        if prefix.startswith("Pollutant//"):
            header = [field.split("//")[0].strip() for field in row]
            if units != EXPECTED_UNITS[pollutant] or len(notes) < 2 or not any("-999 denotes" in note for note in notes):
                raise ValueError("the official units or sentinel declaration changed")
            return header, {"reported_units": units, "archive_generation_label": generated, "metadata_notes": notes}
        if prefix.startswith("File generated"):
            generated = row[1].strip()
        elif prefix.startswith("Units"):
            units = row[1].strip().replace("μ", "µ")
        elif prefix.startswith("Note"):
            notes.append(row[1].strip())
    raise ValueError("the official hourly measurement header is absent")


def available_token(token):
    label = token.strip()
    if not label or label.lower() in ("na", "n/a", "nan", "null", "inf", "-inf", "+inf") or MISSING.fullmatch(label):
        return False
    if len(label) > 64 or not DECIMAL.fullmatch(label):
        raise ValueError("unexpected lexical type in a published measurement cell")
    return True


def mask_file(path, year, pollutant):
    days_in_year = int((np.datetime64(f"{year + 1}-01-01") - np.datetime64(f"{year}-01-01")).astype(np.int64))
    origin = np.datetime64(f"{year}-01-01", "D")
    grouped = {}
    represented = {}
    locations = {}
    duplicates = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header, public = day_header(reader, pollutant)
        station_i, date_i = header.index("NAPS ID"), header.index("Date")
        method_i = header.index("Method Code") if "Method Code" in header else None
        lat_i, lon_i = header.index("Latitude"), header.index("Longitude")
        hours = tuple(header.index(f"H{hour:02d}") for hour in range(1, 25))
        for row in reader:
            if not row or not any(row):
                continue
            if len(row) != len(header):
                raise ValueError(f"{path.name}: malformed station-day row length")
            station = station_key(row[station_i])
            method = row[method_i].strip() if method_i is not None else ""
            key = (station, method)
            day = int((np.datetime64(row[date_i].strip(), "D") - origin).astype(np.int64))
            if not 0 <= day < days_in_year:
                raise ValueError(f"{path.name}: timestamp outside its annual file")
            if key not in grouped:
                grouped[key] = np.zeros((days_in_year, 24), dtype=bool)
                represented[key] = set()
            coords = (row[lat_i].strip(), row[lon_i].strip())
            locations.setdefault(station, set()).add(coords)
            if day in represented[key]:
                grouped[key][day] = False
                duplicates += 1
                continue
            represented[key].add(day)
            grouped[key][day] = [available_token(row[index]) for index in hours]
    best = {}
    for (station, method), cells in sorted(grouped.items()):
        best.setdefault(station, {})
        best[station][method] = int(cells.sum())
    choices = {station: min(counts, key=lambda method: (-counts[method], method)) for station, counts in best.items()}
    return ({station: grouped[(station, method)].reshape(-1) for station, method in choices.items()}, choices, locations,
            public | {"stations": len(best), "stations_with_multiple_reported_methods": sum(len(ms) > 1 for ms in best.values()),
                      "ambiguous_duplicate_station_method_date_rows": duplicates})


def distance(lat_lon_a, lat_lon_b):
    lat_a, long_a = map(math.radians, lat_lon_a)
    lat_b, long_b = map(math.radians, lat_lon_b)
    angular = math.sin((lat_a - lat_b) / 2)**2 + math.cos(lat_a) * math.cos(lat_b) * math.sin((long_a - long_b) / 2)**2
    return 6371.0088 * 2 * math.asin(min(1.0, math.sqrt(angular)))


def alias_groups(stations):
    graph = {site: set(record["combined_site_ids"]) for site, record in stations.items()}
    for site, original in stations.items():
        for alias in original["combined_site_ids"]:
            graph.setdefault(alias, set()).add(site)
    aliases = {}
    for root in graph:
        if root in aliases:
            continue
        pending, component = [root], set()
        while pending:
            site = pending.pop()
            if site in component:
                continue
            component.add(site)
            pending.extend(graph[site] - component)
        for site in component:
            aliases[site] = min(component)
    return aliases


def utc_mask(local, offset):
    shifted = np.zeros_like(local)
    hours = int(offset)
    if hours <= 0:
        shifted[-hours:] = local[:len(local) + hours]
    else:
        shifted[:len(local) - hours] = local[hours:]
    return shifted


def get_window_counts(mask, year, length):
    annual_start = np.datetime64(f"{year}-01-01T00", "h")
    shift = int((annual_start - ANCHOR).astype(np.int64))
    offsets = np.arange((-shift) % length, len(mask) - length + 1, length)
    starts = offsets[mask[offsets[:, None] + np.arange(length)].all(axis=-1)]
    labels = (annual_start + starts.astype("timedelta64[h]")).astype("datetime64[M]")
    calendar = np.arange(np.datetime64(f"{year}-01", "M"), np.datetime64(f"{year + 1}-01", "M"), dtype="datetime64[M]")
    by_month = [int((labels == month).sum()) for month in calendar]
    return {"eligible_windows": len(starts), "candidate_windows": len(offsets), "months_occupied": sum(n > 0 for n in by_month),
            "windows_by_utc_month": dict(zip(calendar.astype(str), by_month, strict=True)),
            "windows_by_utc_quarter": [sum(by_month[index:index + 3]) for index in (0, 3, 6, 9)],
            "start_hour_offsets_sha256_le_i64": hashlib.sha256(starts.astype("<i8").tobytes()).hexdigest()}


def pass_floor(entry):
    return (entry["eligible_windows"] >= MIN_WINDOWS and entry["months_occupied"] >= MIN_MONTHS
            and min(entry["windows_by_utc_quarter"]) >= MIN_QUARTER_WINDOWS)


def cross_group_screen(sites, others, stations, aliases):
    kept, pruned = [], {}
    by_other = [stations[site] for site in others if stations[site]["lat_lon"] is not None]
    other_aliases = {aliases[site] for site in others}
    other_metros = {stations[site]["metro"] for site in others}
    for site in sites:
        record = stations[site]
        if aliases[site] in other_aliases or record["metro"] in other_metros:
            pruned[site] = "shared_combined_station_or_census_area"
        elif any(distance(record["lat_lon"], remote["lat_lon"]) < MIN_DISTANCE_KM for remote in by_other):
            pruned[site] = "within_100_km_of_another_partition_station_in_catalogue"
        else:
            kept.append(site)
    return kept, pruned


def within_group_screen(sites, stations, aliases):
    kept, pruned = [], {}
    metros, identifiers = set(), set()
    for site in sorted(sites):
        metro, identifier = stations[site]["metro"], aliases[site]
        if metro in metros or identifier in identifiers:
            pruned[site] = "duplicate_census_area_or_combined_station_group"
        else:
            kept.append(site)
            metros.add(metro)
            identifiers.add(identifier)
    return kept, pruned


def choose_panel(annual, stations):
    aliases = alias_groups(stations)
    fit_shell = tuple(site for site, item in stations.items() if item["province"] not in (
        *UNSEEN_DEVELOPMENT_PROVINCES, *RESERVE_PROVINCES))
    dev_shell = tuple(site for site, item in stations.items() if item["province"] in UNSEEN_DEVELOPMENT_PROVINCES)
    reserve_shell = tuple(site for site, item in stations.items() if item["province"] in RESERVE_PROVINCES)
    candidates = {
        "fit": [site for site in fit_shell if all(site in annual[year] and pass_floor(annual[year][site]["windows"][64])
                                                  for year in YEARS[:2])],
        "development_unseen": [site for site in dev_shell if site in annual[2023] and pass_floor(annual[2023][site]["windows"][64])],
        "future_unseen": [site for site in reserve_shell if site in annual[2024] and pass_floor(annual[2024][site]["windows"][64])],
    }
    shields = {"fit": (*dev_shell, *reserve_shell), "development_unseen": (*fit_shell, *reserve_shell),
               "future_unseen": (*fit_shell, *dev_shell)}
    selections, rejections = {}, {}
    for role, eligible in candidates.items():
        spatial, spatial_rejects = cross_group_screen(eligible, shields[role], stations, aliases)
        selections[role], intra_rejects = within_group_screen(spatial, stations, aliases)
        rejections[role] = spatial_rejects | intra_rejects
    success = (len(selections["fit"]) >= MIN_FIT_SITES and len(selections["development_unseen"]) >= MIN_DEVELOPMENT_UNSEEN_SITES
               and len(selections["future_unseen"]) >= MIN_FUTURE_UNSEEN_SITES
               and {stations[site]["province"] for site in selections["future_unseen"]} == set(RESERVE_PROVINCES))
    return selections, rejections, {role: len(items) for role, items in candidates.items()}, success


def read_year(year, station_metadata):
    paths = {}
    receipts = {}
    masks, methods, locations = {}, {}, {}
    for pollutant in POLLUTANTS:
        paths[pollutant], receipts[pollutant] = concentration_file(year, pollutant)
        masks[pollutant], methods[pollutant], locations[pollutant], profile = mask_file(paths[pollutant], year, pollutant)
        receipts[pollutant].update(profile)
    common = set.intersection(*(set(masks[pollutant]) for pollutant in POLLUTANTS))
    accepted, refused = {}, {}
    for site in sorted(common):
        record = station_metadata.get(site)
        if not record or record["lat_lon"] is None or record["utc_offset_hours"] is None:
            refused[site] = "missing_location_or_time_offset"
            continue
        offset = record["utc_offset_hours"]
        if int(offset) != offset:
            refused[site] = "noninteger_utc_offset"
            continue
        all_coords = set.union(*(locations[pollutant][site] for pollutant in POLLUTANTS))
        if any(not all(pair) or distance(tuple(map(float, pair)), record["lat_lon"]) > 0.5 for pair in all_coords):
            refused[site] = "published_location_differs_from_station_metadata"
            continue
        combined = {}
        for pollutant in POLLUTANTS:
            combined[pollutant] = utc_mask(masks[pollutant][site], offset)
        available = np.logical_and.reduce(tuple(combined.values()))
        accepted[site] = {"joint_utc_hours": int(available.sum()),
                          "valid_utc_hours_by_channel": {p: int(bits.sum()) for p, bits in combined.items()},
                          "mask_sha256": hashlib.sha256(np.packbits(available).tobytes()).hexdigest(),
                          "selected_methods": {p: methods[p][site] for p in POLLUTANTS},
                          "windows": {length: get_window_counts(available, year, length) for length in LENGTHS}}
    return accepted, refused, receipts


def screen():
    station_file, station_receipt = open_file(METADATA_PATH, METADATA)
    sites = metadata(station_file)
    annual, refused, files = {}, {}, {}
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {year: executor.submit(read_year, year, sites) for year in YEARS}
        for year in YEARS:
            annual[year], refused[year], files[year] = futures[year].result()
            print("NAPS station-year mask intersection", year, len(annual[year]), flush=True)
    selections, filters, count_candidates, success = choose_panel(annual, sites)
    cells = {
        "train": [(year, selections["fit"]) for year in YEARS[:2]],
        "development_seen": [(2023, selections["fit"])],
        "development_unseen": [(2023, selections["development_unseen"])],
        "future_seen": [(2024, selections["fit"])],
        "future_unseen": [(2024, selections["future_unseen"])],
    }
    totals = {}
    for name, periods in cells.items():
        totals[name] = {length: sum(annual[year][site]["windows"][length]["eligible_windows"]
                                   for year, group in periods for site in group if site in annual[year]) for length in LENGTHS}
    info = {site: sites[site] for selected in selections.values() for site in selected}
    return {"source": "Environment and Climate Change Canada / NAPS CWAQD",
            "license": "Open Government Licence - Canada", "station_catalogue": station_receipt, "source_files": files,
            "channels": POLLUTANTS, "years": YEARS, "lengths": LENGTHS, "anchor_utc": str(ANCHOR),
            "eligibility_floors": {"primary_windows": MIN_WINDOWS, "occupied_months": MIN_MONTHS,
                                   "windows_per_quarter": MIN_QUARTER_WINDOWS, "minimum_distance_km": MIN_DISTANCE_KM},
            "fixed_provinces": {"development_unseen": UNSEEN_DEVELOPMENT_PROVINCES, "future_unseen": RESERVE_PROVINCES},
            "coverage_only_candidates": count_candidates, "station_selections": selections, "selection_rejections": filters,
            "all_four_channel_eligible_site_years": annual, "multichannel_metadata_rejections": refused,
            "selected_site_metadata": info, "cells": cells, "complete_window_counts": totals,
            "passed_panel_readiness_gate": success, "numeric_concentrations_decoded": False}


def main():
    result = screen()
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.is_file() and json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(text):
        raise FileExistsError("the new screen differs from the saved evidence; preserve the old receipt")
    OUTPUT.write_text(text, encoding="utf-8")
    print({"eligible": result["passed_panel_readiness_gate"], "sites": result["station_selections"],
           "windows": result["complete_window_counts"], "receipt": str(OUTPUT)}, flush=True)


if __name__ == "__main__":
    main()
