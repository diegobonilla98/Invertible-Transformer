import hashlib
import io
import json

import numpy as np

from experiments import cross_site_naps_confirmation as confirmation
from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_fit as study
from experiments import cross_site_naps_screen as screen
from experiments.cross_site_prsa_replay import check_summary, close, digest, require, valid_sha


OUTPUT = study.OUTPUT / "confirmation_replay.json"


def parse_windows(value, cell, length, manifest):
    year, sites = manifest["cells"][cell][0]
    start = np.datetime64(f"{year}-01-01T00", "h")
    end = np.datetime64(f"{year + 1}-01-01T00", "h")
    names = np.asarray(value["station"], dtype=str)
    times = np.asarray(value["start"], dtype="datetime64[h]")
    months = np.asarray(value["months"], dtype=str)
    count = manifest["complete_window_counts"][cell][str(length)]
    require(len(names) == count and times.shape == names.shape == months.shape, f"N{length} {cell} window total")
    keys = list(zip(value["start"], value["station"], strict=True))
    require(keys == sorted(set(keys)) and set(names) <= set(sites), f"N{length} {cell} registered window order")
    require(np.all(times >= start) and np.all(times + np.timedelta64(length, "h") <= end)
            and np.all((times - screen.ANCHOR).astype(np.int64) % length == 0)
            and np.array_equal(months, times.astype("datetime64[M]").astype(str)), f"N{length} {cell} UTC geometry")
    require(value["jitter_seed"] == data.EVALUATION_JITTER[cell]
            and all(valid_sha(value[name]) for name in ("raw_sha256_le_f64", "jittered_sha256_le_f64")),
            f"N{length} {cell} jitter and source digest tags")
    eligible = manifest["all_four_channel_eligible_site_years"][str(year)]
    report = {}
    calendar = [f"{year}-{month:02}" for month in range(1, 13)]
    for site in sites:
        present = names == site
        offsets = (times[present] - start).astype("<i8")
        per_month = {month: int(np.count_nonzero(months[present] == month)) for month in calendar}
        quarters = [sum(list(per_month.values())[first:first + 3]) for first in (0, 3, 6, 9)]
        site_profile = {"eligible_windows": len(offsets), "months_occupied": sum(bool(n) for n in per_month.values()),
                        "windows_by_utc_quarter": quarters}
        if site in eligible:
            expected = eligible[site]["windows"][str(length)]
            require(all(expected[key] == observed for key, observed in site_profile.items())
                    and per_month == expected["windows_by_utc_month"]
                    and hashlib.sha256(offsets.tobytes()).hexdigest() == expected["start_hour_offsets_sha256_le_i64"],
                    f"N{length} {cell} {site} pinned mask-derived starts")
        else:
            require(not len(offsets), f"N{length} {cell} {site} unavailable site-year")
        report[site] = site_profile
    probes = np.asarray(value["closure_positions"], dtype=np.int64)
    distinct, first, repeats = np.unique(times, return_index=True, return_counts=True)
    chosen = np.linspace(0, len(distinct) - 1, min(24, len(distinct)), dtype=np.int64)
    expected_probes = first[chosen] + (11 + 17 * np.arange(len(chosen))) % repeats[chosen]
    require(np.array_equal(probes, expected_probes), f"N{length} {cell} closure fixture positions")
    return names, months, report


def audit_numerics(row, label):
    state = ("physical_relative", "latent_absolute", "calibrated_absolute")
    logdet = ("physical_logdet", "latent_logdet")
    require(set(row) == {*state, *logdet, "closure_pass"}
            and all(np.isfinite(row[name]) and row[name] >= 0 for name in (*state, *logdet)), f"{label} closure values")
    passed = max(row[name] for name in state) < study.JACOBIAN_STATE_TOLERANCE and max(
        row[name] for name in logdet) < study.JACOBIAN_LOGDET_TOLERANCE
    require(row["closure_pass"] == passed, f"{label} closure flag")
    return passed


def check_provinces(report, scores, names, manifest):
    labels = {site: manifest["selected_site_metadata"][site]["province"] for site in np.unique(names)}
    require(set(report) == set(labels.values()), "provincial representation")
    for province, values in report.items():
        sites = sorted(site for site, label in labels.items() if label == province)
        selected = np.isin(names, sites)
        require(values["sites"] == sites and values["windows"] == np.count_nonzero(selected), f"{province} station coverage")
        contrast = values["candidate_minus_controls"]
        require(set(contrast) == set(study.PRIMARY + study.SECONDARY), f"{province} control coverage")
        for control, estimate in contrast.items():
            close(estimate, scores[study.MODEL][:, selected].mean() - scores[control][:, selected].mean(),
                  f"{province} {control} contrast")


def replay(record, bytes_npz, expected_lock, manifest, expected_design):
    require(record["design"] == expected_design and record["provenance"] == expected_lock, "registered design and lock")
    require(record["log_density_archive_sha256"] == hashlib.sha256(bytes_npz).hexdigest(), "paired density archive")
    require(set(record["lengths"]) == set(map(str, screen.LENGTHS)), "registered lengths")
    visited, reports, all_closures = set(), {}, []
    with np.load(io.BytesIO(bytes_npz), allow_pickle=False) as archive:
        for length in screen.LENGTHS:
            current = record["lengths"][str(length)]
            require(set(current) == set(data.FUTURE_CELLS), f"N{length} frozen prospective cells")
            reports[str(length)] = {}
            for cell, result in current.items():
                names, months, coverage = parse_windows(result["metadata"], cell, length, manifest)
                summaries = result["summaries"]
                require(set(summaries) == set(study.BUDGETS), f"N{length} {cell} budget coverage")
                keys, contrasts = set(), {}
                for budget, summary in summaries.items():
                    matrices = {}
                    for arm in study.MODELS:
                        arm_rows = []
                        for seed in study.SEEDS:
                            key = f"{length}__{cell}__{budget}__{arm}__{seed}"
                            keys.add(key)
                            values = archive[key]
                            require(values.dtype == np.dtype("<f8") and values.shape == (len(names),)
                                    and np.isfinite(values).all() and digest(values) == result["log_density_hashes"][key], key)
                            all_closures.append(audit_numerics(result["closures"][key], key))
                            arm_rows.append(-values / (study.FEATURES * length))
                        matrices[arm] = np.stack(arm_rows)
                    contrasts[budget] = check_summary(summary, matrices, names, months)
                    check_provinces(summary["province_sensitivity"], matrices, names, manifest)
                require(set(result["closures"]) == set(result["log_density_hashes"]) == keys, f"N{length} {cell} result keys")
                visited.update(keys)
                reports[str(length)][cell] = {"windows": len(names), "sites": coverage, "comparisons": contrasts}
        require(set(archive.files) == visited and len(archive.files) == len(visited), "unambiguous paired arrays")
    unseen = reports[str(screen.LENGTHS[0])]["future_unseen"]
    floor = manifest["eligibility_floors"]
    coverage = all(site["eligible_windows"] >= floor["primary_windows"] and site["months_occupied"] >= floor["occupied_months"]
                   and min(site["windows_by_utc_quarter"]) >= floor["windows_per_quarter"] for site in unseen["sites"].values())
    closure = bool(all_closures) and all(all_closures)
    criteria = {budget: {reference: estimate[reference]["one_sided_95_upper"] <= study.MARGIN for reference in study.PRIMARY}
                for budget, estimate in unseen["comparisons"].items()}
    decision = {"coverage": {"sites": unseen["sites"], "pass": coverage}, "closure_pass": closure, "primary_margin_checks": criteria,
                "passes_all_primary": coverage and closure and all(all(row.values()) for row in criteria.values())}
    require(decision == record["decision"], "independent primary decision")
    return {"lengths": reports, "checked_log_density_arrays": len(visited), "decision": decision}


def main():
    lock = confirmation.verify_lock()
    manifest, receipt_sha = data.receipt()
    require(receipt_sha == lock["eligibility_sha256"], "frozen mask receipt")
    encoded = confirmation.RESULT.read_bytes()
    body = json.loads(encoded)
    require(body["log_density_archive"] == confirmation.relative(confirmation.LOSSES), "registered score artifact path")
    report = replay(body, confirmation.LOSSES.read_bytes(), lock, manifest, confirmation.design())
    study.write(OUTPUT, report | {"confirmation_json_sha256": hashlib.sha256(encoded).hexdigest()})
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
