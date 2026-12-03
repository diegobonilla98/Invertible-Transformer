import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np

from experiments import cross_site_prsa_confirmation as confirmation
from experiments import cross_site_prsa_data as data
from experiments import cross_site_prsa_fit as study


OUTPUT = study.OUTPUT / "confirmation_replay.json"


def require(condition, label):
    if not condition:
        raise ValueError(f"prospective score replay failed at {label}")


def close(observed, expected, label):
    require(np.shape(observed) == np.shape(expected) and np.allclose(observed, expected, atol=5e-12, rtol=0), label)


def digest(values):
    return hashlib.sha256(np.asarray(values, dtype="<f8", order="C").tobytes()).hexdigest()


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def parse_order(payload, cell, length):
    start, stop, sites = data.RESERVE_PARTS[cell]
    names = np.asarray(payload["station"], dtype=str)
    timestamps = np.asarray(payload["start"], dtype="datetime64[h]")
    months = np.asarray(payload["months"], dtype=str)
    require(names.shape == timestamps.shape == months.shape, f"{cell} window metadata shape")
    keys = list(zip(payload["start"], payload["station"], strict=True))
    require(keys == sorted(set(keys)) and set(names) <= set(sites), f"{cell} sorted unique registered monitor keys")
    require(np.all(timestamps >= np.datetime64(start, "h"))
            and np.all(timestamps + np.timedelta64(length, "h") <= np.datetime64(stop, "h")), f"{cell} chronology")
    anchor = np.datetime64(data.ANCHOR, "h")
    require(np.all((timestamps - anchor).astype(np.int64) % length == 0)
            and np.array_equal(months, timestamps.astype("datetime64[M]").astype(str)), f"{cell} fixed grid and cluster keys")
    require(payload["jitter_seed"] == data.FUTURE_JITTER_SEEDS[cell]
            and all(valid_sha(payload[key]) for key in ("raw_sha256_le_f64", "jittered_sha256_le_f64")), f"{cell} jitter")
    selected = np.asarray(payload["closure_positions"], dtype=np.int64)
    require((selected >= 0).all() and (selected < len(timestamps)).all()
            and len(selected) == min(24, len(np.unique(timestamps)))
            and len(np.unique(timestamps[selected])) == len(selected), f"{cell} separated closure probes")
    return names, timestamps, months


def replay_interval(difference, names, months):
    groups = np.unique(months)
    masks = [months == value for value in groups]
    drawn = np.random.default_rng(study.BOOTSTRAP_SEED).integers(len(groups), size=(study.BOOTSTRAP_DRAWS, len(groups)))
    multiplicities = np.stack([(drawn == j).sum(axis=1) for j in range(len(groups))], axis=1)
    sums = np.array([difference[mask].sum() for mask in masks])
    sizes = np.array([mask.sum() for mask in masks])
    bootstrap = (multiplicities @ sums) / (multiplicities @ sizes)
    site_means, per_site = {}, []
    for site in np.unique(names):
        chosen = names == site
        site_means[site] = float(difference[chosen].mean())
        site_sums = np.array([difference[chosen & mask].sum() for mask in masks])
        site_sizes = np.array([(chosen & mask).sum() for mask in masks])
        denominator = multiplicities @ site_sizes
        values = np.divide(multiplicities @ site_sums, denominator, where=denominator > 0,
                           out=np.full(study.BOOTSTRAP_DRAWS, np.nan))
        per_site.append(values)
    macro = np.mean(np.stack(per_site), axis=0)
    macro = macro[np.isfinite(macro)]
    return {"candidate_minus_reference": float(difference.mean()),
            "two_sided_95": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
            "one_sided_95_upper": float(np.quantile(bootstrap, 0.95)),
            "site_means": site_means, "site_equal_candidate_minus_reference": float(np.mean(list(site_means.values()))),
            "site_equal_two_sided_95": np.quantile(macro, (0.025, 0.975)).tolist(),
            "site_equal_valid_bootstrap_draws": len(macro)}


def check_summary(summary, scores, names, months):
    groups, counts = np.unique(months, return_counts=True)
    require(summary["occupied_months"] == groups.tolist() and summary["month_window_counts"] == counts.tolist(),
            "month counts")
    require(set(summary["arms"]) == set(study.MODELS) and set(summary["comparisons"]) == set(study.PRIMARY + study.SECONDARY),
            "model and contrast coverage")
    for name in study.MODELS:
        values = scores[name]
        reported = summary["arms"][name]
        close(reported["nll"], values.mean(), f"{name} mean")
        close(reported["seed_means"], values.mean(axis=1), f"{name} seed means")
        require(set(reported["site_means"]) == set(names), f"{name} site means")
        for site in np.unique(names):
            close(reported["site_means"][site], values[:, names == site].mean(), f"{name} {site} mean")
    audited = {}
    for name in study.PRIMARY + study.SECONDARY:
        difference = (scores[study.MODEL] - scores[name]).mean(axis=0)
        expected = replay_interval(difference, names, months)
        observed = summary["comparisons"][name]
        for key in expected:
            if key == "site_means":
                require(set(observed[key]) == set(expected[key]), f"{name} contrast site coverage")
                for site in expected[key]:
                    close(observed[key][site], expected[key][site], f"{name} contrast site {site}")
            else:
                close(observed[key], expected[key], f"{name} contrast {key}")
        audited[name] = expected
    return audited


def replay(record, payload, expected_lock):
    require(record["design"] == confirmation.design() and record["provenance"] == expected_lock, "frozen design and provenance")
    require(record["log_density_archive_sha256"] == hashlib.sha256(payload).hexdigest(), "paired log-density archive")
    require(set(record["lengths"]) == set(map(str, data.LENGTHS)), "registered lengths")
    visited, reports = set(), {}
    disclosure_hashes = None
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        for length in data.LENGTHS:
            current = record["lengths"][str(length)]
            receipts = current["receipt"]
            require(receipts["window_length"] == length and receipts["archive_sha256"] == data.SOURCE_SHA256
                    and receipts["eligibility_sha256"] == expected_lock["eligibility_sha256"], "data release identity")
            source_lines = receipts["site_raw_lines"]
            expected_sites = {*data.FIT_SITES, *data.RESERVE_SITES}
            require(set(source_lines) == expected_sites and all(valid_sha(row["future_raw_line_sha256"])
                                                                 and row["future_rows"] > 0
                                                                 and row["hash_matches_prelock_routing"] == (site in data.FIT_SITES)
                                                                 for site, row in source_lines.items()), "raw routed evidence")
            if disclosure_hashes is not None:
                require(source_lines == disclosure_hashes, "both lengths parsed the same pinned physical rows")
            disclosure_hashes = source_lines
            require(set(current["cells"]) == set(data.RESERVE_PARTS), "seen and unseen future cells")
            parts = {}
            for cell, value in current["cells"].items():
                names, starts, months = parse_order(value["metadata"], cell, length)
                eligibility = receipts["eligibility"][cell]
                registered_sites = data.RESERVE_PARTS[cell][2]
                counts = {site: int((names == site).sum()) for site in registered_sites}
                require(eligibility["eligible_windows"] == len(names)
                        and eligibility["distinct_time_blocks"] == len(np.unique(starts))
                        and set(eligibility["per_site"]) == set(registered_sites)
                        and all(eligibility["per_site"][site]["eligible_windows"] == n for site, n in counts.items()),
                        f"{cell} site eligibility")
                checks = {}
                if len(names):
                    require(set(value["summaries"]) == set(study.BUDGETS), f"{cell} budget coverage")
                    for budget in study.BUDGETS:
                        scores = {}
                        for arm in study.MODELS:
                            estimates = []
                            for seed in study.SEEDS:
                                key = confirmation.score_key(length, cell, budget, arm, seed)
                                visited.add(key)
                                physical = archive[key]
                                require(physical.dtype == np.dtype("float64") and physical.shape == (len(names),)
                                        and np.isfinite(physical).all() and digest(physical) == value["log_density_hashes"][key], key)
                                estimates.append(-physical / (length * study.FEATURES))
                                closure = value["closures"][key]
                                fields = ("physical_relative", "latent_absolute", "physical_logdet", "latent_logdet")
                                require(all(np.isfinite(closure[field]) and closure[field] >= 0 for field in fields), f"{key} closure")
                                flag = max(closure[fields[0]], closure[fields[1]]) < confirmation.STATE_TOLERANCE and max(
                                    closure[fields[2]], closure[fields[3]]) < confirmation.LOGDET_TOLERANCE
                                require(closure["closure_pass"] == flag, f"{key} closure decision")
                            scores[arm] = np.stack(estimates)
                        checks[budget] = check_summary(value["summaries"][budget], scores, names, months)
                expected_keys = {confirmation.score_key(length, cell, *key) for key in confirmation.expected_keys()} if len(names) else set()
                require(set(value["closures"]) == set(value["log_density_hashes"]) == expected_keys, f"{cell} score closure coverage")
                if not len(names):
                    require(not value["summaries"], f"{cell} empty summary")
                parts[cell] = {"windows": len(names), "site_window_counts": counts, "occupied_months": len(set(months)),
                               "checks": checks, "closure_pass": bool(value["closures"]) and all(
                                   row["closure_pass"] for row in value["closures"].values())}
            seen = current["cells"]["future_seen"]["metadata"]["start"]
            unseen = current["cells"]["future_unseen"]["metadata"]["start"]
            require(receipts["same_period_common_start_count"] == len(set(seen) & set(unseen)), "same-period window overlap")
            reports[str(length)] = parts
        require(set(archive.files) == visited and len(archive.files) == len(visited), "complete and unique archived physical scores")
    unseen = reports[str(data.LENGTHS[0])]["future_unseen"]
    coverage = min(unseen["site_window_counts"].values()) >= confirmation.MIN_SITE_WINDOWS and unseen["occupied_months"] >= confirmation.MIN_MONTHS
    criteria = {budget: {reference: universe[reference]["one_sided_95_upper"] < study.MARGIN for reference in study.PRIMARY}
                for budget, universe in unseen["checks"].items()}
    decision = {"coverage_pass": coverage, "closure_pass": unseen["closure_pass"],
                "site_window_counts": unseen["site_window_counts"], "occupied_months": unseen["occupied_months"],
                "primary_margin_checks": criteria, "passes_all_primary": coverage and unseen["closure_pass"]
                and len(criteria) == len(study.BUDGETS) and all(all(values.values()) for values in criteria.values())}
    require(record["decision"] == decision, "independent registered decision")
    return {"lengths": reports, "checked_log_density_arrays": len(visited), "decision": decision}


def main():
    lock = confirmation.verify_lock()
    body = confirmation.RESULT.read_bytes()
    record = json.loads(body)
    require(record["log_density_archive"] == confirmation.relative(confirmation.LOSSES), "dedicated score archive path")
    report = replay(record, confirmation.LOSSES.read_bytes(), lock)
    report["confirmation_json_sha256"] = hashlib.sha256(body).hexdigest()
    study.write(OUTPUT, report)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
