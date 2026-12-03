import ast
import hashlib
import io
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).parent / "results" / "cross_site_prsa_development_v1"
OUTPUT = Path(__file__).parent / "results" / "cross_site_prsa_sensitivity.json"
CIRCULAR_SEED = 49182
DELETE_SEED = 49183
LOCKED_INPUT_SOURCES = ("experiments/cross_site_prsa_data.py", "experiments/cross_site_prsa_fit.py",
                        "experiments/cross_site_prsa_confirmation.py", "src/candidates/attention_kernel.py",
                        "src/baselines/coupling.py")


def sha(content):
    return hashlib.sha256(content).hexdigest()


def time_multiplicities(draws, months):
    return np.stack([(draws == month).sum(axis=1) for month in range(months)], axis=1)


def weights_for_months(month_counts, draws, seed):
    eligible = np.flatnonzero(month_counts)
    if not len(eligible):
        return None
    random = np.random.default_rng(seed)
    sample = eligible[random.integers(len(eligible), size=(draws, len(eligible)))]
    return time_multiplicities(sample, len(month_counts))


def circular_weights(months, draws):
    random = np.random.default_rng(CIRCULAR_SEED)
    starts = random.integers(months, size=(draws, (months + 1) // 2))
    blocks = np.stack((starts, (starts + 1) % months), axis=-1).reshape(draws, -1)[:, :months]
    return time_multiplicities(blocks, months)


def percentile(finite):
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        return {"valid_draws": 0, "two_sided_95": None, "one_sided_95_upper": None}
    return {"valid_draws": len(finite), "two_sided_95": np.quantile(finite, (0.025, 0.975)).tolist(),
            "one_sided_95_upper": float(np.quantile(finite, 0.95))}


def ratio(numerator, denominator):
    return np.divide(numerator, denominator, where=denominator > 0, out=np.full(denominator.shape, np.nan))


def estimate(totals, numbers):
    by_site = ratio(totals.sum(axis=0), numbers.sum(axis=0))
    return float(totals.sum() / numbers.sum()), float(np.mean(by_site))


def bootstrap(totals, numbers, weights):
    pooled = ratio(weights @ totals.sum(axis=1), weights @ numbers.sum(axis=1))
    macro = ratio(weights @ totals, weights @ numbers).mean(axis=-1)
    return {"window_weighted": percentile(pooled), "site_equal": percentile(macro)}


def deleted_months(totals, numbers, months, draws):
    rows = {}
    for index in np.flatnonzero(numbers.sum(axis=1)):
        sums, counts = totals.copy(), numbers.copy()
        sums[index], counts[index] = 0, 0
        if not counts.sum() or (counts.sum(axis=0) == 0).any():
            rows[months[index]] = {"estimable_for_every_represented_site": False}
            continue
        pooled, macro = estimate(sums, counts)
        uncertainty = bootstrap(sums, counts, weights_for_months(counts.sum(axis=1), draws, DELETE_SEED))
        rows[months[index]] = {"estimable_for_every_represented_site": True, "window_weighted": pooled, "site_equal": macro,
                               "paired_intervals": uncertainty}
    return rows


def contrast(candidate, reference, labels, start_months, calendar, allocation, design):
    difference = (candidate - reference).mean(axis=0)
    by_site = np.unique(labels)
    mask = [(start_months == month) for month in calendar]
    totals = np.array([[difference[active & (labels == site)].sum() for site in by_site] for active in mask])
    counts = np.array([[(active & (labels == site)).sum() for site in by_site] for active in mask])
    pooled, macro = estimate(totals, counts)
    registered_draws = weights_for_months(counts.sum(axis=1), design["bootstrap_draws"], design["bootstrap_seed"])
    registered = bootstrap(totals, counts, registered_draws)
    if not np.isclose(pooled, allocation["candidate_minus_reference"], rtol=0, atol=5e-12) or not np.isclose(
        macro, allocation["site_equal_candidate_minus_reference"], rtol=0, atol=5e-12
    ):
        raise ValueError("the archived weighted or equal-site estimate does not reproduce")
    if not np.isclose(registered["window_weighted"]["one_sided_95_upper"], allocation["one_sided_95_upper"], rtol=0, atol=5e-12):
        raise ValueError("the archived paired calendar-month upper bound does not reproduce")
    if not np.allclose(registered["site_equal"]["two_sided_95"], allocation["site_equal_two_sided_95"], rtol=0, atol=5e-12):
        raise ValueError("the archived site-equal interval does not reproduce")
    circular = circular_weights(len(calendar), design["bootstrap_draws"])
    site_values = {}
    omit_site = {}
    for column, site in enumerate(by_site):
        solo_t = totals[:, [column]]
        solo_n = counts[:, [column]]
        point = float(solo_t.sum() / solo_n.sum())
        if not np.isclose(point, allocation["site_means"][site], rtol=0, atol=5e-12):
            raise ValueError(f"{site}: the archived site mean differs")
        site_boot = bootstrap(solo_t, solo_n, circular)["window_weighted"]
        site_values[site] = {"windows": int(solo_n.sum()), "occupied_months": calendar[solo_n[:, 0] > 0].tolist(),
                             "windows_by_month": dict(zip(calendar, solo_n[:, 0].tolist(), strict=True)),
                             "mean_candidate_minus_reference": point,
                             "worst_seed_candidate_minus_reference": float((candidate - reference)[:, labels == site].mean(axis=1).max()),
                             "circular_two_month": site_boot,
                             "any_window_favors_reference": bool((difference[labels == site] > 0).any())}
        if len(by_site) > 1:
            kept = np.arange(len(by_site)) != column
            rest_t, rest_n = totals[:, kept], counts[:, kept]
            remaining_window, remaining_macro = estimate(rest_t, rest_n)
            omit_site[site] = {"window_weighted": remaining_window, "site_equal": remaining_macro,
                               "circular_two_month": bootstrap(rest_t, rest_n, circular)}
    return {"window_weighted": pooled, "site_equal": macro,
            "all_seed_window_weighted_differences": (candidate - reference).mean(axis=1).tolist(),
            "registered_month_bootstrap": registered, "circular_two_month": bootstrap(totals, counts, circular),
            "leave_one_month_out": deleted_months(totals, counts, calendar, design["bootstrap_draws"]),
            "leave_one_site_out": omit_site, "sites": site_values}


def score_matrices(scores, stored, length, cell, budget, arms, seeds, features):
    values = {}
    for arm in arms:
        rows = []
        for seed in seeds:
            key = f"{length}__{cell}__{budget}__{arm}__{seed}"
            physical = scores[key]
            fingerprint = sha(np.ascontiguousarray(physical, dtype="<f8").tobytes())
            if fingerprint != stored["log_density_hashes"][key] or not np.isfinite(physical).all():
                raise ValueError(f"{key}: score-array integrity failure")
            rows.append(-physical / (length * features))
        values[arm] = np.stack(rows)
    return values


def update_budget(rows, design):
    return {budget: {model: {"updates_per_seed": [row["updates"] for row in rows
                                                if row["budget"] == budget and row["name"] == model],
                             "mean_training_seconds": float(np.mean([row["training_seconds"] for row in rows
                                                                     if row["budget"] == budget and row["name"] == model]))}
                     for model in (design["candidate"], *design["primary_references"], *design["secondary_references"])}
            for budget in design["budgets"]}


def locked_inputs(record):
    workspace = Path(__file__).resolve().parents[1]
    manifest = record["provenance"]["sources"]
    sources = {}
    for name in LOCKED_INPUT_SOURCES:
        body = (workspace / name).read_bytes().replace(b"\r\n", b"\n")
        observed = sha(body)
        if observed != manifest.get(name):
            raise ValueError(f"{name}: source inspected for leakage differs from the scored lock")
        sources[name] = observed
    path = workspace / LOCKED_INPUT_SOURCES[0]
    tree = ast.parse(path.read_text(encoding="utf-8"))
    channels = next(ast.literal_eval(statement.value) for statement in tree.body
                    if isinstance(statement, ast.Assign)
                    and any(isinstance(target, ast.Name) and target.id == "CHANNELS" for target in statement.targets))
    if channels != ("PM2.5", "SO2", "NO2", "O3"):
        raise ValueError("the scored input field declaration is not the four-pollutant protocol")
    return {"inspected_locked_source_hashes": sources, "declared_measurement_channels": channels,
            "scope": "Input path inspection. Pollutant distributions can still encode station and weather information indirectly."}


def run():
    raw_record = (ROOT / "confirmation.json").read_bytes()
    payload = (ROOT / "confirmation_log_densities.npz").read_bytes()
    run_bytes = (ROOT / "runs.jsonl").read_bytes()
    record = json.loads(raw_record)
    if record["log_density_archive_sha256"] != sha(payload):
        raise ValueError("confirmation score archive digest does not reproduce")
    design = record["design"]
    references = (*design["primary_references"], *design["secondary_references"])
    arms = (design["candidate"], *references)
    reports = {}
    with np.load(io.BytesIO(payload), allow_pickle=False) as scores:
        if len(scores.files) != len(design["lengths"]) * len(design["prospective_partitions"]) * len(
            design["budgets"]
        ) * len(arms) * len(design["seeds"]):
            raise ValueError("unexpected archive score count")
        for length in design["lengths"]:
            reports[length] = {}
            for cell, section in record["lengths"][str(length)]["cells"].items():
                start, stop, registered_sites = design["prospective_partitions"][cell]
                months = np.arange(np.datetime64(start, "M"), np.datetime64(stop, "M"), np.timedelta64(1, "M")).astype(str)
                labels = np.asarray(section["metadata"]["station"])
                labels_months = np.asarray(section["metadata"]["months"])
                actual_counts = {site: int((labels == site).sum()) for site in registered_sites}
                if not set(labels) <= set(registered_sites) or not set(labels_months) <= set(months):
                    raise ValueError(f"{cell}: archived metadata is outside the registered cohort")
                summaries = {}
                for budget in design["budgets"]:
                    values = score_matrices(scores, section, length, cell, budget, arms, design["seeds"], design["features"])
                    summaries[budget] = {
                        ref: contrast(values[design["candidate"]], values[ref], labels, labels_months, months,
                                      section["summaries"][budget]["comparisons"][ref], design) for ref in references
                    }
                reports[length][cell] = {"windows": len(labels), "site_counts": actual_counts,
                                         "occupied_month_count": len(set(labels_months)), "budgets": summaries}
    primary = reports[design["lengths"][0]]["future_unseen"]
    primary_scores = record["lengths"][str(design["lengths"][0])]["cells"]["future_unseen"]
    coverage = (min(primary["site_counts"].values()) >= design["minimum_site_windows"]
                and primary["occupied_month_count"] >= design["minimum_occupied_months"])
    margin_checks = {budget: {reference: primary["budgets"][budget][reference]["registered_month_bootstrap"][
        "window_weighted"]["one_sided_95_upper"] < design["margin"] for reference in design["primary_references"]}
        for budget in design["budgets"]}
    numerical = []
    for name, row in primary_scores["closures"].items():
        passing = max(row["physical_relative"], row["latent_absolute"]) < design["state_tolerance"] and max(
            row["physical_logdet"], row["latent_logdet"]) < design["logdet_tolerance"]
        if passing != row["closure_pass"]:
            raise ValueError(f"{name}: prospective numerical closure flag differs from its fields")
        numerical.append(passing)
    closure = bool(numerical) and all(numerical)
    decision = {"coverage_pass": coverage, "closure_pass": closure,
                "site_window_counts": primary["site_counts"], "occupied_months": primary["occupied_month_count"],
                "primary_margin_checks": margin_checks,
                "passes_all_primary": coverage and closure and all(all(row.values()) for row in margin_checks.values())}
    if record["decision"] != decision:
        raise ValueError("the complete prospective decision does not reproduce")
    results = {"archive_only": True, "confirmation_sha256": sha(raw_record), "score_archive_sha256": sha(payload),
               "runs_sha256": sha(run_bytes), "decision_as_archived": record["decision"], "locked_inputs": locked_inputs(record),
               "circular_two_month_seed": CIRCULAR_SEED, "month_deletion_seed": DELETE_SEED,
               "optimizer_budget": update_budget([json.loads(line) for line in run_bytes.splitlines()], design),
               "lengths": reports}
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
