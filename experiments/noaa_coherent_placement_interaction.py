import json

import numpy as np

from experiments import noaa_coherent_development as coherent
from experiments import noaa_monomial_placement as old
from experiments import noaa_ndbc_data as data
from experiments.noaa_ndbc_confirmation import _intervals


OUTPUT = coherent.OUTPUT / "placement_by_geometry.json"


def mean_scores(rows, name):
    indexed = {row["seed"]: row["validation"]["window_losses"] for row in rows if row["name"] == name}
    if set(indexed) != set(old.SEEDS):
        raise ValueError(f"{name} does not cover the paired seed set")
    return np.asarray([indexed[seed] for seed in old.SEEDS]).mean(axis=0)


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    training_archive = data.load_development()[0]["development"]
    months = training_archive["months"]
    _, indexes, month_n = np.unique(months, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(coherent.BOOTSTRAP_SEED).integers(len(month_n), size=(10000, len(month_n)))
    raw_rows = [json.loads(row) for row in (coherent.OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    prior = [row for row in old.rows() if row["budget"] == "updates"]
    raw_placement = mean_scores(raw_rows, "pre_coherent") - mean_scores(raw_rows, "post_coherent")
    original_placement = mean_scores(prior, "pre_signed") - mean_scores(prior, "post_signed")
    interaction = raw_placement - original_placement
    contrasts = {"mean_detail_pre_minus_post": raw_placement, "monomial_pre_minus_post": original_placement,
                 "placement_geometry_interaction": interaction}
    result = {"scope": "descriptive contrast on reused 2020–2021 only",
              "comparisons": {name: _intervals(values, indexes, month_n, draws) for name, values in contrasts.items()}}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
