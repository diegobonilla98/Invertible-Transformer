import json
from pathlib import Path

import numpy as np
import torch
from scipy.special import betainc

from experiments import stage_e_jena_odds_transformer as temporal
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from src.architectures.fourier_coordinate_transport import real_fourier_coordinates
from src.evaluators.energy_tree import arrange_tokens, split_statistics


OUTPUT = Path(__file__).parent / "results" / "jena_post_odds_amplitude_diagnostic.json"
CONFIG = {"layouts": ["chronological", "interleaved", "haar", "packed_fourier"],
          "contexts": ["pooled", "energy", "energy_direction"], "pit_bins": 16, "strata": 4,
          "uniform_weight": 0.06, "bootstrap_seed": 24867, "bootstrap_draws": 4000, "threads": 2}


def chart(states, layout):
    if layout == "packed_fourier":
        return real_fourier_coordinates(states).numpy()
    return arrange_tokens(states.numpy(), layout)


def cuts(values):
    strata = CONFIG["strata"]
    return np.quantile(values, np.arange(1, strata) / strata)


def context_ids(energy, direction, energy_cuts, direction_cuts):
    return np.searchsorted(energy_cuts, energy) * (len(direction_cuts) + 1) + np.searchsorted(direction_cuts, direction)


def fit_score_split(source, held, context, share_cutoff):
    log_share, energy, direction, reference = source
    hold_log_share, hold_energy, hold_direction, _ = held
    energy_cuts = cuts(energy) if context != "pooled" else []
    direction_cuts = cuts(direction) if context == "energy_direction" else []
    strata = context_ids(energy, direction, energy_cuts, direction_cuts)
    hold_strata = context_ids(hold_energy, hold_direction, energy_cuts, direction_cuts)
    cells = (len(energy_cuts) + 1) * (len(direction_cuts) + 1)
    bins = CONFIG["pit_bins"]
    marginals = betainc(reference, reference, np.array([share_cutoff, 1 - share_cutoff]))
    low, high = marginals.tolist()
    quantile = (betainc(reference, reference, np.exp(log_share[..., 0])) - low) / (high - low)
    hold_quantile = (betainc(reference, reference, np.exp(hold_log_share[..., 0])) - low) / (high - low)
    kept = (quantile > 0) & (quantile < 1)
    hold_kept = (hold_quantile > 0) & (hold_quantile < 1)
    index = np.clip(np.floor(quantile * bins).astype(np.int64), 0, bins - 1)
    hold_index = np.clip(np.floor(hold_quantile * bins).astype(np.int64), 0, bins - 1)
    counts = np.bincount(strata[kept] * bins + index[kept], minlength=cells * bins).reshape(cells, bins)
    mass = (counts + 1) / (counts + 1).sum(axis=-1, keepdims=True)
    uniform = CONFIG["uniform_weight"]
    full = (1 - uniform) * bins * mass + uniform
    symmetric = 0.5 * (full + full[:, ::-1])
    sign = full.reshape(cells, 2, -1).mean(axis=-1).repeat(bins // 2, axis=-1)
    profiles = (full, symmetric, sign, full / sign)
    assert all(np.allclose(table.mean(axis=-1), 1) for table in profiles)
    scores = [np.where(hold_kept, np.log(table[hold_strata, hold_index]), 0).sum(axis=-1) for table in profiles]
    assert np.allclose(scores[0], scores[2] + scores[3], rtol=0, atol=1e-12)
    return scores, float(hold_kept.mean())


def tree_diagnostic(training, validation, baseline, months, draws):
    arms = []
    labels = ("full", "reflection_symmetric", "sign_only", "within_half")
    for layout in CONFIG["layouts"]:
        train = split_statistics(chart(training, layout))
        held = split_statistics(chart(validation, layout))
        for context in CONFIG["contexts"]:
            for cutoff in (0.0, 0.025):
                scored = [fit_score_split(u, v, context, cutoff) for u, v in zip(train, held)]
                gains = np.stack([np.stack(values) for values, _ in scored], axis=1)
                totals = gains.sum(axis=1) / (validation.shape[-2] * validation.shape[-1])
                profiles = {}
                for label, per_window in zip(labels, totals):
                    nll = baseline - per_window
                    profiles[label] = {"nll": float(nll.mean()), "mean_gain": float(per_window.mean()),
                                       "paired_vs_static": monthly_bootstrap(nll, baseline, months, draws)}
                arms.append({"layout": layout, "context": context, "share_cutoff": cutoff, "profiles": profiles,
                             "full_gain_by_depth": (gains[0].mean(axis=-1) / (validation.shape[-2] * validation.shape[-1])).tolist(),
                             "fraction_inside_by_depth": [fraction for _, fraction in scored]})
                print(layout, context, cutoff, {label: row["mean_gain"] for label, row in profiles.items()}, flush=True)
    return arms


@torch.no_grad()
def recovered_data():
    temporal.DEVICE = "cpu"
    windows = load_development()
    inputs, validation, correction, base, odds, audit, _ = temporal.prepare_data(windows)
    training = odds(inputs[:len(windows["train"][0])].double())[0]
    encoded, logdet = odds(validation.double())
    reconstructed = -(base.double().log_density(encoded) + correction.double() + logdet) / (encoded.shape[-2] * encoded.shape[-1])
    baseline = np.array(audit["mixture_with_odds_losses"])
    parity = float(np.max(np.abs(reconstructed.numpy() - baseline)))
    assert parity < 2e-6
    months = windows["validation"][1].astype("datetime64[M]")
    return training, encoded, baseline, months, parity


def main():
    torch.set_num_threads(CONFIG["threads"])
    training, validation, baseline, months, parity = recovered_data()
    month_count = len(np.unique(months))
    draws = np.random.default_rng(CONFIG["bootstrap_seed"]).integers(month_count, size=(CONFIG["bootstrap_draws"], month_count))
    report = {"config": CONFIG, "train_windows": len(training), "development_windows": len(validation),
              "static_nll": float(baseline.mean()), "static_fp32_chart_vs_fp64_max_abs": parity,
              "scope": "Training-fitted normalized conditional energy split profiles. Reused Jena 2014 only.",
              "arms": tree_diagnostic(training, validation, baseline, months, draws)}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
