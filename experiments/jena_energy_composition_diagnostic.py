import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import betainc

from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from experiments.jena_wind_radius_diagnostic import fit, scaled_likelihood
from experiments.stage_e_jena_wind import SpectralPreprocessor, jitter


OUTPUT = Path(__file__).parent / "results" / "jena_energy_composition_diagnostic.json"
WINDOW_JITTER_SEED = 7783
GROUP_SIZES = (2, 4, 8, 16)
PIT_BINS = 16
ROOT_STRATA = 6
UNIFORM_MASS = 0.06
ROOT_RADIUS = (0.12, 3.8)
SHARE_RADIUS = 0.025
BOOTSTRAP_SEED = 15739
BOOTSTRAP_DRAWS = 4000


def tree_coordinates(state, group_size, layout):
    energy = np.einsum("bnd,bnd->bn", state, state)
    groups = state.shape[1] // group_size
    dimensions = state.shape[-1]
    if layout == "adjacent":
        leaf = energy.reshape(len(state), groups, group_size)
    else:
        leaf = energy.reshape(len(state), group_size, groups).transpose(0, 2, 1)
    root = np.sqrt(leaf.sum(axis=-1, keepdims=True) / (group_size * dimensions))
    splits = []
    for level in range(group_size.bit_length() - 1):
        pair = leaf.reshape(len(state), groups, -1, 2)
        leaf = pair.sum(axis=-1)
        shape = dimensions * (2**level) / 2
        splits.append((pair[..., 0] / np.maximum(leaf, np.finfo(np.float64).tiny), shape))
    return root, splits


def labels(ratio, root, shape, strata, confined):
    if confined:
        a = SHARE_RADIUS
        b = 1 - a
        positive = (ratio > a) & (ratio < b) & (root > ROOT_RADIUS[0]) & (root < ROOT_RADIUS[1])
    else:
        a = 0
        b = 1
        positive = np.ones_like(ratio, dtype=bool)
    low, high = betainc(shape, shape, np.array([a, b]))
    percentiles = (betainc(shape, shape, ratio) - low) / (high - low)
    bins = np.clip(np.floor(PIT_BINS * percentiles).astype(np.int64), 0, PIT_BINS - 1)
    group = np.searchsorted(strata, root, side="right")
    return np.broadcast_to(group, ratio.shape), bins, positive


def likelihood_ratio(train, validation, size, layout, conditioned, confined):
    train_root, train_splits = tree_coordinates(train, size, layout)
    val_root, val_splits = tree_coordinates(validation, size, layout)
    if conditioned:
        kept_roots = train_root[(train_root > ROOT_RADIUS[0]) & (train_root < ROOT_RADIUS[1])] if confined else train_root
        strata = np.quantile(kept_roots, np.arange(1, ROOT_STRATA) / ROOT_STRATA)
    else:
        strata = np.empty(0)
    ratios = []
    summaries = []
    for level, ((x, shape), (y, _)) in enumerate(zip(train_splits, val_splits)):
        train_strata, train_bins, train_kept = labels(x, train_root, shape, strata, confined)
        counts = np.bincount(PIT_BINS * train_strata[train_kept] + train_bins[train_kept],
                             minlength=PIT_BINS * (len(strata) + 1)).reshape(-1, PIT_BINS)
        smoothed = (counts + 1) / (counts + 1).sum(axis=-1, keepdims=True)
        densities = (1 - UNIFORM_MASS) * PIT_BINS * smoothed + UNIFORM_MASS
        assert np.allclose(densities.mean(axis=-1), 1)
        val_strata, val_bins, val_kept = labels(y, val_root, shape, strata, confined)
        adjusted = np.where(val_kept, np.log(densities[val_strata, val_bins]), 0)
        ratios.append(adjusted.sum(axis=(1, 2)))
        summaries.append({"leaves_in_split": 2**(level+1), "train_cells": len(strata) + 1,
                          "validation_fraction_active": float(val_kept.mean()),
                          "mean_split_log_ratio_nats": float(adjusted.mean())})
    return np.sum(ratios, axis=0), summaries


def main():
    torch.set_num_threads(2)
    windows = load_development()
    preprocessor = SpectralPreprocessor(windows["train"][0])
    train, validation = [preprocessor.forward(jitter(windows[name][0], torch.Generator().manual_seed(WINDOW_JITTER_SEED)))
                         .double().numpy() for name in ("train", "validation")]
    dims = math.prod(validation.shape[1:])
    rad = lambda arr: np.einsum("bnd,bnd->b", arr, arr)
    weights, variances = fit(rad(train), dims, 16)
    base = scaled_likelihood(rad(validation), dims, weights, variances, float(preprocessor.logdet))
    months = windows["validation"][1].astype("datetime64[M]")
    month_count = len(np.unique(months))
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(month_count, size=(BOOTSTRAP_DRAWS, month_count))
    variants = []
    for size in GROUP_SIZES:
        for layout in ("adjacent", "interleaved"):
            for conditioned, confined in ((False, False), (True, False), (True, True)):
                gains, levels = likelihood_ratio(train, validation, size, layout, conditioned, confined)
                scores = base - gains / dims
                variants.append({"group_size": size, "layout": layout, "root_conditioned": conditioned,
                                 "confined": confined, "validation_nll": float(scores.mean()),
                                 "paired_vs_frozen_sample_mixture": monthly_bootstrap(scores, base, months, draws),
                                 "levels": levels})
    result = {"train_windows": len(train), "development_windows": len(validation), "dimension": dims,
              "validation_base_nll": float(base.mean()), "mixture_components": len(weights),
              "pit_bins": PIT_BINS, "root_strata": ROOT_STRATA, "uniform_mass": UNIFORM_MASS,
              "root_radius": ROOT_RADIUS, "share_cutoff": SHARE_RADIUS, "variants": variants}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
