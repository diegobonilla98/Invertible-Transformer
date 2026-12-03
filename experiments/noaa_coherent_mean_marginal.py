import json

import numpy as np
import torch

from experiments import noaa_coherent_prospective_fit as fit
from experiments import noaa_coherent_prospective_release as release
from experiments import stage_e_noaa_wind as wind
from experiments.noaa_ndbc_confirmation import file_sha256


ROOT = fit.OUTPUT
OUTPUT = ROOT / "mean_marginal_diagnostic.json"
SAMPLES = 4096
BATCH = 96
SEED = 90321
CHECK_ARMS = ("pre_detail_only", "pre_fixed_mean", "pre_detail_local", "pre_window_phase", "pre_affine")


@torch.no_grad()
def frozen_means(seed, scale, sampling_seed):
    base, prior = fit.build("pre_joint", seed, scale)
    random = torch.Generator().manual_seed(sampling_seed)
    measures = []
    for completed in range(0, SAMPLES, BATCH):
        size = min(BATCH, SAMPLES - completed)
        latent = prior.sample(size, fit.data.LENGTH, 2, generator=random)
        physical, _ = base.inverse(latent)
        measures.append(physical.mean(dim=-2))
    return np.concatenate([measure.numpy() for measure in measures])


def grid_counts(values, cuts):
    first = np.searchsorted(cuts[:, 0], values[:, 0])
    second = np.searchsorted(cuts[:, 1], values[:, 1])
    return np.bincount(4 * first + second, minlength=16)


@torch.no_grad()
def paired_generation(scale, lock, indexed):
    difference = {}
    for seed in fit.SEEDS:
        base, prior = fit.build("pre_joint", seed, scale)
        random = torch.Generator().manual_seed(SEED + seed + 100)
        latent = prior.sample(128, fit.data.LENGTH, 2, generator=random)
        original, _ = base.inverse(latent)
        original = original.mean(dim=-2)
        difference[str(seed)] = {}
        for arm in CHECK_ARMS:
            model, _ = fit.build(arm, seed, scale)
            release.load_correction(model, indexed["updates", arm, seed], lock)
            corrected, _ = model.inverse(latent)
            shifted = corrected.mean(dim=-2) - original
            difference[str(seed)][arm] = {"max_m_s": float(shifted.abs().max()),
                                           "rms_m_s": float(shifted.square().mean().sqrt())}
            if arm in CHECK_ARMS[:3] and difference[str(seed)][arm]["max_m_s"] >= 5e-12:
                raise ValueError(f"{arm} changed the globally conserved mean")
    return difference


def main():
    torch.set_num_threads(3)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    if not release.RESULT.exists():
        raise ValueError("the primary release must finish before this diagnostic")
    lock, lock_sha, _ = release.verify_lock()
    release_report = json.loads(release.RESULT.read_text(encoding="utf-8"))
    if lock_sha != release_report["coherent_lock_sha256"]:
        raise ValueError("the verified models differ from the primary release")
    cohort, _ = release.load_cohort()
    held = wind.jitter(cohort["windows"], release.JITTER).double().mean(dim=-2).numpy()
    indexed = {(row["budget"], row["name"], row["seed"]): row for row in fit.rows()}
    scale = lock["settings"]["scale_m_s"]
    cuts = {}
    floor = {}
    for seed in fit.SEEDS:
        defining = frozen_means(seed, scale, SEED + seed)
        reference = frozen_means(seed, scale, SEED + seed + 1)
        boundary = np.quantile(defining, [.25, .5, .75], axis=0)
        cuts[str(seed)] = boundary.tolist()
        counts = grid_counts(reference, boundary)
        p = (counts + .5) / (counts.sum() + 8)
        differences = {"all": held} | {station: held[cohort["stations"] == station] for station in release.STATIONS}
        floor[str(seed)] = {"simulated_count": counts.tolist(), "estimates": {}}
        for name, physical in differences.items():
            observed = grid_counts(physical, boundary)
            q = (observed + .5) / (observed.sum() + 8)
            kl = float(np.sum(q * np.log(q / p)))
            floor[str(seed)]["estimates"][name] = {
                "observed_count": observed.tolist(), "binned_mean_KL_estimate_nats_per_window": kl,
                "binned_mean_KL_estimate_nats_per_coordinate": kl / fit.placement.DIMENSION,
                "empirical_mean_m_s": physical.mean(axis=0).tolist(),
                "frozen_simulated_mean_m_s": reference.mean(axis=0).tolist(),
            }
    report = {"scope": "descriptive coarse-cell marginal discrepancies with Jeffreys smoothing",
              "bin_plan": "independent frozen draws define per-coordinate quartiles; another frozen sample estimates cell probabilities",
              "draws_per_seed_per_stage": SAMPLES, "quantile_cuts_m_s": cuts, "estimates": floor,
              "paired_generated_mean_deltas": paired_generation(scale, lock, indexed),
              "release_scores_sha256": file_sha256(release.SCORES)}
    wind.write(OUTPUT, report)


if __name__ == "__main__":
    main()
