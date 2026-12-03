import gc
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_hybrid_capacity_controls as hybrid
from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments import zebrafish_ordered_development as ordered
from experiments.noaa_ndbc_confirmation import file_sha256


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_departures_v1"
ARCHIVE = Path(__file__).resolve().parents[1] / "tmp" / "zebrafish_departures_archive" / "record_1470446_data.zip"
ARCHIVE_SHA256 = "03a754d8e6d9084bd8944540189c65a20d63644063e127bf586feb5c4eacdfe0"
PROTOCOL = fit.ROOT / "research/zebrafish_departures_transfer_protocol.md"
STAGE = "score"
SEED, DRAWS = 1470446, 10000
FRAME_RATE, STRIDE = 15, 2
JITTER_WIDTH = .00375
ARM_SOURCES = {
    "phase": (capacity, "pre_phase_wide"),
    "temporal": (capacity, "pre_temporal"),
    "circular": (hybrid, "pre_circular_independent_width20"),
    "ordered_prefix": (ordered, "prefix"),
    "ordered_neighbor": (ordered, "neighbor"),
    "ordered_blend": (ordered, "prefix_neighbor"),
}
CONTRASTS = (
    ("circular", "phase"), ("circular", "temporal"), ("ordered_prefix", "circular"),
    ("ordered_neighbor", "circular"), ("ordered_blend", "circular"), ("ordered_blend", "temporal"),
)


def canonical(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def digest(path):
    return hashlib.sha256(canonical(path)).hexdigest()


def members(archive):
    names = sorted(info.filename for info in archive.infolist()
                   if info.filename.startswith("data/3AB/identNogaps-") and info.filename.endswith("formated.txt"))
    if len(names) != 12 or len(set(names)) != 12:
        raise ValueError("the external triad ledger must contain twelve unique trials")
    return names


def settings():
    if file_sha256(ARCHIVE) != ARCHIVE_SHA256:
        raise ValueError("the external Zenodo release differs")
    _, parent_hash, _ = release.verify_lock()
    _, capacity_hash = capacity.verify_lock()
    with ZipFile(ARCHIVE) as archive:
        names = members(archive)
    paths = (Path(__file__).resolve(), PROTOCOL, ordered.SOURCE, ordered.PROTOCOL,
             Path(ordered.__file__).resolve(), hybrid.prior_study.SOURCE,
             ordered.ROOT / "config.json", ordered.ROOT / "summary.json",
             hybrid.ROOT / "config.json", hybrid.ROOT / "summary.json")
    tracked = {path.relative_to(fit.ROOT).as_posix(): digest(path) for path in paths}
    for path, sha in tracked.items():
        if hashlib.sha256(fit.git_state.command("show", "HEAD:" + path)).hexdigest() != sha:
            raise ValueError(f"pin scoring input {path} before the external evaluation")
    model_rows = {}
    for label, (module, name) in ARM_SOURCES.items():
        rows = capacity.ledger() if module is capacity else [
            json.loads(line) for line in (module.ROOT / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
        chosen = [row for row in rows if row["name"] == name and row.get("budget", "updates") == "updates"]
        if len(chosen) != len(fit.SEEDS) or {row["seed"] for row in chosen} != set(fit.SEEDS):
            raise ValueError(f"the external arm {label} has incomplete source weights")
        model_rows[label] = {}
        for row in chosen:
            checkpoint = module.ROOT / row["local_checkpoint"]
            if file_sha256(checkpoint) != row["checkpoint_sha256"]:
                raise ValueError(f"the archived weight changed for {label}")
            model_rows[label][str(row["seed"])] = {"checkpoint": checkpoint.relative_to(fit.ROOT).as_posix(),
                                                   "sha256": row["checkpoint_sha256"]}
    return {"archive_sha256": ARCHIVE_SHA256, "archive_trials": names, "sources": tracked, "models": model_rows,
            "source_calibration_lock": parent_hash, "source_capacity_lock": capacity_hash,
            "seed": SEED, "bootstrap_draws": DRAWS, "rate": FRAME_RATE, "stride": STRIDE,
            "jitter_half_width_m_s": JITTER_WIDTH}


def read_velocities(archive, name):
    with archive.open(name) as stream:
        fields = stream.readline().decode("ascii").split()
        if fields[:2] != ["#", "TimeStep"] or len(fields) != 11:
            raise ValueError(f"unrecognized formatted row schema in {name}")
        source = np.loadtxt(stream, dtype=np.float64, ndmin=2)
    frame = np.rint(source[:, 0] * FRAME_RATE).astype(np.int64)
    if (source.shape[1] != 10 or np.max(np.abs(frame / FRAME_RATE - source[:, 0])) > .00051
            or np.any(np.diff(frame) <= 0)):
        raise ValueError(f"the quantized time grid changed in {name}")
    position = source[:, 1:].reshape(-1, 3, 3)[..., :2]
    block_size = STRIDE * fit.TOKENS + 1
    end = len(frame) // block_size * block_size
    sample_idx = np.arange(0, block_size, STRIDE)
    blocks = position[:end].reshape(-1, block_size, 3, 2)[:, sample_idx].transpose(0, 2, 1, 3)
    contiguous = (np.diff(frame[:end].reshape(-1, block_size), axis=1) == 1).all(axis=1)
    valid = np.isfinite(blocks).all(axis=(2, 3)) & ((-.05 <= blocks) & (blocks <= 1.05)).all(axis=(2, 3))
    eligible = valid & contiguous[:, None]
    velocity = np.diff(blocks, axis=2)[eligible] * (FRAME_RATE / STRIDE)
    metadata = {"source_frames": len(frame), "boundary_frames": len(frame) - end,
                "candidate_windows": eligible.size, "eligible_windows": len(velocity),
                "missing_or_outside_or_irregular": int(eligible.size - len(velocity))}
    return velocity, metadata


@torch.no_grad()
def evaluate(flow, prior, physical):
    scores = []
    for batch in physical.split(512):
        state, ld = flow(batch)
        scores.append((-(prior.log_density(state) + ld) / fit.TOKENS).cpu())
    observed = physical[:32]
    latent, first = flow(observed)
    reconstructed, second = flow.inverse(latent)
    reference = prior.sample(len(observed), fit.TOKENS, 2, generator=torch.Generator().manual_seed(SEED))
    value, third = flow.inverse(reference)
    replayed, fourth = flow(value)
    error = {"m_s": float((observed - reconstructed).abs().max()), "latent": float((reference - replayed).abs().max()),
             "logdet_closure": max(float((first + second).abs().max()), float((third + fourth).abs().max()))}
    return torch.cat(scores).numpy(), error


def summarize(means, names):
    dates = np.array([name.split("identNogaps-")[1][:10] for name in names])
    origins = np.unique(dates)
    rng = np.random.default_rng(SEED)
    samples = rng.integers(len(names), size=(DRAWS, len(names)))
    sampled_dates = rng.integers(len(origins), size=(DRAWS, len(origins)))
    report = {}
    for first, second in CONTRASTS:
        delta = (means[first] - means[second]).mean(axis=0)
        resamples = delta[samples].mean(axis=-1)
        date_means = np.array([delta[date == dates].mean() for date in origins])
        report[f"{first}_minus_{second}"] = {
            "mean": float(delta.mean()), "upper_one_sided_95": float(np.quantile(resamples, .95)),
            "two_sided_95": np.quantile(resamples, [.025, .975]).tolist(),
            "equal_date_two_sided_95": np.quantile(date_means[sampled_dates].mean(axis=-1), [.025, .975]).tolist(),
            "equal_date_mean": float(date_means.mean()), "favorable_trials": int((delta < 0).sum()),
            "trial_contrasts": dict(zip(names, delta.tolist(), strict=True)),
        }
    return report


def main():
    torch.set_num_threads(3)
    ROOT.mkdir(exist_ok=True, parents=True)
    lock = ROOT / "lock.json"
    receipt = settings()
    if STAGE == "lock":
        if lock.exists():
            raise FileExistsError(lock)
        io.write(lock, receipt)
        return
    if STAGE != "score" or not lock.exists():
        raise ValueError("commit a new lock before opening the external trajectories")
    committed = fit.git_state.command("show", "HEAD:" + lock.relative_to(fit.ROOT).as_posix())
    if canonical(lock) != committed or json.loads(committed) != receipt:
        raise ValueError("the external model and trajectory lock changed")
    result = ROOT / "external_results.json"
    if result.exists():
        raise FileExistsError(result)
    arrays, exclusions = [], {}
    names = receipt["archive_trials"]
    with ZipFile(ARCHIVE) as archive:
        for name in names:
            velocity, exclusions[name] = read_velocities(archive, name)
            arrays.append(velocity)
    boundaries = np.cumsum([len(array) for array in arrays])
    physical = torch.from_numpy(np.concatenate(arrays))
    jitter = torch.rand(physical.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(SEED))
    physical = physical + JITTER_WIDTH * (2 * jitter - 1)
    bundle = fit.read_bundle()
    means, errors, all_scores = {}, {}, {}
    for label, (module, name) in ARM_SOURCES.items():
        evaluated, audits = [], []
        for seed in fit.SEEDS:
            model, prior = module.build(name, seed, bundle)
            checkpoint = fit.ROOT / receipt["models"][label][str(seed)]["checkpoint"]
            model.correction.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            scores, error = evaluate(model, prior, physical)
            evaluated.append(scores)
            audits.append(error)
            print(label, seed, float(scores.mean()), flush=True)
            gc.collect()
        all_scores[label] = np.stack(evaluated)
        means[label] = np.array([np.array([part.mean() for part in np.split(scores, boundaries[:-1])])
                                 for scores in all_scores[label]])
        errors[label] = audits
    np.savez_compressed(ROOT / "window_scores.npz", boundaries=boundaries, trials=np.asarray(names),
                        seeds=np.asarray(fit.SEEDS), **all_scores)
    contrasts = summarize(means, names)
    io.write(result, {"lock_sha256_lf": digest(lock), "units": "nats per physical two-coordinate velocity",
                      "trial_exclusions": exclusions, "seeds": list(fit.SEEDS),
                      "trial_means_by_seed": {key: value.tolist() for key, value in means.items()},
                      "mean_by_arm": {key: float(value.mean()) for key, value in means.items()},
                      "contrasts": contrasts, "primary_pass": contrasts["circular_minus_phase"]["upper_one_sided_95"] < 0,
                      "numerics": errors})


if __name__ == "__main__":
    main()
