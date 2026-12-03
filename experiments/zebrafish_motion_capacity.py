import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import stage_e_monomial_noaa as git_state
from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as parent
from experiments import zebrafish_motion_release as release
from experiments.noaa_ndbc_confirmation import _array_sha256, file_sha256
from experiments.noaa_monomial_placement import Correction
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_motion_capacity_v1"
PROTOCOL = parent.ROOT / "research" / "zebrafish_motion_capacity_protocol.md"
NAMES = ("pre_phase_wide", "post_phase_wide", "pre_temporal")
BASELINES = ("post_temporal", "pre_phase", "post_phase", "frozen")
STAGE = "fit"


def build(name, seed, bundle, *, exact=True):
    base, prior = parent.build("frozen", seed, bundle)
    if name == "pre_temporal":
        correction = parent.make_correction("post_temporal")
    elif name in NAMES:
        correction = Correction(parent.AdjacentPass(CoherentPhaseWindowTransport(width=22, detail_scale=.01),
                                                    shifted=bool(stage)) for stage in range(2))
    else:
        raise ValueError(f"unknown capacity arm {name}")
    model = parent.MotionDensity(base.chart, base.common, correction, bundle["rms_m_s"], before=name.startswith("pre_"))
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def ledger():
    path = ROOT / "runs.jsonl"
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def expected_keys():
    return {(b, n, s) for b in parent.BUDGETS for n in NAMES for s in parent.SEEDS}


def fit():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    _, parent_hash, _ = release.verify_lock()
    source = parent.ROOT / "experiments" / "zebrafish_motion_capacity.py"
    config = {"parent_lock_sha256": parent_hash, "protocol_sha256": file_sha256(PROTOCOL),
              "source_sha256_lf": hashlib.sha256(release.canonical(source)).hexdigest(), "models": list(NAMES)}
    settings = ROOT / "config.json"
    if settings.exists() and json.loads(settings.read_text(encoding="utf-8")) != config:
        raise ValueError("the capacity experiment source or fit configuration changed")
    io.write(settings, config)
    bundle = parent.read_bundle()
    train = data.load_split("train")
    weights = parent.sampling_weights(train).cuda().float()
    training = parent.jitter(train.velocities, "train").cuda().float()
    validation = parent.jitter(data.load_split("development").velocities, "development")
    rows = ledger()
    done = {(r["budget"], r["name"], r["seed"]) for r in rows}
    if len(done) != len(rows) or not done <= expected_keys():
        raise ValueError("duplicate or unrelated fit recorded")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a saved capacity fit changed")
    for seed in parent.SEEDS:
        for budget in parent.BUDGETS:
            for name in NAMES:
                if (budget, name, seed) in done:
                    continue
                torch.manual_seed(seed + 81173)
                model, prior = build(name, seed, bundle, exact=False)
                details = parent.optimize(model, prior, training, weights, seed, budget)
                state = {k: v.detach().cpu() for k, v in model.correction.state_dict().items()}
                exact, exact_prior = build(name, seed, bundle)
                exact.correction.load_state_dict(state)
                metrics = parent.evaluate(exact, exact_prior, validation)
                filename = f"{budget}_{name}_{seed}.pt"
                torch.save(state, ROOT / filename)
                row = details | {"budget": budget, "name": name, "seed": seed, "validation": metrics,
                                 "local_checkpoint": filename, "checkpoint_sha256": file_sha256(ROOT / filename),
                                 "parameters": sum(p.numel() for p in exact.correction.parameters())}
                with (ROOT / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                print(budget, name, seed, row["updates"], metrics["mean_nll_nats_per_vector"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()


def lock():
    _, parent_hash, _ = release.verify_lock()
    rows = ledger()
    if len(rows) != len(expected_keys()) or {(r["budget"], r["name"], r["seed"]) for r in rows} != expected_keys():
        raise ValueError("complete all capacity fits before locking")
    settings = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    source = parent.ROOT / "experiments" / "zebrafish_motion_capacity.py"
    if (settings["parent_lock_sha256"] != parent_hash or settings["protocol_sha256"] != file_sha256(PROTOCOL)
            or settings["source_sha256_lf"] != hashlib.sha256(release.canonical(source)).hexdigest()):
        raise ValueError("capacity experiment code or governing receipt changed")
    checkpoints = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
    if any(file_sha256(ROOT / path) != checksum for path, checksum in checkpoints.items()):
        raise ValueError("a capacity checkpoint changed")
    destination = ROOT / "lock.json"
    if destination.exists():
        raise FileExistsError(destination)
    io.write(destination, {"settings": settings, "checkpoints": checkpoints,
                           "ledger_sha256_lf": hashlib.sha256(release.canonical(ROOT / "runs.jsonl")).hexdigest(),
                           "source_commit": git_state.command("rev-parse", "HEAD").decode().strip()})


def verify_lock():
    destination = ROOT / "lock.json"
    content = release.canonical(destination)
    if git_state.command("show", "HEAD:" + destination.relative_to(parent.ROOT).as_posix()) != content:
        raise ValueError("commit the capacity lock before scoring")
    locked = json.loads(content)
    _, parent_hash, _ = release.verify_lock()
    source = parent.ROOT / "experiments" / "zebrafish_motion_capacity.py"
    if (parent_hash != locked["settings"]["parent_lock_sha256"]
            or locked["settings"]["protocol_sha256"] != file_sha256(PROTOCOL)
            or locked["settings"]["source_sha256_lf"] != hashlib.sha256(release.canonical(source)).hexdigest()
            or locked["ledger_sha256_lf"] != hashlib.sha256(release.canonical(ROOT / "runs.jsonl")).hexdigest()):
        raise ValueError("the locked capacity source or parent receipt changed")
    if any(file_sha256(ROOT / path) != checksum for path, checksum in locked["checkpoints"].items()):
        raise ValueError("a capacity checkpoint changed")
    return locked, hashlib.sha256(content).hexdigest()


def score():
    torch.set_num_threads(3)
    output = ROOT / "held_capacity.json"
    archive_path = ROOT / "scores_capacity.npz"
    if output.exists() or archive_path.exists():
        raise FileExistsError("preserve the existing held capacity evidence")
    locked, lock_hash = verify_lock()
    metadata = json.loads(release.RESULT.read_text(encoding="utf-8"))
    if metadata["score_archive_sha256"] != file_sha256(release.SCORES):
        raise ValueError("the parent held scores changed")
    batch = data.load_split("held", lock_path=parent.OUTPUT / "lock.json")
    physical = parent.jitter(batch.velocities, "held")
    if _array_sha256(physical.numpy(), "<f8") != metadata["jittered_velocity_sha256_le_f64"]:
        raise ValueError("the capacity and primary physical windows differ")
    bundle = parent.read_bundle()
    indexed = {(r["budget"], r["name"], r["seed"]): r for r in ledger()}
    if set(indexed) != expected_keys():
        raise ValueError("the capacity fit key set changed")
    exact_scores, audits = {}, {}
    with np.load(release.SCORES) as baseline:
        if not (np.array_equal(baseline["trial"], batch.trial_ids)
                and np.array_equal(baseline["fish"], batch.fish_indices)
                and np.array_equal(baseline["start_frame"], batch.start_frames)):
            raise ValueError("the case order differs from the primary evaluation")
        for budget in parent.BUDGETS:
            for name in BASELINES:
                exact_scores[budget, name] = baseline[f"{budget}__{name}"]
            for name in NAMES:
                visits = []
                for seed in parent.SEEDS:
                    row = indexed[budget, name, seed]
                    filename = row["local_checkpoint"]
                    if locked["checkpoints"][filename] != row["checkpoint_sha256"]:
                        raise ValueError("the fitted capacity model mapping changed")
                    model, prior = build(name, seed, bundle)
                    model.correction.load_state_dict(torch.load(ROOT / filename, weights_only=True, map_location="cpu"))
                    result = parent.evaluate(model, prior, physical)
                    visits.append(result.pop("window_losses"))
                    audits[f"{budget}/{name}/{seed}"] = result
                    print(budget, name, seed, result["mean_nll_nats_per_vector"], flush=True)
                exact_scores[budget, name] = np.asarray(visits)
    np.savez_compressed(archive_path, **{f"{b}__{n}": x for (b, n), x in exact_scores.items()}, trial=batch.trial_ids,
                        fish=batch.fish_indices, start_frame=batch.start_frames, group_size=batch.group_sizes,
                        illumination=batch.illuminations)
    trials, index, sizes, members, draws = release.trial_design(batch)
    pairs = (("pre_phase_wide", "pre_temporal"), ("pre_phase_wide", "post_temporal"),
             ("post_phase_wide", "post_temporal"), ("pre_phase_wide", "post_phase_wide"),
             ("pre_temporal", "post_temporal"), ("pre_phase_wide", "pre_phase"))
    answer = {}
    for budget in parent.BUDGETS:
        values = {name: np.bincount(index, weights=exact_scores[budget, name].mean(axis=0), minlength=len(sizes)) / sizes
                  for name in (*NAMES, *BASELINES)}
        answer[budget] = {"nll": {name: release.observed(x, members) for name, x in values.items()},
                          "paired": {f"{a}_minus_{b}": release.paired_statistic(values[a] - values[b], members, draws, trials)
                                     for a, b in pairs}}
    io.write(output, {"capacity_lock_sha256": lock_hash, "parent_score_sha256": metadata["score_archive_sha256"],
                      "score_archive_sha256": file_sha256(archive_path), "adjudication": answer,
                      "checkpoint_audits": audits, "windows": len(physical)})


if __name__ == "__main__":
    {"fit": fit, "lock": lock, "score": score}[STAGE]()
