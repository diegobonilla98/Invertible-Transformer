import copy
import gc
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from experiments import noaa_coherent_development as development
from experiments import noaa_monomial_placement as placement
from experiments import noaa_monomial_placement_release as prior_release
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as signed_study
from experiments import stage_e_noaa_wind as wind
from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.noaa_ndbc_confirmation import file_sha256
from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_noaa_coherent_prospective_v1"
BASE = placement.BASE
PROTOCOL = ROOT / "research" / "noaa_coherent_prospective_protocol.md"
NAMES = ("pre_joint", "post_joint", "pre_axis", "post_axis", "pre_fixed_mean", "pre_detail_only",
         "post_detail_only", "pre_detail_local", "pre_window_phase", "post_monomial", "pre_affine")
SEEDS, BUDGETS = placement.SEEDS, placement.BUDGETS
STAGE = "fit"
ORIGINAL_PLACEMENT = {"post_monomial": "post_signed", "pre_affine": "pre_affine"}
ORIGINAL_COHERENT = {"pre_joint": "pre_coherent", "post_joint": "post_coherent", "pre_axis": "pre_axis",
                     "pre_fixed_mean": "pre_fixed_mean"}


class DetailOnlyTransport(CoherentMeanDetailTransport):
    def _parameters_at(self, signature):
        parameters = super()._parameters_at(signature)
        return torch.cat((parameters[..., :1], torch.zeros_like(parameters[..., 1:])), dim=-1)


def make_correction(name):
    if name not in NAMES:
        raise ValueError(f"unknown arm {name}")
    if name in ORIGINAL_PLACEMENT:
        return placement.make_correction(ORIGINAL_PLACEMENT[name])
    if name == "pre_window_phase":
        return placement.Correction(CoherentPhaseWindowTransport(width=8, shift=stage, detail_scale=.01)
                                    for stage in range(2))
    fixed_mean = name == "pre_fixed_mean" or "_detail_" in name
    value_kind = "axis" if name.endswith("_axis") else "local" if name.endswith("_local") else "signed"
    kind = DetailOnlyTransport if "_detail_" in name else CoherentMeanDetailTransport
    return placement.Correction(kind(beta=0.0 if fixed_mean else 0.55, width=8, value_kind=value_kind, shift=stage)
                                for stage in range(2))


def build(name, seed, scale, *, exact=True):
    chart, prior, prefix = placement.calibration()
    model = placement.PlacedDensity(placement.PhysicalChart(chart), prefix, placement.build_downstream(seed),
                                    make_correction(name), scale, before=name.startswith("pre_"))
    if exact:
        return model.double().eval(), prior.double().eval()
    return model.cuda().float(), prior.cuda().float()


def rows():
    file = OUTPUT / "runs.jsonl"
    return [json.loads(row) for row in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


def expected_keys():
    return {(budget, name, seed) for budget in BUDGETS for name in NAMES for seed in SEEDS}


def fit_once(name, budget, seed, scale, training):
    torch.manual_seed(seed + 81001)
    model, base = build(name, seed, scale, exact=False)
    optimize = CapturedFlowUpdate(model, training[:placement.BATCH], placement.LEARNING_RATE, 0.,
                                  placement.DIMENSION, base.log_density)
    rng = torch.Generator(device="cuda").manual_seed(seed + 81701)
    count, elapsed = 0, 0.0
    start = time.perf_counter()
    while (count < placement.UPDATES if budget == "updates" else elapsed < placement.SECONDS):
        length = min(8, placement.UPDATES - count) if budget == "updates" else 8
        indices = torch.randint(len(training), (length, placement.BATCH), generator=rng, device="cuda")
        for batch in training[indices].unbind(0):
            optimize(batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count += length
    record = {"updates": count, "setup_seconds": optimize.setup_seconds, "training_seconds": elapsed,
              "training_loss": float(optimize.loss), "origin": "new"}
    del optimize
    return model.correction.state_dict(), record


def capture_audit(name, scale, training):
    torch.manual_seed(93122)
    eager, prior = build(name, SEEDS[0], scale, exact=False)
    copied = copy.deepcopy(eager)
    eager_opt = torch.optim.AdamW(eager.parameters(), lr=placement.LEARNING_RATE, weight_decay=0., capturable=True)
    captured = CapturedFlowUpdate(copied, training[:placement.BATCH], placement.LEARNING_RATE, 0.,
                                  placement.DIMENSION, prior.log_density)
    differences = []
    for batch in training[:3 * placement.BATCH].split(placement.BATCH):
        eager_opt.zero_grad(set_to_none=True)
        y = apply_training_update(eager, eager_opt, batch, placement.DIMENSION, prior.log_density)
        replay = captured(batch)
        differences.append(float((y - replay).abs()))
    with torch.no_grad():
        eager_latent, eager_det = eager(training[:24])
        graph_latent, graph_det = copied(training[:24])
    result = {"loss_max_gap": max(differences), "latent_max_gap": float((eager_latent - graph_latent).abs().max()),
              "logdet_max_gap": float((eager_det - graph_det).abs().max())}
    if max(result.values()) >= 2e-4:
        raise ValueError((name, result))
    return result


def archived_rows():
    previous_coherent = [json.loads(row) for row in (development.OUTPUT / "runs.jsonl").read_text(
        encoding="utf-8").splitlines()]
    source = json.loads((development.OUTPUT / "config.json").read_text(encoding="utf-8"))
    candidate = ROOT / "src" / "candidates" / "coherent_mean_detail.py"
    if source["candidate_sha256"] != file_sha256(candidate):
        raise ValueError("the archived coherent weights were fitted with different code")
    previous_placement = {(row["budget"], row["name"], row["seed"]): row for row in placement.rows()}
    coherent = {(row["name"], row["seed"]): row for row in previous_coherent}
    result = {}
    for name, old in ORIGINAL_PLACEMENT.items():
        for budget in BUDGETS:
            for seed in SEEDS:
                row = previous_placement[budget, old, seed]
                result[budget, name, seed] = (placement.OUTPUT / row["local_checkpoint"], row)
    for name, old in ORIGINAL_COHERENT.items():
        for seed in SEEDS:
            row = coherent[old, seed]
            result["updates", name, seed] = (development.OUTPUT / f"{old}_{seed}.pt", row)
    return result


def record_fit(name, budget, seed, scale, training, validation, archived):
    key = budget, name, seed
    checkpoint = f"{budget}_{name}_{seed}.pt"
    target = OUTPUT / checkpoint
    model, prior = build(name, seed, scale)
    if key in archived:
        source, row = archived[key]
        if file_sha256(source) != row["checkpoint_sha256"]:
            raise ValueError(f"the reused checkpoint changed: {source.name}")
        model.correction.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
        observed = placement.evaluate(model, prior, validation)
        error = float(np.max(np.abs(np.asarray(observed["window_losses"]) - row["validation"]["window_losses"])))
        if error >= 5e-12:
            raise ValueError((name, budget, seed, error))
        shutil.copyfile(source, target)
        details = {"updates": row["updates"], "training_seconds": row.get("training_seconds", row.get("seconds")),
                   "setup_seconds": row.get("setup_seconds"), "origin": source.relative_to(ROOT).as_posix(),
                   "reused_development_loss_max_gap": error}
    else:
        state, details = fit_once(name, budget, seed, scale, training)
        state = {key: value.detach().cpu() for key, value in state.items()}
        model.correction.load_state_dict(state)
        observed = placement.evaluate(model, prior, validation)
        torch.save(state, target)
    return details | {"budget": budget, "name": name, "seed": seed, "local_checkpoint": checkpoint,
                      "checkpoint_sha256": file_sha256(target), "validation": observed,
                      "parameters": sum(parameter.numel() for parameter in model.correction.parameters())}


def verify_identity(scale, validation):
    inherited = json.loads((placement.OUTPUT / "identity_audit.json").read_text(encoding="utf-8"))
    answer = {}
    for seed in SEEDS:
        ref = np.asarray(inherited["baseline_window_losses"][str(seed)])
        answer[str(seed)] = {}
        for name in NAMES:
            model, prior = build(name, seed, scale)
            losses = placement.evaluate(model, prior, validation)["window_losses"]
            error = float(np.max(np.abs(ref - losses)))
            if error >= 5e-12:
                raise ValueError((name, seed, error))
            answer[str(seed)][name] = error
    return answer


def settings(previous, paths, parent_lock):
    return {"scale_m_s": previous["scale_m_s"], "protocol_sha256": file_sha256(PROTOCOL), "parent_lock_sha256": parent_lock,
            "fit_python_paths": paths, "fit_python_sha256": signed_study.source_hash(paths),
            "downstream_sha256": previous["downstream_sha256"], "models": list(NAMES), "budgets": list(BUDGETS),
            "seeds": list(SEEDS), "updates": placement.UPDATES, "optimizer_seconds": placement.SECONDS,
            "batch_size": placement.BATCH, "learning_rate": placement.LEARNING_RATE,
            "train_jitter": list(wind.TRAIN_JITTER), "dev_jitter": wind.DEVELOPMENT_JITTER,
            "gpu": torch.cuda.get_device_name()}


def verify_fit(settings):
    if settings["fit_python_sha256"] != signed_study.source_hash(settings["fit_python_paths"]):
        raise ValueError("the fit source changed")
    if settings["protocol_sha256"] != file_sha256(PROTOCOL):
        raise ValueError("the protocol changed")
    if settings["parent_lock_sha256"] != prior_release.verify_lock()[1]:
        raise ValueError("the inherited checkpoint lock changed")
    if any(file_sha256(BASE / name) != checksum for name, checksum in settings["downstream_sha256"].items()):
        raise ValueError("the inherited downstream artifacts changed")


def fit():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    saved = OUTPUT / "config.json"
    old = json.loads((placement.OUTPUT / "config.json").read_text(encoding="utf-8"))
    parent_sha = prior_release.verify_lock()[1]
    paths = json.loads(saved.read_text(encoding="utf-8"))["fit_python_paths"] if saved.exists() else signed_study.source_paths()
    phased = "src/candidates/coherent_phase_window.py"
    if phased not in paths:
        raise ValueError("commit the phase-window source before training")
    specification = settings(old, paths, parent_sha)
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != specification:
        raise ValueError("the prospective configuration changed")
    verify_fit(specification)
    wind.write(saved, specification)
    cohorts, report = data.load_development()
    if json.loads(json.dumps(report)) != json.loads(data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the inherited train and development observations changed")
    scale = specification["scale_m_s"]
    training = torch.cat([wind.jitter(cohorts["train"]["windows"], seed) for seed in wind.TRAIN_JITTER]).cuda()
    validation = wind.jitter(cohorts["development"]["windows"], wind.DEVELOPMENT_JITTER).double()
    audit = OUTPUT / "scoring_and_capture_audit.json"
    if not audit.exists():
        identity = verify_identity(scale, validation)
        capture = {name: capture_audit(name, scale, training)
                   for name in ("pre_detail_only", "post_detail_only", "pre_window_phase")}
        wind.write(audit, {"identity": identity, "capture": capture})
    reusable = archived_rows()
    previous = rows()
    seen = {(row["budget"], row["name"], row["seed"]) for row in previous}
    if len(seen) != len(previous) or not seen <= expected_keys():
        raise ValueError("unregistered or duplicate checkpoint")
    for row in previous:
        if file_sha256(OUTPUT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a previous checkpoint changed")
    for seed in SEEDS:
        start = seed % len(NAMES)
        for budget in BUDGETS:
            for name in NAMES[start:] + NAMES[:start]:
                if (budget, name, seed) in seen:
                    continue
                result = record_fit(name, budget, seed, scale, training, validation, reusable)
                with (OUTPUT / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result, allow_nan=False) + "\n")
                print(seed, budget, name, result["updates"], result["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()


def lock():
    loaded = rows()
    if len(loaded) != len(expected_keys()) or {(r["budget"], r["name"], r["seed"]) for r in loaded} != expected_keys():
        raise ValueError("complete all registered fits before locking")
    config = json.loads((OUTPUT / "config.json").read_text(encoding="utf-8"))
    verify_fit(config)
    checksums = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in loaded}
    if any(file_sha256(OUTPUT / name) != checksum for name, checksum in checksums.items()):
        raise ValueError("a trained checkpoint changed")
    lock_file = OUTPUT / "lock.json"
    if lock_file.exists():
        raise FileExistsError(lock_file)
    row_keys = {f"{r['budget']}/{r['name']}/{r['seed']}": r["local_checkpoint"] for r in loaded}
    wind.write(lock_file, {"source_commit": signed_study.command("rev-parse", "HEAD").decode().strip(),
                           "settings": config, "checkpoints": checksums, "updates_name_seed": row_keys})


def main():
    if STAGE == "fit":
        fit()
    elif STAGE == "lock":
        lock()
    else:
        raise ValueError(STAGE)


if __name__ == "__main__":
    main()
