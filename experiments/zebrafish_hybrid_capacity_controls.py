import copy
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_hybrid_development as prior_study
from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.noaa_monomial_placement import Correction
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.zebrafish_physical_replay import CholeskyReplay, RawVelocityReplay, compare_directions, physical_losses
from src.candidates.coherent_phase_hybrid import CoherentHybridPhaseWindowTransport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_hybrid_capacity_v1"
ARMS = {"pre_circular_independent_width20": ("circular", 20, 2176),
        "pre_radial_independent_width20": ("radial", 20, 2176),
        "pre_phase_width23": ("phase", 23, 2272)}
CONTROLS = ("pre_phase_wide", "pre_temporal", "post_temporal", "pre_circular_independent", "pre_radial_independent")
PINNED_COMMIT = "e84dbdb"


def build(arm, seed, bundle, exact=True):
    baseline, prior = fit.build("frozen", seed, bundle)
    geometry, width, count = ARMS[arm]
    transports = (
        CoherentPhaseWindowTransport(width=width, detail_scale=.01) if geometry == "phase" else
        CoherentHybridPhaseWindowTransport(width=width, detail_scale=.01, independent_axes=True, antipodal=geometry)
        for _ in range(2)
    )
    correction = Correction(fit.AdjacentPass(transport, shifted=bool(stage)) for stage, transport in enumerate(transports))
    model = fit.MotionDensity(baseline.chart, baseline.common, correction, bundle["rms_m_s"], before=True)
    if sum(parameter.numel() for parameter in model.correction.parameters()) != count:
        raise ValueError(f"{arm} does not have the requested exact capacity")
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def _read_rows(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _independent(physical, model, bundle):
    chart = CholeskyReplay(bundle["center"], bundle["coloring"])
    replay = RawVelocityReplay(chart, model.common, model.correction, bundle["rms_m_s"], True)
    scores = physical_losses(replay, physical, bundle["mixture"])
    return replay, scores


def _four_slot_control(model):
    reference = copy.deepcopy(model)
    parts = []
    for arm in model.correction.layers:
        original = arm.transport
        replacement = CoherentPhaseWindowTransport(width=original.width, detail_scale=original.detail_scale).double()
        original_state = original.state_dict()
        output = {"local.weight", "local.bias", "remote.weight"}
        state = {key: value[:4] if key in output else value for key, value in original_state.items()}
        replacement.load_state_dict(state)
        parts.append(fit.AdjacentPass(replacement, shifted=arm.shifted))
    reference.correction = Correction(parts)
    return reference


def _bypass(rows, validation, bundle, design):
    labels = {"width20": ("pre_circular_independent_width20", rows, ROOT, build),
              "width21": ("pre_circular_independent", _read_rows(prior_study.ROOT / "runs.jsonl"), prior_study.ROOT, prior_study.build)}
    trials, index, sizes, members, draws = design
    result = {}
    with torch.inference_mode():
        for label, (arm, source, root, factory) in labels.items():
            deltas, per_seed = [], {}
            for seed in fit.SEEDS:
                row, = [item for item in source if item["name"] == arm and item["seed"] == seed]
                path = root / row["local_checkpoint"]
                if file_sha256(path) != row["checkpoint_sha256"]:
                    raise ValueError("the fixed-weight bypass requires the original circular checkpoint")
                model, _ = factory(arm, seed, bundle)
                state = torch.load(path, map_location="cpu", weights_only=True)
                model.correction.load_state_dict(state)
                zero, _ = factory(arm, seed, bundle)
                zero.correction.load_state_dict(state)
                for part in zero.correction.layers:
                    if not part.transport.independent_axes or part.transport.local.out_features != 6:
                        raise ValueError("the fitted circular bypass must retain all six output slots")
                    part.transport.anisotropy_limit = 0.
                for name, value in model.correction.state_dict().items():
                    torch.testing.assert_close(value, zero.correction.state_dict()[name], rtol=0, atol=0)
                _, full = _independent(validation, model, bundle)
                manual, ablated = _independent(validation, zero, bundle)
                error = float(np.max(np.abs(full - row["validation"]["window_losses"])))
                if error > 3e-10:
                    raise FloatingPointError((arm, seed, error))
                four = _four_slot_control(model)
                closure = compare_directions(manual, zero, validation[:32], bundle["mixture"])
                four_equivalence = compare_directions(manual, four, validation[:32], bundle["mixture"])
                delta = ablated - full
                deltas.append(delta)
                per_seed[str(seed)] = {"full_mean_nll": float(full.mean()), "bypass_mean_nll": float(ablated.mean()),
                                       "archive_window_replay_error": error, "parity_and_closure": closure,
                                       "equivalent_four_slot_map_parity": four_equivalence}
            values = np.bincount(index, weights=np.stack(deltas).mean(axis=0), minlength=len(sizes)) / sizes
            result[label] = {"paired_nll_penalty": release.paired_statistic(values, members, draws, trials),
                             "per_seed": per_seed,
                             "seed_averaged_window_penalties": np.stack(deltas).mean(axis=0).tolist()}
    return result


def _summarize(rows, controls, design):
    names = (*ARMS, *CONTROLS)
    trials, index, sizes, members, draws = design
    values = {}
    for name in names:
        by_seed = {row["seed"]: row["validation"]["window_losses"] for row in rows + controls if row["name"] == name}
        mean = np.stack([by_seed[s] for s in fit.SEEDS]).mean(axis=0)
        values[name] = np.bincount(index, weights=mean, minlength=len(sizes)) / sizes
    pairs = [(arm, control) for arm in ARMS for control in CONTROLS]
    pairs.extend((("pre_circular_independent_width20", "pre_radial_independent_width20"),
                  ("pre_circular_independent_width20", "pre_phase_width23"),
                  ("pre_radial_independent_width20", "pre_phase_width23")))
    return {"scope": "Train/development-only exploratory fixed-update re-fits and fixed-weight replay",
            "parameters": {arm: next(row["parameters"] for row in rows + controls if row["name"] == arm) for arm in names},
            "nll": {arm: release.observed(loss, members) for arm, loss in values.items()},
            "paired": {f"{arm}_minus_{reference}": release.paired_statistic(values[arm] - values[reference], members, draws, trials)
                       for arm, reference in pairs}}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    summary = ROOT / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    _, parent_hash, _ = release.verify_lock()
    _, capacity_hash = capacity.verify_lock()
    archived = json.loads((prior_study.ROOT / "config.json").read_bytes())
    source = prior_study.SOURCE
    if archived["source_sha256"] != file_sha256(source) or archived["runner_sha256"] != file_sha256(Path(prior_study.__file__)):
        raise ValueError("the source and archived hybrid screen must retain their original bytes")
    if archived["primary_lock_sha256"] != parent_hash or archived["capacity_lock_sha256"] != capacity_hash:
        raise ValueError("the original hybrid controls use a different numerical reference")
    settings = {"pinned_commit": PINNED_COMMIT, "hybrid_source_sha256": file_sha256(source),
                "archived_experiment_config_sha256": file_sha256(prior_study.ROOT / "config.json"),
                "primary_lock_sha256": parent_hash, "capacity_lock_sha256": capacity_hash,
                "seeds": list(fit.SEEDS), "updates": fit.UPDATES, "arms": {key: list(value) for key, value in ARMS.items()},
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    config = ROOT / "config.json"
    if config.exists() and json.loads(config.read_bytes()) != settings:
        raise ValueError("cannot add fits under different controls")
    io.write(config, settings)
    bundle = fit.read_bundle()
    train, development = data.load_split("train"), data.load_split("development")
    training = fit.jitter(train.velocities, "train").cuda().float()
    weight = fit.sampling_weights(train).cuda().float()
    validation = fit.jitter(development.velocities, "development")
    ledger = ROOT / "runs.jsonl"
    rows = _read_rows(ledger)
    indexed = {(row["seed"], row["name"]): row for row in rows}
    expected = {(seed, arm) for seed in fit.SEEDS for arm in ARMS}
    if len(indexed) != len(rows) or not set(indexed) <= expected:
        raise ValueError("the development ledger contains unexpected or repeated fits")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a saved capacity control changed")
    for seed in fit.SEEDS:
        for arm in ARMS:
            if (seed, arm) in indexed:
                continue
            torch.manual_seed(seed + 81173)
            network, base = build(arm, seed, bundle, exact=False)
            stats = fit.optimize(network, base, training, weight, seed, "updates")
            model, prior = build(arm, seed, bundle)
            state = {key: value.detach().cpu() for key, value in network.correction.state_dict().items()}
            model.correction.load_state_dict(state)
            validation_scores = fit.evaluate(model, prior, validation)
            name = f"{arm}_{seed}.pt"
            torch.save(state, ROOT / name)
            row = stats | {"name": arm, "seed": seed, "parameters": ARMS[arm][2], "validation": validation_scores,
                           "local_checkpoint": name, "checkpoint_sha256": file_sha256(ROOT / name)}
            with ledger.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(seed, arm, validation_scores["mean_nll_nats_per_vector"], flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print("GPU fitting complete", flush=True)
    design = release.trial_design(development)
    original = [row for row in fit.ledger() + capacity.ledger() if row["budget"] == "updates"]
    original += _read_rows(prior_study.ROOT / "runs.jsonl")
    result = _summarize(rows, original, design)
    result["fixed_weight_circular_bypass"] = _bypass(rows, validation, bundle, design)
    io.write(summary, result)


if __name__ == "__main__":
    main()
