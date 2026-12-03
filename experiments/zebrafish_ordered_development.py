import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_hybrid_capacity_controls as hybrid
from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments.noaa_monomial_placement import Correction
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.zebrafish_physical_replay import CholeskyReplay, RawVelocityReplay, compare_directions, physical_losses
from experiments.zebrafish_trial_statistics import TrialDesign
from src.candidates.coherent_phase_hybrid import CoherentHybridPhaseWindowTransport
from src.candidates.coherent_phase_ordered import CoherentOrderedPhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_ordered_v1"
PROTOCOL = fit.ROOT / "research/zebrafish_ordered_development_protocol.md"
SOURCE = fit.ROOT / "src/candidates/coherent_phase_ordered.py"
ORDERS = {"unordered": None, "prefix": "prefix", "neighbor": "neighbor", "prefix_neighbor": "prefix_neighbor"}
CONTROLS = ("pre_temporal", "post_temporal", "pre_phase_wide")
PRIMARY = ("updates", "prefix_neighbor", "unordered")
PARAMETERS = 2176


def build(arm, seed, bundle, exact=True):
    baseline, prior = fit.build("frozen", seed, bundle)
    order = ORDERS[arm]
    layer_class = CoherentHybridPhaseWindowTransport if order is None else CoherentOrderedPhaseWindowTransport
    settings = {} if order is None else {"order": order, "neighbor_weight": .5}
    parts = (
        fit.AdjacentPass(layer_class(width=20, detail_scale=.01, independent_axes=True, antipodal="circular", **settings),
                         shifted=bool(stage))
        for stage in range(2)
    )
    model = fit.MotionDensity(baseline.chart, baseline.common, Correction(parts), bundle["rms_m_s"], before=True)
    count = sum(value.numel() for value in model.correction.parameters())
    if count != PARAMETERS:
        raise ValueError(f"{arm} has {count} correction parameters, expected {PARAMETERS}")
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def _read_rows(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def _registered_sources():
    pinned = {}
    for path in (SOURCE, PROTOCOL, Path(__file__).resolve()):
        logical = path.relative_to(fit.ROOT).as_posix()
        committed = fit.git_state.command("show", "HEAD:" + logical)
        if committed != path.read_bytes().replace(b"\r\n", b"\n"):
            raise ValueError(f"pin {logical} with the production source before fitting")
        pinned[logical] = hashlib.sha256(committed).hexdigest()
    return pinned


def _design(cohort):
    trial_defs = {str(trial): (int(group), str(illumination)) for trial, group, illumination in
                  zip(cohort.trial_ids, cohort.group_sizes, cohort.illuminations, strict=True)}
    return TrialDesign(cohort.trial_ids, trial_defs, bootstrap_seed=release.SEED, bootstrap_draws=release.DRAWS)


def _identity(validation, bundle):
    records = {}
    with torch.inference_mode():
        expected = {}
        seed = fit.SEEDS[0]
        sample = validation[:64]
        frozen, _ = fit.build("frozen", seed, bundle)
        reference_state, reference_ld = frozen(sample)
        for arm in ORDERS:
            torch.manual_seed(seed + 81173)
            routine, _ = build(arm, seed, bundle)
            params = routine.correction.state_dict()
            if not expected:
                expected = params
            else:
                if set(params) != set(expected):
                    raise ValueError(f"{arm} changed the matched trainable tensor set")
                for key in params:
                    torch.testing.assert_close(params[key], expected[key], rtol=0, atol=0)
            actual_state, actual_ld = routine(sample)
            state_error = float((actual_state - reference_state).abs().max())
            ld_error = float((actual_ld - reference_ld).abs().max())
            if max(state_error, ld_error) > 5e-12:
                raise FloatingPointError((arm, state_error, ld_error))
            inactive = sum(value.numel() for key, value in params.items() if ".query_key." in key) if arm == "neighbor" else 0
            records[arm] = {"latent_state_max_error": state_error, "logdet_max_error": ld_error,
                            "stored_correction_parameters": PARAMETERS, "structurally_inactive_query_key_parameters": inactive}
    return records


def _summary(rows, baseline, cohort):
    controls = {(row["budget"], row["name"], row["seed"]): row for row in fit.ledger() + capacity.ledger()}
    archived = {row["seed"]: row for row in _read_rows(hybrid.ROOT / "runs.jsonl")
                if row["name"] == "pre_circular_independent_width20"}
    design = _design(cohort)
    lookup = {(row["budget"], row["name"], row["seed"]): row for row in rows}
    output = {"scope": "preregistered train/development screen on the reused zebrafish cohort",
              "trial_design": design.metadata(), "primary_comparison": list(PRIMARY), "budgets": {}}
    for budget in fit.BUDGETS:
        metadata = {name: [lookup[budget, name, seed] for seed in fit.SEEDS] for name in ORDERS}
        metadata.update({name: [controls[budget, name, seed] for seed in fit.SEEDS] for name in CONTROLS})
        if budget == "updates":
            metadata["archived_unordered"] = [archived[seed] for seed in fit.SEEDS]
        values = {name: np.asarray([row["validation"]["window_losses"] for row in arm_rows])
                  for name, arm_rows in metadata.items()}
        values["frozen"] = np.asarray([baseline[str(seed)]["validation"]["window_losses"] for seed in fit.SEEDS])
        present = ["unordered", *CONTROLS]
        if budget == "updates":
            present.append("archived_unordered")
        comparisons = [(arm, control) for arm in ORDERS for control in present if arm != control]
        comparisons.extend((("prefix_neighbor", "prefix"), ("prefix_neighbor", "neighbor")))
        output["budgets"][budget] = {
            "nll": {name: design.arm(scores) for name, scores in values.items()},
            "paired": {f"{arm}_minus_{reference}": design.contrast(values[arm], values[reference])
                       for arm, reference in comparisons},
            "fits": {name: [{"seed": row["seed"], "updates": row["updates"], "training_seconds": row["training_seconds"],
                             "parameters": row["parameters"]} for row in controls_rows]
                     for name, controls_rows in metadata.items()},
        }
    key = f"{PRIMARY[1]}_minus_{PRIMARY[2]}"
    output["primary_development_criterion"] = output["budgets"][PRIMARY[0]]["paired"][key]["equal_stratum_one_sided_95_upper"] < 0
    return output


@torch.inference_mode()
def _independent_replay(rows, validation, bundle):
    result = {}
    chart = CholeskyReplay(bundle["center"], bundle["coloring"])
    mixture = bundle["mixture"]
    for arm in ORDERS:
        row, = [item for item in rows if (item["budget"], item["name"], item["seed"]) == ("updates", arm, fit.SEEDS[0])]
        path = ROOT / row["local_checkpoint"]
        if file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError("the independently replayed checkpoint changed")
        model, _ = build(arm, row["seed"], bundle)
        model.correction.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        replay = RawVelocityReplay(chart, model.common, model.correction, bundle["rms_m_s"], True)
        actual = physical_losses(replay, validation, mixture)
        nll_error = float(np.max(np.abs(actual - row["validation"]["window_losses"])))
        if nll_error >= 3e-10:
            raise FloatingPointError((arm, nll_error))
        result[arm] = {"absolute_window_replay_error": nll_error,
                       "forward_inverse_replay": compare_directions(replay, model, validation[:32], mixture)}
    return result


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    summary = ROOT / "summary.json"
    if summary.exists():
        raise FileExistsError(summary)
    sources = _registered_sources()
    _, parent_hash, _ = release.verify_lock()
    _, capacity_hash = capacity.verify_lock()
    settings = {"pinned_files_canonical_lf_sha256": sources, "primary_lock_sha256": parent_hash,
                "capacity_lock_sha256": capacity_hash, "archived_hybrid_ledger_sha256": file_sha256(hybrid.ROOT / "runs.jsonl"),
                "arms": ORDERS, "order_neighbor_weight": .5, "seeds": list(fit.SEEDS), "budgets": list(fit.BUDGETS),
                "fixed_updates": fit.UPDATES, "optimizer_seconds": fit.SECONDS, "gpu": torch.cuda.get_device_name()}
    config = ROOT / "config.json"
    if config.exists() and json.loads(config.read_bytes()) != settings:
        raise ValueError("the development configuration cannot change during fitting")
    io.write(config, settings)
    train, development = data.load_split("train"), data.load_split("development")
    bundle = fit.read_bundle()
    validation = fit.jitter(development.velocities, "development")
    audit = ROOT / "identity_audit.json"
    if not audit.exists():
        io.write(audit, _identity(validation, bundle))
    training = fit.jitter(train.velocities, "train").cuda().float()
    weight = fit.sampling_weights(train).cuda().float()
    ledger = ROOT / "runs.jsonl"
    rows = _read_rows(ledger)
    seen = {(row["budget"], row["name"], row["seed"]) for row in rows}
    expected = {(budget, arm, seed) for budget in fit.BUDGETS for arm in ORDERS for seed in fit.SEEDS}
    if len(seen) != len(rows) or not seen <= expected:
        raise ValueError("the development ledger contains unexpected or repeated fits")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a saved ordered control changed")
    arms = tuple(ORDERS)
    for index, seed in enumerate(fit.SEEDS):
        rotation = arms[index:] + arms[:index]
        for budget in fit.BUDGETS:
            for arm in rotation:
                if (budget, arm, seed) in seen:
                    continue
                torch.manual_seed(seed + 81173)
                candidate, prior = build(arm, seed, bundle, exact=False)
                stats = fit.optimize(candidate, prior, training, weight, seed, budget)
                model, base = build(arm, seed, bundle)
                state = {key: value.detach().cpu() for key, value in candidate.correction.state_dict().items()}
                model.correction.load_state_dict(state)
                value = fit.evaluate(model, base, validation)
                name = f"{budget}_{arm}_{seed}.pt"
                torch.save(state, ROOT / name)
                row = stats | {"name": arm, "seed": seed, "budget": budget, "parameters": PARAMETERS,
                               "validation": value, "local_checkpoint": name,
                               "checkpoint_sha256": file_sha256(ROOT / name)}
                with ledger.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, budget, arm, value["mean_nll_nats_per_vector"], stats["updates"], flush=True)
                del candidate, prior
                gc.collect()
                torch.cuda.empty_cache()
    print("GPU fitting complete", flush=True)
    baseline = json.loads((fit.OUTPUT / "common_fits.json").read_bytes())
    result = _summary(rows, baseline, development)
    result["independent_replay"] = _independent_replay(rows, validation, bundle)
    io.write(summary, result)


if __name__ == "__main__":
    main()
