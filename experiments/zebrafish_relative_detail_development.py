import gc
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_data as data
from experiments import zebrafish_motion_fit as fit
from experiments import zebrafish_motion_release as release
from experiments import zebrafish_ordered_development as ordered
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.noaa_monomial_placement import Correction
from experiments.zebrafish_physical_replay import CholeskyReplay, RawVelocityReplay, compare_directions, physical_losses
from experiments.zebrafish_trial_statistics import TrialDesign, ordered_keys, score_order_hash
from src.candidates.coherent_relative_phase import CoherentRelativePhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_relative_detail_v1"
SOURCE = fit.ROOT / "src/candidates/coherent_relative_phase.py"
PROTOCOL = fit.ROOT / "research/zebrafish_relative_detail_protocol.md"
ARMS = ("relative", "marginal", "joint")
WIDTH = 20
DETAIL_SCALE = .01
BUDGET = "updates"
INITIALIZATION_OFFSET = 81173
PARAMETERS = 2176
EDGE_OFFSETS = (0, 1)
EDGE_ORDER = 1
RELATIVE_LIMIT = 1.6
CONTROLS = ("pre_temporal", "post_temporal", "prefix_neighbor", "unordered")
PAIRS = (("relative", "marginal"), ("relative", "pre_temporal"), ("marginal", "pre_temporal"),
         ("joint", "marginal"), ("joint", "relative"), ("joint", "pre_temporal"),
         ("relative", "post_temporal"), ("marginal", "prefix_neighbor"), ("relative", "unordered"))


def build(arm, seed, bundle, exact=True):
    if arm not in ARMS:
        raise ValueError(f"unknown relative-detail arm {arm}")
    frozen, prior = fit.build("frozen", seed, bundle)
    layers = (CoherentRelativePhaseWindowTransport(phase_mode=arm, edge_offsets=EDGE_OFFSETS, edge_order=EDGE_ORDER,
                                                    relative_limit=RELATIVE_LIMIT, order="prefix_neighbor", neighbor_weight=.5,
                                                    width=WIDTH, detail_scale=DETAIL_SCALE, independent_axes=True,
                                                    antipodal="circular") for _ in range(2))
    correction = Correction(fit.AdjacentPass(layer, shifted=bool(stage)) for stage, layer in enumerate(layers))
    model = fit.MotionDensity(frozen.chart, frozen.common, correction, bundle["rms_m_s"], before=True)
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def _read_rows(path):
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def _pinned_files():
    result = {}
    for path in (SOURCE, PROTOCOL, Path(__file__).resolve(), ordered.ROOT / "runs.jsonl"):
        name = path.relative_to(fit.ROOT).as_posix()
        reference = fit.git_state.command("show", "HEAD:" + name)
        if reference != release.canonical(path):
            raise ValueError(f"commit the preregistered source or reference before fitting {name}")
        result[name] = hashlib.sha256(reference).hexdigest()
    return result


def _cohort_keys(development):
    keys = ordered_keys(development.trial_ids, development.start_frames, development.fish_indices)
    return score_order_hash(keys)


def _configuration(development):
    pinned = _pinned_files()
    _, parent_hash, _ = release.verify_lock()
    _, cap_hash = capacity.verify_lock()
    return {"pinned_files_canonical_lf_sha256": pinned, "primary_lock_sha256": parent_hash,
            "capacity_lock_sha256": cap_hash, "development_order_sha256": _cohort_keys(development),
            "gpu": torch.cuda.get_device_name(), "arms": list(ARMS), "width": WIDTH, "detail_scale": DETAIL_SCALE,
            "charged_parameters": PARAMETERS, "edge_offsets": list(EDGE_OFFSETS), "edge_order": EDGE_ORDER,
            "relative_limit": RELATIVE_LIMIT, "invariant_attention": "prefix_neighbor", "neighbor_weight": .5,
            "seeds": list(fit.SEEDS), "budget": BUDGET, "optimizer_updates": fit.UPDATES,
            "batch_size": fit.BATCH, "learning_rate": fit.LR, "initialization_seed_offset": INITIALIZATION_OFFSET,
            "primary_contrast": list(PAIRS[0])}


@torch.no_grad()
def _identity(validation, bundle):
    first_seed = fit.SEEDS[0]
    reference, _ = fit.build("frozen", first_seed, bundle)
    sample = validation[:64]
    latent, logdet = reference(sample)
    common_initializer = None
    output = {}
    for arm in ARMS:
        torch.manual_seed(first_seed + INITIALIZATION_OFFSET)
        model, _ = build(arm, first_seed, bundle)
        current = model.correction.state_dict()
        if common_initializer is None:
            common_initializer = current
        if set(current) != set(common_initializer):
            raise ValueError("the matched arms have different parameter structures")
        for key in current:
            torch.testing.assert_close(current[key], common_initializer[key], rtol=0, atol=0)
        observed, increment = model(sample)
        recovery, inverse_ld = model.inverse(observed)
        errors = {"init_latent_error": float((observed - latent).abs().amax()),
                  "init_logdet_error": float((increment - logdet).abs().amax()),
                  "init_physical_closure": float((recovery - sample).abs().amax()),
                  "init_logdet_closure": float((increment + inverse_ld).abs().amax())}
        if max(errors.values()) > 1e-10:
            raise FloatingPointError((arm, errors))
        count = sum(value.numel() for value in model.correction.parameters())
        if count != PARAMETERS:
            raise ValueError(f"matched arm {arm} has {count} parameters, expected {PARAMETERS}")
        output[arm] = errors | {"parameters": count}
    output["marginal_fitted_map_agreement"] = _marginal_map_agreement(sample, bundle)
    return output


def _marginal_map_agreement(sample, bundle):
    seed = fit.SEEDS[0]
    archived = _controls()["prefix_neighbor", seed]
    path = ordered.ROOT / archived["local_checkpoint"]
    if file_sha256(path) != archived["checkpoint_sha256"]:
        raise ValueError("the archived marginal checkpoint has changed")
    original, prior = ordered.build("prefix_neighbor", seed, bundle)
    marginal, _ = build("marginal", seed, bundle)
    state = torch.load(path, map_location="cpu", weights_only=True)
    original.correction.load_state_dict(state)
    marginal.correction.load_state_dict(state)
    latent = prior.sample(len(sample), fit.TOKENS, 2, generator=torch.Generator().manual_seed(759111))
    parity = {}
    for direction, inputs in (("forward", sample), ("inverse", latent)):
        reference_state, reference_ld = getattr(original, direction)(inputs)
        actual_state, actual_ld = getattr(marginal, direction)(inputs)
        parity[direction] = {"state_max_error": float((actual_state - reference_state).abs().amax()),
                             "logdet_max_error": float((actual_ld - reference_ld).abs().amax())}
    if max(error for errors in parity.values() for error in errors.values()) > 1e-10:
        raise FloatingPointError(parity)
    return parity


def _controls():
    archive = fit.ledger() + capacity.ledger() + _read_rows(ordered.ROOT / "runs.jsonl")
    selected = [row for row in archive if row["budget"] == BUDGET and row["name"] in CONTROLS]
    result = {(row["name"], row["seed"]): row for row in selected}
    expected = {(arm, seed) for arm in CONTROLS for seed in fit.SEEDS}
    if set(result) != expected or len(result) != len(selected):
        raise ValueError("the archived matched-development baselines are incomplete or duplicated")
    return result


def _publish(rows, development, validation, bundle):
    lookup = {(row["name"], row["seed"]): row for row in rows} | _controls()
    definitions = {str(trial): (int(group), str(illumination)) for trial, group, illumination in
                   zip(development.trial_ids, development.group_sizes, development.illuminations, strict=True)}
    design = TrialDesign(development.trial_ids, definitions, release.SEED, release.DRAWS)
    names = (*ARMS, *CONTROLS)
    arrays = {arm: np.asarray([lookup[arm, seed]["validation"]["window_losses"] for seed in fit.SEEDS]) for arm in names}
    bypasses, bypass_closures = _fixed_weight_bypasses(rows, validation, bundle)
    arrays |= bypasses
    paired = {f"{a}_minus_{b}": design.contrast(arrays[a], arrays[b]) for a, b in PAIRS}
    comparisons = {"scope": "Fixed-update Liu zebrafish train and reused development only",
                   "units": "nats per physical two-coordinate velocity", "trial_design": design.metadata(),
                   "seeds": list(fit.SEEDS), "development_order_sha256": _cohort_keys(development),
                   "nll": {name: design.arm(matrix) for name, matrix in arrays.items() if name in names}, "paired": paired,
                   "fixed_weight_joint_bypasses": {"scope": "Descriptive fixed-weight branch reassignments",
                                                    "against_joint": {name: design.contrast(matrix, arrays["joint"])
                                                                      for name, matrix in bypasses.items()},
                                                    "closures": bypass_closures},
                   "fits": {arm: [{key: lookup[arm, seed][key] for key in
                                    ("seed", "updates", "parameters", "setup_seconds", "training_seconds")}
                                   for seed in fit.SEEDS] for arm in names},
                   "primary_development_criterion": paired["relative_minus_marginal"]["equal_stratum_one_sided_95_upper"] < 0,
                   "independent_fp64_replay": _replay(rows, arrays, validation, bundle)}
    np.savez_compressed(ROOT / "development_scores.npz", trial=development.trial_ids, fish=development.fish_indices,
                        frame=development.start_frames, group=development.group_sizes, light=development.illuminations,
                        seed=np.asarray(fit.SEEDS), **arrays)
    _package(rows)
    io.write(ROOT / "summary.json", comparisons)


@torch.no_grad()
def _fixed_weight_bypasses(rows, validation, bundle):
    outputs = {"joint_relative_disabled": [], "joint_marginal_disabled": []}
    closures = {}
    for seed in fit.SEEDS:
        row, = [item for item in rows if (item["name"], item["seed"]) == ("joint", seed)]
        path = ROOT / row["local_checkpoint"]
        if file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError(f"the joint checkpoint changed for seed {seed}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        for geometry, label in (("marginal", "joint_relative_disabled"), ("relative", "joint_marginal_disabled")):
            model, prior = build(geometry, seed, bundle)
            model.correction.load_state_dict(state)
            score = fit.evaluate(model, prior, validation)
            outputs[label].append(score["window_losses"])
            closures[f"{label}/{seed}"] = {key: value for key, value in score.items() if key.endswith("max") or key.endswith("m_s")}
    return {name: np.asarray(items) for name, items in outputs.items()}, closures


@torch.no_grad()
def _replay(rows, arrays, validation, bundle):
    chart = CholeskyReplay(bundle["center"], bundle["coloring"])
    mixture = bundle["mixture"]
    points = np.linspace(0, len(validation) - 1, 128, dtype=np.int64)
    result = {}
    for row in rows:
        arm, seed = row["name"], row["seed"]
        path = ROOT / row["local_checkpoint"]
        if file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError(f"a saved checkpoint changed for {arm}/{seed}")
        model, _ = build(arm, seed, bundle)
        model.correction.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        replay = RawVelocityReplay(chart, model.common, model.correction, bundle["rms_m_s"], True)
        recomputed = physical_losses(replay, validation[points], mixture)
        original = arrays[arm][fit.SEEDS.index(seed), points]
        parity = float(np.max(np.abs(recomputed - original)))
        if parity > 1e-10:
            raise FloatingPointError((arm, seed, parity))
        result[f"{arm}/{seed}"] = {"score_windows": len(points), "max_score_error": parity,
                                   "scoring_and_sampling": compare_directions(replay, model, validation[points[:32]], mixture)}
    return result


def _package(rows):
    paths = [ROOT / row["local_checkpoint"] for row in rows]
    info = {path.name: file_sha256(path) for path in paths}
    with ZipFile(ROOT / "portable_correction_checkpoints.zip", mode="w", compression=ZIP_DEFLATED) as bundle:
        for path in paths:
            bundle.write(path, path.name)
        bundle.writestr("sha256.json", json.dumps(info, indent=2) + "\n")


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "summary.json").exists():
        raise FileExistsError("preserve the existing relative-detail screen")
    train, development = data.load_split("train"), data.load_split("development")
    settings = _configuration(development)
    config = ROOT / "config.json"
    if config.exists() and json.loads(config.read_bytes()) != settings:
        raise ValueError("the existing development configuration differs")
    io.write(config, settings)
    bundle = fit.read_bundle()
    validation = fit.jitter(development.velocities, "development")
    identity = _identity(validation, bundle)
    io.write(ROOT / "identity_audit.json", identity)
    training = fit.jitter(train.velocities, "train").cuda().float()
    sampling = fit.sampling_weights(train).cuda().float()
    ledger = ROOT / "runs.jsonl"
    rows = _read_rows(ledger)
    completed = {(row["name"], row["seed"]) for row in rows}
    expected = {(arm, seed) for arm in ARMS for seed in fit.SEEDS}
    if len(completed) != len(rows) or not completed <= expected:
        raise ValueError("the saved development ledger has unexpected rows")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a checkpoint in the resumed development ledger changed")
    for index, seed in enumerate(fit.SEEDS):
        for arm in ARMS[index:] + ARMS[:index]:
            if (arm, seed) in completed:
                continue
            torch.manual_seed(seed + INITIALIZATION_OFFSET)
            model, prior = build(arm, seed, bundle, exact=False)
            progress = fit.optimize(model, prior, training, sampling, seed, BUDGET)
            fixed_state = {name: value.detach().cpu() for name, value in model.correction.state_dict().items()}
            del model, prior
            gc.collect()
            torch.cuda.empty_cache()
            exact, prior = build(arm, seed, bundle)
            exact.correction.load_state_dict(fixed_state)
            score = fit.evaluate(exact, prior, validation)
            name = f"{BUDGET}_{arm}_{seed}.pt"
            torch.save(fixed_state, ROOT / name)
            row = progress | {"name": arm, "seed": seed, "budget": BUDGET, "parameters": identity[arm]["parameters"],
                              "validation": score, "local_checkpoint": name, "checkpoint_sha256": file_sha256(ROOT / name)}
            with ledger.open("a", encoding="utf-8") as file:
                file.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            print(arm, seed, score["mean_nll_nats_per_vector"], row["training_seconds"], flush=True)
    print("GPU fitting complete", flush=True)
    _publish(rows, development, validation, bundle)


if __name__ == "__main__":
    main()
