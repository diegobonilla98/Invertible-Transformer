import gc
import hashlib
import json
import statistics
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
from experiments.noaa_monomial_placement import Correction
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.zebrafish_physical_replay import CholeskyReplay, RawVelocityReplay, compare_directions, physical_losses
from experiments.zebrafish_trial_statistics import TrialDesign, ordered_keys, score_order_hash
from src.candidates.coherent_independent_phase import CoherentIndependentPhaseWindowTransport


ROOT = Path(__file__).parent / "results" / "stage_e_zebrafish_independent_phase_v1"
SOURCE = fit.ROOT / "src/candidates/coherent_independent_phase.py"
PROTOCOL = fit.ROOT / "research/zebrafish_independent_phase_protocol.md"
REFERENCE_ORDER = "5ded05f500091c45f911ff3277bfbb1e1cb1dbd0ea1cb6e50ef919a1304931c0"
ARMS = ("relative_addon", "marginal_addon")
CONTROLS = ("pre_temporal", "post_temporal", "prefix_neighbor")
COMPARISONS = (("relative_addon", "marginal_addon"), ("relative_addon", "pre_temporal"),
               ("marginal_addon", "pre_temporal"), ("relative_addon", "post_temporal"),
               ("marginal_addon", "post_temporal"), ("relative_addon", "prefix_neighbor"),
               ("marginal_addon", "prefix_neighbor"))
WIDTH, ADDON_WIDTH, PARAMETERS = 19, 9, 2176
DETAIL_SCALE = .01
NEIGHBOR_WEIGHT = .5
EDGE_OFFSETS = (0, 1)
EDGE_GUARD = "original"
ADDON_LIMIT = 1.6
ADDON_ORDERS = {"relative": 1, "marginal": 2}
INITIALIZATION_OFFSET = 81173
PROFILE_WARMUP, PROFILE_BURSTS, PROFILE_REPLAYS = 5, 5, 20
SCORE_CASES = 128


def build(arm, seed, bundle, exact=True, *, addon=True):
    if arm not in ARMS:
        raise ValueError(f"unknown independent phase arm {arm}")
    baseline, prior = fit.build("frozen", seed, bundle)
    mode = arm.removesuffix("_addon")
    layers = (CoherentIndependentPhaseWindowTransport(branch=mode if addon else "none", addon_context_width=ADDON_WIDTH,
                                                       addon_limit=ADDON_LIMIT, addon_order=ADDON_ORDERS[mode],
                                                       edge_offsets=EDGE_OFFSETS, edge_guard=EDGE_GUARD,
                                                       detail_scale=DETAIL_SCALE, width=WIDTH,
                                                       order="prefix_neighbor", neighbor_weight=NEIGHBOR_WEIGHT,
                                                       independent_axes=True, antipodal="circular") for _ in range(2))
    correction = Correction(fit.AdjacentPass(layer, shifted=bool(stage)) for stage, layer in enumerate(layers))
    model = fit.MotionDensity(baseline.chart, baseline.common, correction, bundle["rms_m_s"], before=True)
    count = sum(value.numel() for value in correction.parameters())
    if count != PARAMETERS:
        raise ValueError(f"{arm} has {count} parameters, expected {PARAMETERS}")
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def _read_rows(path):
    if not path.exists():
        return []
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()]


def _key(row):
    return row["budget"], row["name"], row["seed"]


def _source_receipt():
    dependencies = (SOURCE, PROTOCOL, Path(__file__).resolve(), ordered.ROOT / "runs.jsonl",
                    fit.ROOT / "src/candidates/coherent_relative_phase.py", fit.ROOT / "src/candidates/coherent_phase_ordered.py")
    hashes = {}
    for path in dependencies:
        name = path.relative_to(fit.ROOT).as_posix()
        pinned = fit.git_state.command("show", "HEAD:" + name)
        if release.canonical(path) != pinned:
            raise ValueError(f"pin exact experiment source and reference {name}")
        hashes[name] = hashlib.sha256(pinned).hexdigest()
    _, parent_hash, _ = release.verify_lock()
    _, capacity_hash = capacity.verify_lock()
    return {"pinned_files_canonical_lf_sha256": hashes, "primary_lock_sha256": parent_hash,
            "capacity_lock_sha256": capacity_hash, "width": WIDTH, "addon_context_width_per_head": ADDON_WIDTH,
            "parameters": PARAMETERS, "trainable_arms": list(ARMS), "archived_controls": list(CONTROLS),
            "edge_offsets": list(EDGE_OFFSETS), "detail_scale": DETAIL_SCALE, "neighbor_weight": NEIGHBOR_WEIGHT,
            "edge_guard": EDGE_GUARD, "addon_center_limit": ADDON_LIMIT, "addon_harmonic_orders": ADDON_ORDERS,
            "seeds": list(fit.SEEDS), "budgets": list(fit.BUDGETS), "fixed_updates": fit.UPDATES,
            "fixed_optimizer_seconds": fit.SECONDS, "batch_size": fit.BATCH, "learning_rate": fit.LR,
            "initialization_seed_offset": INITIALIZATION_OFFSET, "development_order_sha256": REFERENCE_ORDER,
            "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}


@torch.no_grad()
def _identity(validation, bundle):
    seed = fit.SEEDS[0]
    sample = validation[:64]
    frozen, _ = fit.build("frozen", seed, bundle)
    reference, reference_ld = frozen(sample)
    initializer = None
    result = {}
    for arm in ARMS:
        torch.manual_seed(seed + INITIALIZATION_OFFSET)
        model, _ = build(arm, seed, bundle)
        current = model.correction.state_dict()
        if initializer is None:
            initializer = current
        if current.keys() != initializer.keys():
            raise ValueError("equal arms must share their parameter structure")
        for key in current:
            torch.testing.assert_close(current[key], initializer[key], atol=0, rtol=0)
        latent, ld = model(sample)
        readback, ild = model.inverse(latent)
        values = {"forward_state_error": float((latent - reference).abs().amax()),
                  "forward_ld_error": float((ld - reference_ld).abs().amax()),
                  "state_closure_error": float((readback - sample).abs().amax()),
                  "ld_closure_error": float((ld + ild).abs().amax())}
        if max(values.values()) > 1e-10:
            raise FloatingPointError((arm, values))
        result[arm] = values | {"parameters": PARAMETERS}
    return result


def _controls():
    all_rows = fit.ledger() + capacity.ledger() + _read_rows(ordered.ROOT / "runs.jsonl")
    chosen = [row for row in all_rows if row["name"] in CONTROLS]
    found = {_key(row): row for row in chosen}
    expected = {(budget, arm, seed) for budget in fit.BUDGETS for arm in CONTROLS for seed in fit.SEEDS}
    if set(found) != expected or len(found) != len(chosen):
        raise ValueError("missing or duplicate matched historical development control")
    return found


@torch.no_grad()
def _captured_profile(transform, inputs):
    stream = torch.cuda.Stream()
    current = torch.cuda.current_stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(PROFILE_WARMUP):
            transform(inputs)
    current.wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = transform(inputs)
    graph.replay()
    torch.cuda.synchronize()
    durations = []
    for _ in range(PROFILE_BURSTS):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(PROFILE_REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        durations.append(start.elapsed_time(end) / PROFILE_REPLAYS)
    if not all(torch.isfinite(value).all() for value in output):
        raise FloatingPointError("nonfinite CUDA graph profiling output")
    return {"cuda_event_ms": durations, "median_ms": statistics.median(durations)}


@torch.no_grad()
def _profile(rows, training, bundle):
    seed = fit.SEEDS[0]
    inputs = (training[:fit.BATCH] / bundle["rms_m_s"]).contiguous()
    latent = torch.randn(inputs.shape, dtype=torch.float32, generator=torch.Generator().manual_seed(759111)).cuda()
    output = {"scope": "FP32 CUDA graph replay of the correction with its analytic logdet. No chart, common flow or optimizer.",
              "shape": list(inputs.shape), "model_seed": seed, "bursts": PROFILE_BURSTS,
              "replays_per_burst": PROFILE_REPLAYS, "models": {}}
    checkpoint = {row["name"]: row for row in rows if row["budget"] == "updates" and row["seed"] == seed}
    for name in (*ARMS, "pre_temporal"):
        if name == "pre_temporal":
            old = _controls()["updates", name, seed]
            model, _ = capacity.build(name, seed, bundle, exact=False)
            path = capacity.ROOT / old["local_checkpoint"]
            expected = old["checkpoint_sha256"]
        else:
            model, _ = build(name, seed, bundle, exact=False)
            path = ROOT / checkpoint[name]["local_checkpoint"]
            expected = checkpoint[name]["checkpoint_sha256"]
        if file_sha256(path) != expected:
            raise ValueError(f"GPU profiling checkpoint hash mismatch {name}")
        model.correction.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        output["models"][name] = {"forward_with_logdet": _captured_profile(model.correction, inputs),
                                  "inverse_with_logdet": _captured_profile(model.correction.inverse, latent)}
    return output


@torch.no_grad()
def _audit(rows, validation, bundle):
    chart = CholeskyReplay(bundle["center"], bundle["coloring"])
    mixture = bundle["mixture"]
    ids = np.linspace(0, len(validation) - 1, SCORE_CASES, dtype=np.int64)
    parity, bypasses = {}, {}
    for row in rows:
        budget, name, seed = _key(row)
        path = ROOT / row["local_checkpoint"]
        if file_sha256(path) != row["checkpoint_sha256"]:
            raise ValueError(f"changed weight bytes {name}/{seed}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model, _ = build(name, seed, bundle)
        model.correction.load_state_dict(state)
        model_replay = RawVelocityReplay(chart, model.common, model.correction, model.scale, before=True)
        check = physical_losses(model_replay, validation[ids], mixture)
        claimed = np.asarray(row["validation"]["window_losses"])[ids]
        error = float(np.max(np.abs(check - claimed)))
        if error > 1e-10:
            raise FloatingPointError((budget, name, seed, error))
        receipt = compare_directions(model_replay, model, validation[ids[:32]], mixture)
        parity[f"{budget}/{name}/{seed}"] = {"score_windows": len(ids), "max_score_error": error, **receipt}
        disabled, prior = build(name, seed, bundle, addon=False)
        disabled.correction.load_state_dict(state)
        bypasses[budget, name, seed] = fit.evaluate(disabled, prior, validation)
    return parity, bypasses


def _publish(rows, development, validation, bundle, profile):
    fits = {_key(row): row for row in rows} | _controls()
    definitions = {str(trial): (int(group), str(light)) for trial, group, light in
                   zip(development.trial_ids, development.group_sizes, development.illuminations, strict=True)}
    design = TrialDesign(development.trial_ids, definitions, release.SEED, release.DRAWS)
    parity, bypasses = _audit(rows, validation, bundle)
    summary = {"scope": "Pinned Liu train and reused development only", "units": "nats per physical two-coordinate velocity",
               "development_order_sha256": REFERENCE_ORDER, "trial_design": design.metadata(),
               "independent_fp64_replay": parity, "cuda_graph_local_profile": profile, "budgets": {}}
    score_archive = {"trial": development.trial_ids, "start_frame": development.start_frames,
                     "fish": development.fish_indices, "illumination": development.illuminations,
                     "group_size": development.group_sizes, "seed": np.asarray(fit.SEEDS)}
    for budget in fit.BUDGETS:
        raw = {name: np.asarray([fits[budget, name, seed]["validation"]["window_losses"] for seed in fit.SEEDS])
               for name in (*ARMS, *CONTROLS)}
        paired = {f"{left}_minus_{right}": design.contrast(raw[left], raw[right]) for left, right in COMPARISONS}
        off = {name: np.asarray([bypasses[budget, name, seed]["window_losses"] for seed in fit.SEEDS]) for name in ARMS}
        raw_off = {f"{name}_off": values for name, values in off.items()}
        score_archive |= {f"{budget}__{name}": values for name, values in (raw | raw_off).items()}
        summary["budgets"][budget] = {
            "losses": {name: design.arm(values) for name, values in raw.items()}, "paired": paired,
            "fixed_weight_addon_off_minus_active": {name: design.contrast(off[name], raw[name]) for name in ARMS},
            "bypass_closures": {name: [{key: value for key, value in bypasses[budget, name, seed].items()
                                         if key.endswith("max") or key.endswith("m_s")} for seed in fit.SEEDS] for name in ARMS},
            "fits": {name: [{field: fits[budget, name, seed][field] for field in
                              ("seed", "updates", "parameters", "setup_seconds", "training_seconds")} for seed in fit.SEEDS]
                     for name in raw},
        }
    summary["primary_development_criterion"] = summary["budgets"]["updates"]["paired"][
        "relative_addon_minus_marginal_addon"]["equal_stratum_one_sided_95_upper"] < 0
    np.savez_compressed(ROOT / "development_scores.npz", **score_archive)
    with ZipFile(ROOT / "portable_correction_checkpoints.zip", mode="w", compression=ZIP_DEFLATED) as archive:
        digests = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
        for name in digests:
            archive.write(ROOT / name, name)
        archive.writestr("sha256.json", json.dumps(digests, indent=2) + "\n")
    io.write(ROOT / "summary.json", summary)


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(exist_ok=True, parents=True)
    if (ROOT / "summary.json").exists():
        raise FileExistsError("preserve the existing independent phase development evidence")
    settings = _source_receipt()
    cfg = ROOT / "config.json"
    if cfg.exists() and json.loads(cfg.read_bytes()) != settings:
        raise ValueError("refuse resume with a different development configuration")
    io.write(cfg, settings)
    train, development = data.load_split("train"), data.load_split("development")
    development_keys = ordered_keys(development.trial_ids, development.start_frames, development.fish_indices)
    if score_order_hash(development_keys) != REFERENCE_ORDER:
        raise ValueError("development input case IDs or ordering changed")
    bundle = fit.read_bundle()
    validation = fit.jitter(development.velocities, "development")
    io.write(ROOT / "identity_audit.json", _identity(validation, bundle))
    training = fit.jitter(train.velocities, "train").cuda().float()
    weights = fit.sampling_weights(train).cuda().float()
    journal = ROOT / "runs.jsonl"
    rows = _read_rows(journal)
    recorded = {_key(row) for row in rows}
    expected = {(budget, name, seed) for budget in fit.BUDGETS for name in ARMS for seed in fit.SEEDS}
    if len(recorded) != len(rows) or not recorded <= expected:
        raise ValueError("development ledger contains an unauthorized or duplicate fit")
    for row in rows:
        if file_sha256(ROOT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("the resumed checkpoint changed")
    for index, seed in enumerate(fit.SEEDS):
        for budget_index, budget in enumerate(fit.BUDGETS):
            arms = ARMS if (index + budget_index) % 2 == 0 else ARMS[::-1]
            for name in arms:
                if (budget, name, seed) in recorded:
                    continue
                torch.manual_seed(seed + INITIALIZATION_OFFSET)
                model, prior = build(name, seed, bundle, exact=False)
                stats = fit.optimize(model, prior, training, weights, seed, budget)
                state = {k: v.detach().cpu() for k, v in model.correction.state_dict().items()}
                del model, prior
                gc.collect()
                torch.cuda.empty_cache()
                model, prior = build(name, seed, bundle)
                model.correction.load_state_dict(state)
                scores = fit.evaluate(model, prior, validation)
                checkpoint = f"{budget}_{name}_{seed}.pt"
                torch.save(state, ROOT / checkpoint)
                row = stats | {"name": name, "budget": budget, "seed": seed, "parameters": PARAMETERS,
                               "local_checkpoint": checkpoint, "checkpoint_sha256": file_sha256(ROOT / checkpoint),
                               "validation": scores}
                with journal.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(budget, name, seed, scores["mean_nll_nats_per_vector"], stats["updates"], flush=True)
    profile = _profile(rows, training, bundle)
    io.write(ROOT / "cuda_graph_profile.json", profile)
    del training, weights
    torch.cuda.empty_cache()
    print("GPU complete", flush=True)
    _publish(rows, development, validation, bundle, profile)


if __name__ == "__main__":
    main()
