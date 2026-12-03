import copy
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiments import stage_d_sparse_banded_pair_polar as sparse
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_d_fashion import FILES
from experiments.stage_d_feature_backend import build_model as reference
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from experiments.stage_e_noaa_wind import write
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport
from src.evaluators.synthetic import gaussian_log_density


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_d_sparse_banded_fit_v1"
PROTOCOL = ROOT / "research" / "sparse_banded_image_protocol.md"
DEVICE = "cuda"
SEEDS = (8123, 8147, 8161)
MODELS = (*sparse.SCHEDULES, "dense_coupling", "linear_coupling", "two_torus")
BUDGETS = ("updates", "wall_time")
STEPS = 600
SECONDS = 10.0
BATCH_SIZE = 64
DIMENSION = 784
BOOTSTRAP_DRAWS = 4000
BOOTSTRAP_SEED = 84017
DEQUANTIZATION_SEED = 111007
NORMALIZATION_SEED = 35100
ACTIVE_SEED = None


def build(name, backend):
    if name in sparse.SCHEDULES:
        model = sparse.build_model(name)
        if backend == "fused":
            for block in model.modules():
                if isinstance(block, BandedPairPolarTransport):
                    block.flow.spline_builder = fused_quadratic_spline
        return model
    model = reference("direct_fused" if name == "two_torus" else "dense_fused")
    if name == "linear_coupling":
        for layer in model.layers:
            layer.mixer.kernel = "linear"
    return model


def backend_audit():
    torch.manual_seed(83982)
    generator = torch.Generator(device=DEVICE).manual_seed(83983)
    checks = []
    for name in sparse.SCHEDULES:
        native = build(name, "native")
        with torch.no_grad():
            sparse.activate(native)
        fused = build(name, "fused").to(DEVICE)
        native = native.to(DEVICE)
        fused.load_state_dict(native.state_dict())
        state = torch.randn((4, 49, 16), device=DEVICE, generator=generator)
        state[1, 2::9] = 0
        state[2, ::7] *= 1e4
        state[3, ::3] *= 0.02
        probe = torch.randn(state.shape, device=DEVICE, generator=generator) / DIMENSION
        ld = torch.randn(len(state), device=DEVICE, generator=generator) / DIMENSION
        for direction in (False, True):
            values = signatures(native, state, direction, probe, ld)
            observed = signatures(fused, state, direction, probe, ld)
            errors = [difference(a, b) for a, b in zip(values, observed, strict=True)]
            checks.append({"name": name, "inverse": direction, "state": errors[0], "logdet": errors[1],
                           "input_vjp": errors[2], "parameter_vjp": max(errors[3:])})
    valid = all(row["state"] < 6e-6 and row["logdet"] < 1e-4 and row["input_vjp"] < 1e-4
                and row["parameter_vjp"] < 1e-4 for row in checks)
    return {"selected_pair_backend": "fused" if valid else "native", "checks": checks}


def captured(model, first):
    return CapturedFlowUpdate(model, first, 0.0025, 0.0001, DIMENSION)


def capture_audit(name, backend, train, mean, scale, factory=build):
    torch.manual_seed(84047)
    source = factory(name, backend).to(DEVICE)
    replay = copy.deepcopy(source)
    generator = torch.Generator(device=DEVICE).manual_seed(84059)
    examples = preprocess(train[:3 * BATCH_SIZE], generator, mean, scale)[0]
    opt = torch.optim.AdamW(source.parameters(), lr=0.0025, weight_decay=0.0001, capturable=True)
    graph = captured(replay, examples[:BATCH_SIZE])
    errors = []
    for batch in examples.split(BATCH_SIZE):
        opt.zero_grad(set_to_none=True)
        expected = apply_training_update(source, opt, batch, DIMENSION)
        observed = graph(batch)
        errors.append(float((expected - observed).abs()))
    with torch.no_grad():
        expected = source(examples[:12])
        observed = replay(examples[:12])
    checks = {"loss_max": max(errors), "state_normalized_max": difference(expected[0], observed[0]),
              "logdet_normalized_max": difference(expected[1], observed[1])}
    if not max(checks.values()) < 2e-4:
        raise FloatingPointError((name, checks))
    return checks


@torch.no_grad()
def measure(model, states, correction):
    output = []
    for batch, change in zip(states.split(192), correction.split(192), strict=True):
        latent, determinant = model(batch)
        output.append(8 - (gaussian_log_density(latent) + determinant + change).double() / (DIMENSION * math.log(2)))
    scores = torch.cat(output).cpu().numpy()
    observed = states[::79][:48]
    independent = torch.randn(observed.shape, device=DEVICE, generator=torch.Generator(device=DEVICE).manual_seed(84067))
    latent, first = model(observed)
    recovered, second = model.inverse(latent)
    generated, third = model.inverse(independent)
    reversed_, fourth = model(generated)
    closure = {"data_relative_l2": float((recovered - observed).norm() / observed.norm()),
               "latent_relative_l2": float((reversed_ - independent).norm() / independent.norm()),
               "observed_max_abs_logdet_cycle": float((first + second).abs().max()),
               "latent_max_abs_logdet_cycle": float((third + fourth).abs().max())}
    if not np.isfinite(scores).all() or not all(math.isfinite(x) for x in closure.values()):
        raise FloatingPointError("nonfinite development likelihood or loop")
    return {"development_bpd": float(scores.mean()), "per_image_bpd": scores.tolist(), "closure": closure}


def fit(name, budget, seed, backend, train, states, changes, mean, scale, factory=build, output=OUTPUT):
    torch.manual_seed(seed)
    model = factory(name, backend).to(DEVICE)
    template = preprocess(train[:BATCH_SIZE], torch.Generator(device=DEVICE).manual_seed(seed + 3007), mean, scale)[0]
    updater = captured(model, template)
    random = torch.Generator(device=DEVICE).manual_seed(seed + 50055)
    count, duration = 0, 0.0
    started = time.perf_counter()
    while (count < STEPS if budget == "updates" else duration < SECONDS):
        batchcount = min(8, STEPS - count) if budget == "updates" else 8
        indices = torch.randint(len(train), (batchcount, BATCH_SIZE), generator=random, device=DEVICE)
        for index in indices.unbind(0):
            state = preprocess(train[index], random, mean, scale)[0]
            updater(state)
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        count += batchcount
    setup, final_loss = updater.setup_seconds, float(updater.loss)
    del updater
    checkpoint = f"{budget}_{name}_{seed}.pt"
    evaluation = measure(model.eval(), states, changes)
    torch.save({"model": model.state_dict(), "logit_mean": mean.cpu(), "logit_std": scale.cpu(),
                "seed": seed, "name": name, "budget": budget, "backend": backend}, output / checkpoint)
    return {"name": name, "seed": seed, "budget": budget, "parameters": sum(p.numel() for p in model.parameters()),
            "completed_updates": count, "training_seconds": duration, "capture_setup_seconds": setup, "train_loss": final_loss,
            "checkpoint": checkpoint, **evaluation}


def interval(difference_by_image):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    count = len(difference_by_image)
    draws = [difference_by_image[rng.integers(count, size=(min(128, BOOTSTRAP_DRAWS - i), count))].mean(axis=-1)
             for i in range(0, BOOTSTRAP_DRAWS, 128)]
    return np.quantile(np.concatenate(draws), (0.025, 0.975)).tolist()


def summarize(rows, models=MODELS, comparisons=None):
    output = {}
    if comparisons is None:
        comparisons = [(candidate, "uniform_bands_width") for candidate in sparse.SCHEDULES if candidate != "uniform_bands_width"]
        comparisons += [("sparse_bands_and_width", "sparse_width_control"), ("sparse_bands_early", "sparse_bands_late")]
        comparisons += [(candidate, baseline) for candidate in sparse.SCHEDULES
                        for baseline in ("linear_coupling", "dense_coupling", "two_torus")]
    for budget in BUDGETS:
        by_arm = {name: sorted([row for row in rows if row["name"] == name and row["budget"] == budget],
                               key=lambda row: row["seed"]) for name in models}
        arrays = {name: np.asarray([row["per_image_bpd"] for row in group]) for name, group in by_arm.items()}
        arms = {name: {"bpd": float(xs.mean()), "seed_sd": float(xs.mean(axis=1).std(ddof=1)),
                       "seed_means_bpd": xs.mean(axis=1).tolist(),
                       "parameters": group[0]["parameters"],
                       "mean_updates": float(np.mean([row["completed_updates"] for row in group])),
                       "mean_wall_time": float(np.mean([row["training_seconds"] for row in group]))}
                for name, xs in arrays.items() if (group := by_arm[name])}
        contrast = {}
        for candidate, baseline in comparisons:
            diff = (arrays[candidate] - arrays[baseline])
            contrast[f"{candidate}_minus_{baseline}"] = {"bpd": float(diff.mean()),
                                                         "paired_image_95": interval(diff.mean(axis=0)),
                                                         "seed_differences": diff.mean(axis=1).tolist()}
        output[budget] = {"arms": arms, "pairwise": contrast}
    return output


def prepare():
    train, development, digest = load_split(DEVICE)
    train_chart = preprocess(train[:2048], torch.Generator(device=DEVICE).manual_seed(NORMALIZATION_SEED))
    mean, scale = train_chart.mean(dim=(0, 1)), train_chart.std(dim=(0, 1))
    dev_rng = torch.Generator(device=DEVICE).manual_seed(DEQUANTIZATION_SEED)
    parts = [preprocess(batch, dev_rng, mean, scale) for batch in development.split(192)]
    state, correction = (torch.cat(group) for group in zip(*parts, strict=True))
    return train, state, correction, mean, scale, digest


def run(output, protocol, models, factory, parity_function, comparisons=None):
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    output.mkdir(parents=True, exist_ok=True)
    parity_file = output / "backend_parity.json"
    if not parity_file.exists():
        write(parity_file, parity_function())
    backend = json.loads(parity_file.read_text(encoding="utf-8"))["selected_pair_backend"]
    train, states, changes, mean, scale, split = prepare()
    metadata = {"models": list(models), "seeds": list(SEEDS), "budgets": list(BUDGETS), "steps": STEPS,
                "seconds": SECONDS, "batch": BATCH_SIZE, "learning_rate": 0.0025, "weight_decay": 0.0001,
                "source_md5": FILES["train-images-idx3-ubyte.gz"], "split_sha256": split,
                "protocol_sha256": file_sha256(protocol), "development_count": len(states),
                "train_count": len(train), "validation_noise": DEQUANTIZATION_SEED, "normalization_seed": NORMALIZATION_SEED,
                "pair_backend": backend, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    config = output / "config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf-8")) != metadata:
        raise ValueError("the saved image run uses a different experimental design")
    write(config, metadata)
    audit = output / "capture_audit.json"
    if not audit.exists():
        write(audit, {name: capture_audit(name, backend, train, mean, scale, factory) for name in models})
    runs_path = output / "runs.jsonl"
    rows = [json.loads(line) for line in runs_path.read_text(encoding="utf-8").splitlines()] if runs_path.exists() else []
    seen = {(row["seed"], row["budget"], row["name"]) for row in rows}
    expected = {(seed, budget, name) for seed in SEEDS for budget in BUDGETS for name in models}
    if len(seen) != len(rows) or not seen <= expected:
        raise ValueError("malformed image results")
    for seed in SEEDS if ACTIVE_SEED is None else (ACTIVE_SEED,):
        offset = seed % len(models)
        for budget in BUDGETS:
            for name in models[offset:] + models[:offset]:
                if (seed, budget, name) in seen:
                    continue
                row = fit(name, budget, seed, backend, train, states, changes, mean, scale, factory, output)
                with runs_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print(seed, budget, name, f"{row['development_bpd']:.6f}", row["completed_updates"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(rows) == len(expected):
        write(output / "summary.json", summarize(rows, models, comparisons))


def main():
    run(OUTPUT, PROTOCOL, MODELS, build, backend_audit)


if __name__ == "__main__":
    main()
