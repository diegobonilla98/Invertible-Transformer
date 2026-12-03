import gc
import json
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch
from torch import nn

from experiments import noaa_ndbc_data
from experiments import stage_e_jena_haar_residual as shared
from experiments import stage_e_jena_odds_transformer as temporal
from experiments import stage_e_noaa_wind as noaa
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_e_jena_wind import SHA256, jitter as jena_jitter
from src.architectures.fit import SequenceFlow
from src.architectures.fused_hyperbolic_scaling import FusedSignedFibreTransport, fused_hyperbolic_scaling
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.haar_energy_calibration import HaarConjugate
from src.candidates.signed_fibre_transport import SignedFibreTransport, hyperbolic_scaling


ROOT = Path(__file__).parent / "results" / "stage_e_curved_signed_wind_v1"
PROTOCOL = Path(__file__).resolve().parents[1] / "research" / "curved_signed_wind_protocol.md"
DATASETS = ("noaa", "jena")
CURVED = ("curve_learned", "curve_flat", "curve_blind")
MODELS = (*CURVED, "signed_fused", *noaa.PRIMARY)
BUDGETS = ("updates", "wall_time")
SEEDS = (6611, 6637, 6653)
BOOTSTRAP_SEED = 66613
BOOTSTRAP_DRAWS = 5000
DEVICE = "cuda"
ACTIVE_DATASET = None
ACTIVE_SEED = None


class SwapChannels(nn.Module):
    def __init__(self, transform):
        super().__init__()
        self.transform = transform

    def forward(self, state):
        moved, logdet = self.transform(state.flip((-1,)))
        return moved.flip((-1,)), logdet

    def inverse(self, state):
        moved, logdet = self.transform.inverse(state.flip((-1,)))
        return moved.flip((-1,)), logdet


def build(name, backend="fused"):
    if name not in CURVED:
        return noaa.build(name)
    if backend not in ("fused", "native"):
        raise ValueError(f"unknown scalar backend {backend}")
    levels = iter(range(4))
    family = FusedSignedFibreTransport if backend == "fused" else SignedFibreTransport

    def mixer():
        transform = family(width=12, gauge=0, positional=True, learn_gauge=name != "curve_flat",
                           receiver="energy" if name == "curve_blind" else "signed")
        return SwapChannels(transform) if next(levels) % 2 else transform

    def features(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, 4, feature_factory=features))


@torch.no_grad()
def gauges(model):
    return [float(layer._gauge_strength(layer.project.weight)) if layer.raw_gauge is not None else layer.gauge
            for layer in model.modules() if isinstance(layer, SignedFibreTransport)]


def scalar_signatures(kernel, x, time, state_probe, ld_probe):
    x = x.detach().requires_grad_(True)
    time = time.detach().requires_grad_(True)
    output, ld = kernel(x, time)
    grads = torch.autograd.grad((output, ld), (x, time), (state_probe, ld_probe))
    return (output.detach(), ld.detach(), *grads)


def backend_check():
    generator = torch.Generator(device=DEVICE).manual_seed(66647)
    critical = torch.tensor([0.0, -0.0, 1e-8, -1e-8, 15.99999, 16, 16.00001, -16.00001, -25, 1e25],
                            device=DEVICE, dtype=torch.float64)
    x = torch.cat((critical, -critical, torch.randn(513, device=DEVICE, dtype=torch.float64, generator=generator)))
    time = 4 * (2 * torch.rand(x.shape, device=DEVICE, dtype=torch.float64, generator=generator) - 1)
    time[::4] = 0
    xp = torch.randn(x.shape, device=DEVICE, dtype=torch.float64, generator=generator)
    lp = torch.randn(x.shape, device=DEVICE, dtype=torch.float64, generator=generator)
    good = scalar_signatures(hyperbolic_scaling, x, time, xp, lp)
    reports = {"scalar": {}, "layers": []}
    for dtype in (torch.float64, torch.float32):
        inputs = [v.to(dtype) for v in (x, time, xp, lp)]
        native = scalar_signatures(hyperbolic_scaling, *inputs)
        fused = scalar_signatures(fused_hyperbolic_scaling, *inputs)
        audit = {"native_same_dtype": [difference(a, b) for a, b in zip(native, fused, strict=True)],
                 "native_fp64": [difference(a, b) for a, b in zip(good, fused, strict=True)]}
        assert max(audit["native_fp64"]) < (2e-13 if dtype == torch.float64 else 1e-5), audit
        reports["scalar"][str(dtype)] = audit
    torch.manual_seed(66791)
    unscaled = build("curve_learned", backend="native").to(DEVICE)
    for block in (layer for layer in unscaled.modules() if isinstance(layer, SignedFibreTransport)):
        with torch.no_grad():
            block.raw_gauge.uniform_(-0.45, 0.45, generator=generator)
            block.output.weight.normal_(0, 0.2, generator=generator)
            block.output.bias.normal_(0, 0.15, generator=generator)
    optimized = build("curve_learned").to(DEVICE)
    optimized.load_state_dict(unscaled.state_dict())
    for n in (63, 128, 259):
        state = torch.randn((4, n, 2), device=DEVICE, generator=generator)
        state[1, 2::11] = 0
        state[2, ::7] = 16
        state[3, ::3] *= 1e12
        probe = torch.randn(state.shape, device=DEVICE, generator=generator) / n
        ld = torch.randn(len(state), device=DEVICE, generator=generator) / n
        for inverse in (False, True):
            original = signatures(unscaled, state, inverse, probe, ld)
            replacement = signatures(optimized, state, inverse, probe, ld)
            gaps = [difference(a, b) for a, b in zip(original, replacement, strict=True)]
            assert max(gaps[:2]) < 2e-5 and max(gaps[2:]) < 1e-4, (n, inverse, gaps)
            reports["layers"].append({"tokens": n, "inverse": inverse, "state": gaps[0], "logdet": gaps[1],
                                       "input_vjp": gaps[2], "parameter_vjp": max(gaps[3:])})
    return reports


def measure_backend(training, prior):
    batch = training[:96]
    models = {}
    captured = {}
    for name in ("native", "fused"):
        torch.manual_seed(66821)
        models[name] = temporal.ScoreDirection(build("curve_learned", name).to(DEVICE))
        captured[name] = CapturedFlowUpdate(models[name], batch, 0.0025, 0.0, 256, prior.log_density)
    curves = {name: [] for name in captured}
    for data in training[:12 * len(batch)].split(len(batch)):
        for name, run in captured.items():
            curves[name].append(float(run(data)))
    discrepancy = max(abs(a - b) for a, b in zip(*curves.values(), strict=True))
    assert discrepancy < 1e-4 and all(np.isfinite(curve).all() for curve in curves.values()), curves
    timings = {name: [] for name in curves}
    for repeat in range(6):
        order = tuple(captured) if repeat % 2 == 0 else tuple(reversed(captured))
        for name in order:
            run = captured[name]
            started = time.perf_counter()
            for _ in range(40):
                run(batch)
            torch.cuda.synchronize()
            timings[name].append(1000 * (time.perf_counter() - started) / 40)
    return {"first_12_update_loss_max_abs": discrepancy, "wall_time_ms_per_update": timings,
            "medians_ms": {name: median(values) for name, values in timings.items()},
            "setup_seconds": {name: run.setup_seconds for name, run in captured.items()}}


def prepare_noaa():
    cohorts, audit = noaa_ndbc_data.load_development()
    if json.loads(json.dumps(audit)) != json.loads(noaa_ndbc_data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the NOAA development archives changed")
    file = noaa.OUTPUT / "calibration.pt"
    saved = torch.load(file, map_location="cpu", weights_only=True) if file.is_file() else noaa.fit_calibration(
        noaa.jitter(cohorts["train"]["windows"], noaa.TRAIN_JITTER[0]))
    prepared = noaa.prepare(cohorts, saved)
    source = noaa.jitter(cohorts["development"]["windows"], noaa.DEVELOPMENT_JITTER)
    chart = noaa.PhysicalChart.restore(saved["chart"])
    return (*prepared, cohorts["development"]["months"], chart, source)


@torch.no_grad()
def prepare_jena():
    cohorts = load_development()
    train, held, correction, prior, odds, _, fitted = temporal.prepare_data(cohorts)
    archive = json.loads(shared.REFERENCE.read_text(encoding="utf-8"))
    reference = next(arm for arm in archive["arms"] if arm["name"] == "haar_odds")
    strengths = tuple(reference["strengths"])
    layer = EnergyOddsTree(2, group_size=128).set_strengths(strengths).requires_grad_(False)
    prefix = shared.FrozenPrefix(odds, HaarConjugate(layer.to(DEVICE)))
    train, _ = temporal.transform_batch(prefix, train)
    state, ld = temporal.transform_batch(prefix, held)
    nll = (-(prior.log_density(state) + ld + correction) / 256).cpu().double()
    assert abs(float(nll.mean()) - reference["nll"]) < 2e-6
    calibration = {"static_window_losses": nll.tolist(), "static_nll": float(nll.mean()), "haar_strengths": list(strengths)}
    scale = fitted["initial_scale"]
    multiplicity = torch.full_like(scale, 2)
    multiplicity[[0, -1]] = 1
    total = 2 * (multiplicity * scale.log()).sum()
    chart = noaa.PhysicalChart.restore({"center": fitted["initial_center"], "scale": scale, "logdet": total,
                                       "position": fitted["position"], "lag": fitted["lag"]})
    source = jena_jitter(cohorts["validation"][0], torch.Generator().manual_seed(temporal.CONFIG["jitter_seed"]))
    physical_gap = float((chart.forward(source)[0].float().cuda() - held).abs().max())
    assert physical_gap < 8e-6, physical_gap
    calibration["physical_encoding_gap_max_abs"] = physical_gap
    return (train, held, correction, prior, prefix, calibration,
            cohorts["validation"][1].astype("datetime64[M]"), chart, source)


def summarize(rows, months):
    month = len(np.unique(months))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(month, size=(BOOTSTRAP_DRAWS, month))
    result = {}
    for budget in BUDGETS:
        scores = {}
        fits = {}
        for name in MODELS:
            group = [row for row in rows if row["budget"] == budget and row["name"] == name]
            scores[name] = np.asarray([row["validation"]["window_losses"] for row in group])
            fits[name] = {"nll": float(scores[name].mean()), "seed_sd": float(scores[name].mean(axis=-1).std(ddof=1)),
                          "mean_updates": float(np.mean([row["updates"] for row in group])),
                          "mean_seconds": float(np.mean([row["training_seconds"] for row in group])),
                          "chart_gauges": [row["gauges"] for row in group]}
        comparisons = {name: monthly_bootstrap(scores["curve_learned"].mean(axis=0), scores[name].mean(axis=0), months, draws)
                       for name in MODELS if name != "curve_learned"}
        result[budget] = {"fits": fits, "learned_minus_control": comparisons}
    return result


@torch.no_grad()
def precision(path, prefix, prior, chart, source, preserve_state=False):
    result = {}
    for name in ("curve_learned", "curve_flat", "signed_fused", "shared_linear_affine"):
        recorded = torch.load(path / f"updates_{name}_{SEEDS[0]}.pt", map_location="cpu", weights_only=True)
        rows = {}
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            if preserve_state and dtype in (torch.float64, torch.float32):
                continue
            state_dtype = torch.float32 if preserve_state else dtype
            model = build(name).to(device=DEVICE, dtype=state_dtype).eval()
            stored = {key: value.to(dtype) if value.is_floating_point() else value for key, value in recorded.items()}
            model.load_state_dict(stored)
            rng = torch.Generator(device=DEVICE).manual_seed(67103)
            x = source[:24]
            observed = chart.forward(x)[0].to(device=DEVICE, dtype=state_dtype)
            latent = prior.sample(len(x), 128, 2, generator=rng).to(state_dtype)
            for passes in (1, 4):
                encoded, first = prefix(observed)
                total = first.double()
                for _ in range(passes):
                    encoded, increment = model.inverse(encoded)
                    total = total + increment.double()
                decoded, opposite = encoded, torch.zeros_like(total)
                for _ in range(passes):
                    decoded, increment = model(decoded)
                    opposite = opposite + increment.double()
                recovered, last = prefix.inverse(decoded)
                recovered = chart.inverse(recovered.cpu().double())[0]
                seeded, third = latent, torch.zeros_like(total)
                for _ in range(passes):
                    seeded, increment = model(seeded)
                    third = third + increment.double()
                seeded, increment = prefix.inverse(seeded)
                third = third + increment.double()
                physical = chart.inverse(seeded.cpu().double())[0]
                reverse, fourth = prefix(chart.forward(physical)[0].to(seeded))
                fourth = fourth.double()
                for _ in range(passes):
                    reverse, increment = model.inverse(reverse)
                    fourth = fourth + increment.double()
                row = {"physical_max_abs_m_s": float((recovered - x).abs().max()),
                       "latent_max_abs": float((reverse - latent).abs().max()),
                       "observed_logdet_max_abs": float((total + opposite + last.double()).abs().max()),
                       "latent_logdet_max_abs": float((third + fourth).abs().max())}
                if not all(np.isfinite(value) for value in row.values()):
                    raise FloatingPointError((name, dtype, passes, row))
                label = f"{dtype}_rounded_weights_fp32_state" if preserve_state else str(dtype)
                rows[f"{label}_{4 * passes}_blocks"] = row
        result[name] = rows
    return result


def run(dataset):
    output = ROOT / dataset
    output.mkdir(parents=True, exist_ok=True)
    prep = prepare_noaa() if dataset == "noaa" else prepare_jena()
    train, held, correction, prior, prefix, calibration, months, chart, source = prep
    config = {"protocol_sha256": file_sha256(PROTOCOL), "arms": list(MODELS), "seeds": list(SEEDS),
              "budgets": list(BUDGETS), "windows": len(held), "batch": 96, "steps": 600, "seconds": 8.0,
              "lr": 0.0025, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
              "torch": str(torch.__version__), "gpu": torch.cuda.get_device_name(), "dataset": dataset,
              "input_receipt": file_sha256(noaa_ndbc_data.AUDIT) if dataset == "noaa" else SHA256}
    config_path = output / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("the current comparison does not match the saved run configuration")
    noaa.write(config_path, config)
    noaa.write(output / "calibration.json", calibration)
    if not (output / "capture_audit.json").exists():
        noaa.write(output / "capture_audit.json", {name: shared.audit(name, train, prior, build) for name in MODELS})
    if not (output / "kernel_wall_time.json").exists():
        noaa.write(output / "kernel_wall_time.json", measure_backend(train, prior))
    runs_path = output / "runs.jsonl"
    runs = [json.loads(row) for row in runs_path.read_text(encoding="utf-8").splitlines()] if runs_path.exists() else []
    seen = {(row["seed"], row["budget"], row["name"]) for row in runs}
    expected = {(seed, budget, name) for seed in SEEDS for budget in BUDGETS for name in MODELS}
    if len(seen) != len(runs) or not seen <= expected:
        raise ValueError("archived runs do not match the registered design")
    for seed in SEEDS if ACTIVE_SEED is None else (ACTIVE_SEED,):
        offset = seed % len(MODELS)
        for budget in BUDGETS:
            for name in MODELS[offset:] + MODELS[:offset]:
                if (seed, budget, name) in seen:
                    continue
                row = shared.fit(name, budget, seed, train, held, correction, prior, prefix, factory=build, output=output)
                model = build(name)
                model.load_state_dict(torch.load(output / row["local_checkpoint"], map_location="cpu", weights_only=True))
                row["gauges"] = gauges(model)
                with runs_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                runs.append(row)
                print(dataset, seed, budget, name, row["validation"]["mean_nll_nats_per_coord"], row["gauges"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(runs) == len(expected):
        noaa.write(output / "summary.json", summarize(runs, months))
        if not (output / "precision.json").exists():
            noaa.write(output / "precision.json", precision(output, prefix, prior, chart, source))
        if not (output / "precision_fp32_state.json").exists():
            noaa.write(output / "precision_fp32_state.json",
                       precision(output, prefix, prior, chart, source, preserve_state=True))


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    parity = ROOT / "backend_parity.json"
    if not parity.exists():
        noaa.write(parity, backend_check())
    for dataset in DATASETS if ACTIVE_DATASET is None else (ACTIVE_DATASET,):
        run(dataset)


if __name__ == "__main__":
    main()
