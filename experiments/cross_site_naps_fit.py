import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_screen as screen
from experiments import cross_site_prsa_fit as architecture
from experiments import stage_e_jena_haar_residual as runner
from experiments.captured_flow_update import apply_training_update
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.baselines.coupling import IdentityMixer
from src.evaluators.mathematics import jacobian


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "cross_site_naps_development_v1"
AUDIT = Path(__file__).parent / "results" / "cross_site_naps_preparation_audit.json"
PROTOCOL = ROOT / "research" / "cross_site_naps_fit_protocol.md"
MODELS = architecture.MODELS
MODEL = architecture.MODEL
PRIMARY = architecture.PRIMARY
SECONDARY = architecture.SECONDARY
BUDGETS = architecture.BUDGETS
MARGIN = architecture.MARGIN
FEATURES = architecture.FEATURES
SEEDS = (50731, 50741, 50753)
ACTIVE_SEED = None
CELLS = ("development_seen", "development_unseen")
JACOBIAN_STATE_TOLERANCE = 2e-4
JACOBIAN_LOGDET_TOLERANCE = 1e-2
build = architecture.build
part_snapshot = architecture.part_snapshot
restore_calibration = architecture.restore_calibration
write = architecture.write


def check_runner():
    if ACTIVE_SEED is not None and ACTIVE_SEED not in SEEDS:
        raise ValueError("use a registered NAPS seed")
    if FEATURES != len(screen.POLLUTANTS) or len(data.NATIVE_UNITS) != FEATURES:
        raise ValueError("the ECCC chart and model disagree on pollutant count")
    return architecture.check_runner()


def source_evidence():
    _, mask_sha = data.receipt()
    files = (Path(__file__), Path(data.__file__), Path(screen.__file__), Path(architecture.__file__), Path(runner.__file__), PROTOCOL)
    return {"eligibility_sha256": mask_sha,
            "registered_code_sha256": {file.relative_to(ROOT).as_posix(): hashlib.sha256(file.read_bytes()).hexdigest()
                                       for file in files},
            "models": list(MODELS), "seeds": list(SEEDS), "budgets": list(BUDGETS), "lengths": list(screen.LENGTHS),
            "update_protocol": check_runner(), "features": FEATURES, "depth": architecture.DEPTH,
            "bootstrap_draws": architecture.BOOTSTRAP_DRAWS, "bootstrap_seed": architecture.BOOTSTRAP_SEED,
            "native_units": list(data.NATIVE_UNITS), "jitter_half_width_by_channel": list(data.JITTER_HALF_WIDTH),
            "train_jitter": list(data.TRAIN_JITTER), "evaluation_jitter": data.EVALUATION_JITTER,
            "noninferiority_margin": MARGIN}


def fit_calibration(raw_training):
    first = data.jitter(raw_training, data.TRAIN_JITTER[0])
    chart = architecture.PhysicalAffineChart.fit(first)
    standardized = chart.forward(first)[0]
    prior = IsotropicScaleMixture.fit(standardized, components=architecture.PRIOR_COMPONENTS,
                                     updates=architecture.PRIOR_UPDATES)
    return {"chart": chart.state(), "mixture": prior.state_dict()}


def physical_development(cohorts, chart, device):
    prepared = [chart.forward(data.jitter(cohorts[name]["windows"], data.EVALUATION_JITTER[name])) for name in CELLS]
    states, logdets = zip(*prepared, strict=True)
    return torch.cat(states).to(device=device, dtype=torch.float32), torch.cat(logdets).to(device=device)


def cpu_audit():
    torch.set_num_threads(2)
    registered = source_evidence()
    panels = {length: data.load_development(length) for length in screen.LENGTHS}
    primary = screen.LENGTHS[0]
    training = panels[primary]["train"]["windows"]
    saved = fit_calibration(training)
    chart, prior = restore_calibration(saved)
    physical = data.jitter(training[:2], data.TRAIN_JITTER[0])
    standardized, ld = chart.forward(physical)
    restored, opposite = chart.inverse(standardized)
    state_error = float(((restored - physical).abs() / (1 + physical.abs())).max())
    term_error = float((ld + opposite).abs().max())
    fixture = physical[0, :3]
    matrix = jacobian(chart.forward, fixture)
    ad_error = float((torch.linalg.slogdet(matrix).logabsdet - chart.forward(fixture)[1]).abs())
    assert state_error < 1e-11 and term_error < 1e-9 and ad_error < 1e-10
    train_state = chart.forward(data.jitter(training[:architecture.BATCH], data.TRAIN_JITTER[0]))[0].float()
    models = {}
    with torch.random.fork_rng(devices=[]):
        for name in MODELS:
            torch.random.default_generator.manual_seed(SEEDS[0])
            model = build(name)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            score = runner.temporal.ScoreDirection(model)
            optimizer = torch.optim.AdamW(score.parameters(), lr=architecture.LR, weight_decay=0)
            objective = apply_training_update(score, optimizer, train_state, primary * FEATURES, prior.log_density)
            assert torch.isfinite(objective)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            with torch.no_grad():
                z, a = model.inverse(train_state[:8])
                x, b = model(z)
                base = prior.sample(8, primary, FEATURES, generator=torch.Generator().manual_seed(24919)).float()
                y, c = model(base)
                independent, d = model.inverse(y)
                observed = max(float((x - train_state[:8]).abs().max()), float((independent - base).abs().max()))
                logdet = max(float((a + b).abs().max()), float((c + d).abs().max()))
                assert observed < JACOBIAN_STATE_TOLERANCE and logdet < JACOBIAN_LOGDET_TOLERANCE
                models[name] = {"parameters": parameter_count, "single_discarded_cpu_update_finite": True,
                                "state_closure_max": observed, "logdet_closure_max": logdet}
    assert all(models[name]["parameters"] == models[MODEL]["parameters"] for name in SECONDARY)
    outcome = {"registration": registered, "development_input_receipts": {
        str(length): {name: part_snapshot(part) for name, part in cohorts.items()} for length, cohorts in panels.items()
    }, "architectures": models, "primary_train_view_count": len(training) * len(data.TRAIN_JITTER),
               "physical_chart_native_scales": chart.physical.scales.tolist(),
               "whitening_token_logdet": float(chart.token_logdet), "fp64_state_closure_relative": state_error,
               "fp64_logdet_closure": term_error, "fp64_ambient_logdet_ad_error": ad_error,
               "model_development_scores_computed": False, "prospective_values_decoded": False}
    write(AUDIT, outcome)
    print(AUDIT, flush=True)


def archive_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def summarize(rows, cohorts):
    summaries = {}
    bounds = np.cumsum([0, *[len(cohorts[cell]["windows"]) for cell in CELLS]])
    for position, name in enumerate(CELLS):
        summaries[name] = {}
        for budget in BUDGETS:
            group = {(row["name"], row["seed"]): row for row in rows if row["budget"] == budget}
            arrays = {arm: np.stack([np.asarray(group[(arm, seed)]["validation"]["window_losses"], dtype=np.float64)
                                     for seed in SEEDS])[:, bounds[position]:bounds[position + 1]] for arm in MODELS}
            if any(not np.isfinite(a).all() or a.shape != (len(SEEDS), bounds[position + 1] - bounds[position]) for a in arrays.values()):
                raise ValueError("development scores do not align with the fixed NAPS site cohort")
            summaries[name][budget] = architecture.compare_cell(arrays, cohorts[name])
    return summaries


def train_cuda():
    check_runner()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    if not torch.cuda.is_available():
        raise RuntimeError("the registered development run requires CUDA")
    device = "cuda"
    runner.DEVICE = device
    cohorts = data.load_development(screen.LENGTHS[0])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = source_evidence() | {"torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                                  "development_input_receipts": {name: part_snapshot(part) for name, part in cohorts.items()}}
    setting = OUTPUT / "config.json"
    if setting.is_file() and json.loads(setting.read_text(encoding="utf-8")) != config:
        raise ValueError("the resumed run differs from the frozen fit configuration")
    write(setting, config)
    calibration = OUTPUT / "calibration.pt"
    if not calibration.is_file():
        torch.save(fit_calibration(cohorts["train"]["windows"]), calibration)
    chart, prior = restore_calibration(torch.load(calibration, map_location="cpu", weights_only=True))
    prior = prior.to(device=device, dtype=torch.float32)
    prefix = IdentityMixer().to(device)
    training = torch.cat([chart.forward(data.jitter(cohorts["train"]["windows"], seed))[0]
                          for seed in data.TRAIN_JITTER]).to(device=device, dtype=torch.float32)
    states, physical = physical_development(cohorts, chart, device)
    capture = OUTPUT / "capture_audit.json"
    if not capture.is_file():
        write(capture, {name: runner.audit(name, training, prior, factory=build) for name in MODELS})
    path = OUTPUT / "runs.jsonl"
    rows = archive_rows(path)
    seen = {(row["budget"], row["seed"], row["name"]) for row in rows}
    expected = {(budget, seed, name) for budget in BUDGETS for seed in SEEDS for name in MODELS}
    if len(seen) != len(rows) or not seen <= expected:
        raise ValueError("the development archive contains duplicate or unregistered fits")
    for seed in SEEDS if ACTIVE_SEED is None else (ACTIVE_SEED,):
        index = seed % len(MODELS)
        for budget in BUDGETS:
            for name in MODELS[index:] + MODELS[:index]:
                if (budget, seed, name) in seen:
                    continue
                row = runner.fit(name, budget, seed, training, states, physical, prior, prefix, factory=build, output=OUTPUT)
                with path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                rows.append(row)
                print("NAPS development", name, budget, seed, row["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(rows) == len(expected):
        write(OUTPUT / "summary_64.json", summarize(rows, cohorts))
        measure_transfer(rows, chart, prior, prefix, device)


@torch.no_grad()
def measure_transfer(rows, chart, prior, prefix, device):
    length = screen.LENGTHS[1]
    cohorts = data.load_development(length)
    values, physical = physical_development(cohorts, chart, device)
    transfer = []
    for row in rows:
        model = build(row["name"]).to(device).eval()
        model.load_state_dict(torch.load(OUTPUT / row["local_checkpoint"], map_location="cpu", weights_only=True))
        flow = FrozenOddsFlow(prefix, model).eval()
        score = runner.temporal.score(flow, values, physical, prior, torch.Generator(device=device).manual_seed(24919))
        if score["state_closure_max"] >= JACOBIAN_STATE_TOLERANCE or score["logdet_closure_max"] >= JACOBIAN_LOGDET_TOLERANCE:
            raise FloatingPointError((row["local_checkpoint"], score))
        transfer.append(row | {"validation": score, "transfer_length": length})
    write(OUTPUT / "transfer_128.json", transfer)
    write(OUTPUT / "summary_128.json", summarize(transfer, cohorts))


if __name__ == "__main__":
    cpu_audit()
