import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import monomial_noaa_confirmation as signed_release
from experiments import noaa_ndbc_data as data
from experiments import stage_e_monomial_noaa as signed_study
from experiments import stage_e_noaa_wind as wind
from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from experiments.stage_e_jena_temporal import ScoreDirection
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.baselines.coupling import AttentionCoupling
from src.candidates.monomial_fibre import MonomialFibreTransport


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_noaa_monomial_placement_v1"
BASE = signed_study.OUTPUT
PROTOCOL = ROOT / "research" / "noaa_monomial_placement_protocol.md"
NAMES = ("pre_signed", "pre_axis", "post_signed", "post_axis", "pre_affine", "pre_radial", "pre_local")
SEEDS = (6411, 6421, 6439)
BUDGETS = ("updates", "wall_time")
UPDATES, SECONDS, BATCH, LEARNING_RATE = 600, 8.0, 96, 0.0015
DIMENSION = data.LENGTH * 2
DEVICE = "cuda"
STAGE = "fit"


class PhysicalChart(nn.Module):
    def __init__(self, chart):
        super().__init__()
        self.register_buffer("spectral_center", chart.initial.center)
        self.register_buffer("spectral_scale", chart.initial.scale)
        self.register_buffer("spectral_logdet", chart.initial.logdet)
        self.position = chart.position
        self.lag = chart.lag

    def _spectral(self, state, score):
        shift = self.spectral_center
        covariate = state - shift if score else state
        spectrum = torch.fft.rfft(covariate, dim=-2, norm="ortho")
        scale = self.spectral_scale[:, None]
        result = torch.fft.irfft(spectrum * scale if score else spectrum / scale, n=state.shape[-2],
                                 dim=-2, norm="ortho")
        return result if score else result + shift

    def forward(self, state):
        state, first = self.position(self._spectral(state, True))
        state, second = self.lag(state)
        return state, first + second + self.spectral_logdet

    def inverse(self, state):
        state, first = self.lag.inverse(state)
        state, second = self.position.inverse(state)
        return self._spectral(state, False), first + second - self.spectral_logdet


class PhysicalAffineControl(nn.Module):
    def __init__(self, stage):
        super().__init__()
        self.coupling = AttentionCoupling(2, 20, positional=True, kernel="linear")
        nn.init.zeros_(self.coupling.output.weight)
        self.shift = stage
        self.logscale = nn.Parameter(torch.zeros(2, 2))
        self.bias = nn.Parameter(torch.zeros(2, 2))

    def _transform(self, inputs, score):
        x = inputs.roll(-self.shift, dims=-2).flip(-1) if self.shift else inputs
        role = torch.arange(x.shape[-2], device=x.device) % 2
        logscale = self.logscale.tanh()[role]
        bias = self.bias[role]
        if score:
            x, increment = self.coupling(x)
            x = x * logscale.exp() + bias
        else:
            x, increment = self.coupling.inverse((x - bias) * (-logscale).exp())
        x = x.flip(-1).roll(self.shift, dims=-2) if self.shift else x
        diagonal = logscale.sum() if score else -logscale.sum()
        return x, increment + diagonal

    def forward(self, inputs):
        return self._transform(inputs, True)

    def inverse(self, inputs):
        return self._transform(inputs, False)


class Correction(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def _transform(self, state, score):
        ld = state.new_zeros(state.shape[:-2])
        for layer in self.layers if score else reversed(self.layers):
            state, increment = layer(state) if score else layer.inverse(state)
            ld = ld + increment
        return state, ld

    def forward(self, state):
        return self._transform(state, True)

    def inverse(self, state):
        return self._transform(state, False)


class PlacedDensity(nn.Module):
    def __init__(self, chart, prefix, downstream, correction, scale, before):
        super().__init__()
        self.chart, self.prefix, self.downstream = chart, prefix, downstream
        self.correction = correction
        self.scale, self.before = scale, before

    def forward(self, wind_state):
        if self.before:
            corrected, correction_ld = self.correction(wind_state / self.scale)
            fixed, chart_ld = self.chart(self.scale * corrected)
            shaped, prefix_ld = self.prefix(fixed)
        else:
            fixed, chart_ld = self.chart(wind_state)
            shaped, prefix_ld = self.prefix(fixed)
            shaped, correction_ld = self.correction(shaped)
        latent, downstream_ld = self.downstream.inverse(shaped)
        return latent, correction_ld + chart_ld + prefix_ld + downstream_ld

    def inverse(self, latent):
        shaped, downstream_ld = self.downstream(latent)
        if self.before:
            fixed, prefix_ld = self.prefix.inverse(shaped)
            corrected, chart_ld = self.chart.inverse(fixed)
            raw, correction_ld = self.correction.inverse(corrected / self.scale)
            raw = self.scale * raw
        else:
            shaped, correction_ld = self.correction.inverse(shaped)
            fixed, prefix_ld = self.prefix.inverse(shaped)
            raw, chart_ld = self.chart.inverse(fixed)
        return raw, downstream_ld + correction_ld + chart_ld + prefix_ld


def make_correction(name):
    if name not in NAMES:
        raise ValueError(f"unknown arm {name}")
    if name == "pre_affine":
        return Correction(PhysicalAffineControl(stage) for stage in range(2))
    mode = "radial" if name.endswith("_radial") else "joint"
    value_kind = {"axis": "axis", "local": "local"}.get(name.split("_")[1], "signed")
    return Correction(MonomialFibreTransport(mode=mode, value_kind=value_kind, shift=stage,
                                             reverse_roles=bool(stage), spline_builder=fused_quadratic_spline)
                      for stage in range(2))


def build_downstream(seed):
    model = signed_study.build("signed_fused").double().eval().requires_grad_(False)
    control = BASE / f"updates_signed_fused_{seed}.pt"
    model.load_state_dict(torch.load(control, map_location="cpu", weights_only=True))
    return model


def calibration():
    return wind.restore_calibration(torch.load(BASE / "calibration.pt", map_location="cpu", weights_only=True))


def build(name, seed, scale, *, exact=True):
    chart, prior, prefix = calibration()
    correction = make_correction(name)
    model = PlacedDensity(PhysicalChart(chart), prefix, build_downstream(seed), correction, scale,
                          before=name.startswith("pre_"))
    if exact:
        return model.double().eval(), prior.double().eval()
    return model.to(device=DEVICE, dtype=torch.float32), prior.to(device=DEVICE, dtype=torch.float32)


def rows():
    file = OUTPUT / "runs.jsonl"
    return [json.loads(row) for row in file.read_text(encoding="utf-8").splitlines()] if file.exists() else []


def expected_keys():
    return {(budget, name, seed) for budget in BUDGETS for name in NAMES for seed in SEEDS}


@torch.no_grad()
def evaluate(model, prior, physical, *, roundtrip=True):
    scores = []
    for batch in physical.split(32):
        latent, ld = model(batch)
        scores.append((-(prior.log_density(latent) + ld) / DIMENSION).cpu())
    losses = torch.cat(scores)
    result = {"mean_nll_nats_per_coord": float(losses.mean()), "window_losses": losses.tolist()}
    if roundtrip:
        x = physical[:16]
        y, first = model(x)
        recovered, last = model.inverse(y)
        draw = prior.sample(len(x), x.shape[-2], x.shape[-1], generator=torch.Generator().manual_seed(41002))
        sampled, third = model.inverse(draw)
        replay, fourth = model(sampled)
        result["state_error_max_m_s"] = float((x - recovered).abs().max())
        result["latent_error_max"] = float((draw - replay).abs().max())
        result["logdet_closure_max"] = max(float((first + last).abs().max()), float((third + fourth).abs().max()))
        if max(result["state_error_max_m_s"], result["latent_error_max"], result["logdet_closure_max"]) >= 5e-8:
            raise FloatingPointError(result["logdet_closure_max"])
    if not torch.isfinite(losses).all():
        raise FloatingPointError("nonfinite density score")
    return result


@torch.no_grad()
def check_frozen(conformal, held, scale):
    baselines = {}
    audit = {}
    archived = {(row["name"], row["budget"], row["seed"]): row for row in signed_study.rows()}
    for seed in SEEDS:
        chart, prior, prefix = calibration()
        prior, prefix = prior.double(), prefix.double()
        wind_chart, ld = chart.forward(held)
        historic = ScoreDirection(FrozenOddsFlow(prefix, build_downstream(seed)))
        latent, dl = historic(wind_chart)
        baseline = (-(prior.log_density(latent) + dl + ld) / DIMENSION).cpu()
        stored = torch.tensor(archived["signed_fused", "updates", seed]["validation"]["window_losses"],
                              dtype=torch.float64)
        archive_error = float((stored - baseline).abs().max())
        identity = {}
        for arm in conformal:
            model, current_prior = build(arm, seed, scale)
            record = evaluate(model, current_prior, held)
            error = float((baseline - torch.tensor(record["window_losses"], dtype=torch.float64)).abs().max())
            identity[arm] = error
        if archive_error >= 5e-6 or max(identity.values()) >= 5e-12:
            raise FloatingPointError((seed, archive_error, identity))
        baselines[str(seed)] = baseline.tolist()
        audit[str(seed)] = {"archived_fp32_max_gap": archive_error, "arm_identity_fp64_max_gap": identity}
    return baselines, audit


def fit_one(name, budget, seed, scale, training, validation):
    torch.manual_seed(seed + 81001)
    model, prior = build(name, seed, scale, exact=False)
    optimizer = CapturedFlowUpdate(model, training[:BATCH], LEARNING_RATE, 0.0, DIMENSION, prior.log_density)
    rng = torch.Generator(device=DEVICE).manual_seed(seed + 81701)
    count, elapsed = 0, 0.0
    start = time.perf_counter()
    while (count < UPDATES if budget == "updates" else elapsed < SECONDS):
        steps = min(8, UPDATES - count) if budget == "updates" else 8
        indices = torch.randint(len(training), (steps, BATCH), device=DEVICE, generator=rng)
        for batch in training[indices].unbind(0):
            optimizer(batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count += steps
    setup, final_loss = optimizer.setup_seconds, float(optimizer.loss)
    del optimizer
    state = {key: value.detach().cpu() for key, value in model.correction.state_dict().items()}
    exact, exact_prior = build(name, seed, scale)
    exact.correction.load_state_dict(state)
    result = evaluate(exact, exact_prior, validation)
    filename = f"{budget}_{name}_{seed}.pt"
    location = OUTPUT / filename
    torch.save(state, location)
    parameters = sum(p.numel() for p in exact.correction.parameters())
    if parameters != 824:
        raise ValueError((name, parameters))
    return {"name": name, "budget": budget, "seed": seed, "updates": count, "setup_seconds": setup,
            "training_seconds": elapsed, "training_loss": final_loss, "parameters": parameters,
            "local_checkpoint": filename, "checkpoint_sha256": file_sha256(location), "validation": result}


def compare_capture(name, scale, training):
    torch.manual_seed(81243)
    eager, prior = build(name, SEEDS[0], scale, exact=False)
    graph = copy.deepcopy(eager)
    optimizer = torch.optim.AdamW(eager.parameters(), lr=LEARNING_RATE, weight_decay=0.0, capturable=True)
    replay = CapturedFlowUpdate(graph, training[:BATCH], LEARNING_RATE, 0.0, DIMENSION, prior.log_density)
    loss_error = []
    for batch in training[:3 * BATCH].split(BATCH):
        optimizer.zero_grad(set_to_none=True)
        expected = apply_training_update(eager, optimizer, batch, DIMENSION, prior.log_density)
        observed = replay(batch)
        loss_error.append(float((expected - observed).abs()))
    with torch.no_grad():
        expected, ld = eager(training[:24])
        observed, graph_ld = graph(training[:24])
        result = {"optimizer_loss_max": max(loss_error), "latent_max": float((expected - observed).abs().max()),
                  "logdet_max": float((ld - graph_ld).abs().max())}
    if max(result.values()) >= 2e-4:
        raise FloatingPointError((name, result))
    return result


def config(scale):
    paths = signed_study.source_paths()
    down_paths = ["calibration.pt", *(f"updates_signed_fused_{seed}.pt" for seed in SEEDS)]
    return {"scale_m_s": scale, "fit_python_paths": paths, "fit_python_sha256": signed_study.source_hash(paths),
            "protocol_sha256": file_sha256(PROTOCOL), "downstream_sha256": {path: file_sha256(BASE / path)
                                                                           for path in down_paths},
            "models": list(NAMES), "seeds": list(SEEDS), "budgets": list(BUDGETS), "batch_size": BATCH,
            "updates": UPDATES, "optimizer_seconds": SECONDS, "learning_rate": LEARNING_RATE,
            "train_jitter": list(wind.TRAIN_JITTER), "dev_jitter": wind.DEVELOPMENT_JITTER,
            "locked_parent": signed_release.verify_lock(), "gpu": torch.cuda.get_device_name()}


def fit():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cohorts, receipt = data.load_development()
    if json.loads(json.dumps(receipt)) != json.loads(data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("the training and development archives have changed")
    raw = cohorts["train"]["windows"]
    scale = float(wind.jitter(raw, wind.TRAIN_JITTER[0]).double().square().sum(-1).mean().sqrt())
    settings = config(scale)
    config_path = OUTPUT / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("cannot add fits under different settings")
    wind.write(config_path, settings)
    validation = wind.jitter(cohorts["development"]["windows"], wind.DEVELOPMENT_JITTER).double()
    audit_path = OUTPUT / "identity_audit.json"
    if not audit_path.exists():
        baseline, identity = check_frozen(NAMES, validation, scale)
        wind.write(audit_path, {"identity": identity, "baseline_window_losses": baseline})
    training = torch.cat([wind.jitter(raw, seed) for seed in wind.TRAIN_JITTER]).to(DEVICE)
    capture_path = OUTPUT / "capture_audit.json"
    if not capture_path.exists():
        wind.write(capture_path, {name: compare_capture(name, scale, training) for name in NAMES})
    fitted = rows()
    seen = {(row["budget"], row["name"], row["seed"]) for row in fitted}
    if len(seen) != len(fitted) or not seen <= expected_keys():
        raise ValueError("unregistered or duplicate historical fit")
    for seed in SEEDS:
        offset = seed % len(NAMES)
        for budget in BUDGETS:
            for name in NAMES[offset:] + NAMES[:offset]:
                if (budget, name, seed) in seen:
                    continue
                result = fit_one(name, budget, seed, scale, training, validation)
                with (OUTPUT / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(result, allow_nan=False) + "\n")
                print(seed, budget, name, result["updates"], result["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()


def lock():
    fitted = rows()
    if len(fitted) != len(expected_keys()) or {(r["budget"], r["name"], r["seed"]) for r in fitted} != expected_keys():
        raise ValueError("complete all registered fits before locking them")
    settings = json.loads((OUTPUT / "config.json").read_text(encoding="utf-8"))
    paths = settings["fit_python_paths"]
    if signed_study.source_hash(paths) != settings["fit_python_sha256"] or file_sha256(PROTOCOL) != settings["protocol_sha256"]:
        raise ValueError("development source changed since fitting")
    parent = signed_release.verify_lock()
    if parent != settings["locked_parent"] or any(file_sha256(BASE / name) != checksum
                                                  for name, checksum in settings["downstream_sha256"].items()):
        raise ValueError("the frozen downstream changed")
    checkpoints = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in fitted}
    if any(file_sha256(OUTPUT / path) != checksum for path, checksum in checkpoints.items()):
        raise ValueError("a fit checkpoint changed")
    output = OUTPUT / "lock.json"
    if output.exists():
        raise FileExistsError(output)
    wind.write(output, {"source_commit": signed_study.command("rev-parse", "HEAD").decode().strip(),
                        "updates_name_seed": {f"{row['budget']}/{row['name']}/{row['seed']}": row["local_checkpoint"]
                                              for row in fitted},
                        "settings": settings, "checkpoints": checkpoints})


def main():
    if STAGE == "fit":
        fit()
    elif STAGE == "lock":
        lock()
    else:
        raise ValueError(STAGE)


if __name__ == "__main__":
    main()
