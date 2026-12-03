import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import noaa_monomial_placement as placement
from experiments import stage_e_monomial_noaa as git_state
from experiments import stage_e_noaa_wind as io
from experiments import zebrafish_motion_data as data
from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from src.architectures.fit import SequenceFlow
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.architectures.spline_transport import SplineFeatureTransport
from src.baselines.coupling import AttentionSplineCoupling, IdentityMixer
from src.baselines.temporal_bivariate import CalibratedTemporalBivariateFlow
from src.candidates.coherent_mean_detail import CoherentMeanDetailTransport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport
from src.candidates.monomial_fibre import MonomialFibreTransport


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_zebrafish_motion_v1"
PROTOCOL = ROOT / "research" / "zebrafish_motion_protocol.md"
NAMES = ("pre_phase", "post_phase", "pre_phase_axis", "pre_phase_local", "pre_detail",
         "post_monomial", "pre_affine", "post_dense_spline", "post_temporal")
SEEDS, BUDGETS = (4511, 4517, 4523), ("updates", "wall_time")
TOKENS, DIM = 16, 32
BATCH, UPDATES, BASE_UPDATES, SECONDS, LR = 96, 600, 1200, 6., .0015
JITTER_SEEDS = {"train": 75061, "development": 75073, "held": 75083}
JITTER_WIDTH = .0015
STAGE = "fit"


class PhysicalWhitening(nn.Module):
    def __init__(self, bundle):
        super().__init__()
        for key in ("center", "analysis", "coloring", "score_logdet"):
            self.register_buffer(key, bundle[key])

    def forward(self, state):
        flat = (state.flatten(-2) - self.center) @ self.analysis.mT
        return flat.reshape_as(state), self.score_logdet.expand(state.shape[:-2])

    def inverse(self, state):
        flat = state.flatten(-2) @ self.coloring.mT + self.center
        return flat.reshape_as(state), -self.score_logdet.expand(state.shape[:-2])


class AdjacentPass(nn.Module):
    def __init__(self, transport, shifted, flip=False):
        super().__init__()
        self.transport, self.shifted, self.flip = transport, shifted, flip

    def _apply_pass(self, state, score):
        inside = state[..., 1:-1, :] if self.shifted else state
        if self.flip:
            inside = inside.flip(-1)
        mapped, ld = self.transport(inside) if score else self.transport.inverse(inside)
        if self.flip:
            mapped = mapped.flip(-1)
        if self.shifted:
            mapped = torch.cat((state[..., :1, :], mapped, state[..., -1:, :]), dim=-2)
        return mapped, ld

    def forward(self, state):
        return self._apply_pass(state, True)

    def inverse(self, state):
        return self._apply_pass(state, False)


class DetailOnly(CoherentMeanDetailTransport):
    def _parameters_at(self, signature):
        parameters = super()._parameters_at(signature)
        return torch.cat((parameters[..., :1], torch.zeros_like(parameters[..., 1:])), dim=-1)


class ScoringOrientation(nn.Module):
    def __init__(self, transport):
        super().__init__()
        self.transport = transport

    def forward(self, state):
        return self.transport.inverse(state)

    def inverse(self, state):
        return self.transport(state)


class MotionDensity(nn.Module):
    def __init__(self, chart, common, correction, scale, before):
        super().__init__()
        self.chart, self.common, self.correction = chart, common, correction
        self.scale, self.before = scale, before

    def forward(self, state):
        if self.before:
            state, correction_ld = self.correction(state / self.scale)
            state, calibration_ld = self.chart(state * self.scale)
        else:
            state, calibration_ld = self.chart(state)
            state, correction_ld = self.correction(state)
        state, common_ld = self.common(state)
        return state, correction_ld + calibration_ld + common_ld

    def inverse(self, state):
        state, common_ld = self.common.inverse(state)
        if self.before:
            state, calibration_ld = self.chart.inverse(state)
            state, correction_ld = self.correction.inverse(state / self.scale)
            state = state * self.scale
        else:
            state, correction_ld = self.correction.inverse(state)
            state, calibration_ld = self.chart.inverse(state)
        return state, correction_ld + calibration_ld + common_ld


def common_flow():
    def feature(width):
        return SplineFeatureTransport(width, bins=8, bound=5.)

    return use_fused_feature_evaluator(SequenceFlow(2, IdentityMixer, 3, feature_factory=feature))


def make_correction(name):
    if name == "frozen":
        return IdentityMixer()
    if name == "post_temporal":
        return ScoringOrientation(CalibratedTemporalBivariateFlow(depth=2, width=12, bins=4, within_token=True))
    if name not in NAMES:
        raise ValueError(f"unknown arm {name}")
    parts = []
    for stage in range(2):
        if "phase" in name:
            kind = "axis" if name.endswith("_axis") else "local" if name.endswith("_local") else "signed"
            layer = CoherentPhaseWindowTransport(width=8, detail_scale=.01, value_kind=kind)
        elif name == "pre_detail":
            layer = DetailOnly(width=8, beta=0.)
        elif name == "post_monomial":
            layer = MonomialFibreTransport(reverse_roles=bool(stage), spline_builder=fused_quadratic_spline)
        elif name == "pre_affine":
            layer = placement.PhysicalAffineControl(stage=0)
        else:
            layer = AttentionSplineCoupling(2, 10, positional=True, bins=6, bound=4., kernel="softmax")
            nn.init.zeros_(layer.output.weight)
            nn.init.zeros_(layer.output.bias)
        flip = stage == 1 and name in ("pre_affine", "post_dense_spline")
        parts.append(AdjacentPass(layer, shifted=bool(stage), flip=flip))
    return placement.Correction(parts)


def make_prior(bundle):
    mixture = bundle["mixture"]
    prior = IsotropicScaleMixture(mixture["log_weights"].exp(), mixture["variances"])
    prior.load_state_dict(mixture)
    return prior


def build(name, seed, bundle, *, exact=True):
    inherited = common_flow().double()
    inherited.load_state_dict(torch.load(OUTPUT / f"common_{seed}.pt", map_location="cpu", weights_only=True))
    inherited.eval().requires_grad_(False)
    model = MotionDensity(PhysicalWhitening(bundle), inherited, make_correction(name), bundle["rms_m_s"],
                          before=name.startswith("pre_"))
    prior = make_prior(bundle)
    return (model.double().eval(), prior.double().eval()) if exact else (model.cuda().float(), prior.cuda().float())


def jitter(values, split):
    source = torch.as_tensor(values, dtype=torch.float64)
    noise = torch.rand(source.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(JITTER_SEEDS[split]))
    return source + (2 * noise - 1) * JITTER_WIDTH


def sampling_weights(batch):
    _, first, indices, window_counts = np.unique(batch.trial_ids, return_index=True, return_inverse=True,
                                                 return_counts=True)
    labels = [(int(g), str(i)) for g, i in zip(batch.group_sizes[first], batch.illuminations[first], strict=True)]
    cells = {key: labels.count(key) for key in set(labels)}
    if len(cells) != 6:
        raise ValueError(f"missing training cells: {cells}")
    weights = np.asarray([1 / (cells[key] * count) for key, count in zip(labels, window_counts, strict=True)])
    weights = torch.as_tensor(weights[indices], dtype=torch.float64)
    return weights / weights.sum()


def fit_chart(physical, weights):
    flat = physical.flatten(-2)
    center = (flat * weights[:, None]).sum(dim=0)
    centered = flat - center
    covariance = centered.mT @ (centered * weights[:, None])
    diagonal = covariance.diag()
    if not torch.all(diagonal > 0):
        raise ValueError("the train covariance has inactive coordinates")
    white = 0.95 * covariance + 0.05 * torch.diag(diagonal)
    white = white + (1e-4 * diagonal.mean()) * torch.eye(DIM, dtype=torch.float64)
    coloring = torch.linalg.cholesky(white)
    inverse = torch.linalg.solve_triangular(coloring, torch.eye(DIM, dtype=torch.float64), upper=False)
    chart = {"center": center, "analysis": inverse, "coloring": coloring,
             "score_logdet": -coloring.diag().log().sum()}
    rms = float(((physical.square().sum(-1).mean(-1)) * weights).sum().sqrt())
    radii_sample = torch.multinomial(weights, min(20000, len(weights)), replacement=True,
                                     generator=torch.Generator().manual_seed(94123))
    normalized = PhysicalWhitening(chart)(physical[radii_sample])[0]
    mixture = IsotropicScaleMixture.fit(normalized, components=12, updates=100)
    return chart | {"rms_m_s": rms, "mixture": mixture.state_dict()}


def optimize(model, prior, physical, weights, seed, budget, updates=UPDATES):
    step = CapturedFlowUpdate(model, physical[:BATCH], LR, 0., TOKENS, prior.log_density)
    rng = torch.Generator(device="cuda").manual_seed(seed + 80491)
    count, elapsed = 0, 0.
    start = time.perf_counter()
    while (count < updates if budget == "updates" else elapsed < SECONDS):
        n = min(8, updates - count) if budget == "updates" else 8
        sampled = torch.multinomial(weights, n * BATCH, replacement=True, generator=rng).reshape(n, BATCH)
        for batch in physical[sampled].unbind(0):
            step(batch)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count += n
    record = {"updates": count, "setup_seconds": step.setup_seconds, "training_seconds": elapsed,
              "training_loss": float(step.loss)}
    del step
    return record


@torch.no_grad()
def evaluate(flow, prior, physical):
    losses = []
    for batch in physical.split(128):
        state, ld = flow(batch)
        losses.append((-(prior.log_density(state) + ld) / TOKENS).cpu())
    losses = torch.cat(losses)
    a = physical[:32]
    x, j = flow(a)
    recovered, k = flow.inverse(x)
    sample = prior.sample(len(a), TOKENS, 2, generator=torch.Generator().manual_seed(11763))
    observed, l = flow.inverse(sample)
    replay, m = flow(observed)
    result = {"mean_nll_nats_per_vector": float(losses.mean()), "window_losses": losses.tolist(),
              "state_error_max_m_s": float((recovered - a).abs().max()),
              "latent_error_max": float((replay - sample).abs().max()),
              "logdet_closure_max": max(float((j + k).abs().max()), float((l + m).abs().max()))}
    if not torch.isfinite(losses).all() or max(result[k] for k in ("state_error_max_m_s", "latent_error_max",
                                                                 "logdet_closure_max")) >= 5e-8:
        raise FloatingPointError({k: v for k, v in result.items() if k != "window_losses"})
    return result


def ledger():
    journal = OUTPUT / "runs.jsonl"
    return [json.loads(row) for row in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []


def expected_keys():
    return {(b, n, s) for b in BUDGETS for n in NAMES for s in SEEDS}


def read_bundle():
    return torch.load(OUTPUT / "calibration.pt", map_location="cpu", weights_only=True)


def freeze_common(physical, weights, bundle, validation):
    captured = OUTPUT / "common_fits.json"
    if captured.exists():
        return json.loads(captured.read_text(encoding="utf-8"))
    chart = PhysicalWhitening(bundle).cuda().float()
    with torch.no_grad():
        inputs = chart(physical)[0]
    records = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        flow = common_flow().cuda()
        stats = optimize(flow, make_prior(bundle).cuda().float(), inputs, weights, seed, "updates", BASE_UPDATES)
        state = {k: v.detach().cpu() for k, v in flow.state_dict().items()}
        path = OUTPUT / f"common_{seed}.pt"
        torch.save(state, path)
        model, prior = build("frozen", seed, bundle)
        result = evaluate(model, prior, validation)
        records[str(seed)] = stats | {"checkpoint_sha256": file_sha256(path), "validation": result}
    io.write(captured, records)
    return records


def verify_identity(bundle, validation, baseline):
    outcome = {}
    for name in NAMES:
        model, prior = build(name, SEEDS[0], bundle)
        expected = np.asarray(baseline[str(SEEDS[0])]["validation"]["window_losses"])
        observed = np.asarray(evaluate(model, prior, validation)["window_losses"])
        outcome[name] = float(np.max(np.abs(expected - observed)))
    if not all(np.isfinite(list(outcome.values()))) or max(outcome.values()) > 5e-11:
        raise FloatingPointError(outcome)
    return outcome


def fit():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = data.load_manifest()
    training = data.load_split("train")
    development = data.load_split("development")
    train_state = jitter(training.velocities, "train")
    development_state = jitter(development.velocities, "development")
    cpu_weights = sampling_weights(training)
    calibration = OUTPUT / "calibration.pt"
    if not calibration.exists():
        torch.save(fit_chart(train_state, cpu_weights), calibration)
    bundle = read_bundle()
    saved = OUTPUT / "config.json"
    paths = json.loads(saved.read_text(encoding="utf-8"))["fit_python_paths"] if saved.exists() else git_state.source_paths()
    if "experiments/zebrafish_motion_data.py" not in paths or "src/baselines/temporal_bivariate.py" not in paths:
        raise ValueError("pin the independent loader and comparator before fitting")
    config = {"manifest_sha256": file_sha256(data.MANIFEST), "manifest_trials": len(manifest["trials"]),
              "protocol_sha256": file_sha256(PROTOCOL), "fit_python_paths": paths,
              "fit_python_sha256": git_state.source_hash(paths), "calibration_sha256": file_sha256(calibration),
              "training_windows": len(train_state), "development_windows": len(development_state),
              "joint_dimension": DIM, "tokens": TOKENS, "models": list(NAMES), "seeds": list(SEEDS),
              "budgets": list(BUDGETS), "batch_size": BATCH, "updates": UPDATES,
              "optimizer_seconds": SECONDS, "learning_rate": LR, "jitter_seeds": JITTER_SEEDS, "jitter_width_m_s": JITTER_WIDTH,
              "gpu": torch.cuda.get_device_name()}
    if saved.exists() and json.loads(saved.read_text(encoding="utf-8")) != config:
        raise ValueError("the registered training configuration changed")
    io.write(saved, config)
    train_state = train_state.cuda().float()
    weights = cpu_weights.cuda().float()
    baseline = freeze_common(train_state, weights, bundle, development_state)
    identity_file = OUTPUT / "identity_audit.json"
    if not identity_file.exists():
        io.write(identity_file, verify_identity(bundle, development_state, baseline))
    audit = OUTPUT / "development_data_audit.json"
    if not audit.exists():
        io.write(audit, {"train": training.quality, "development": development.quality})
    rows = ledger()
    seen = {(r["budget"], r["name"], r["seed"]) for r in rows}
    if len(seen) != len(rows) or not seen <= expected_keys():
        raise ValueError("unregistered or duplicate checkpoint")
    for row in rows:
        if file_sha256(OUTPUT / row["local_checkpoint"]) != row["checkpoint_sha256"]:
            raise ValueError("a saved fit changed")
    for seed in SEEDS:
        offset = seed % len(NAMES)
        for budget in BUDGETS:
            for name in NAMES[offset:] + NAMES[:offset]:
                if (budget, name, seed) in seen:
                    continue
                torch.manual_seed(seed + 81173)
                fit_model, prior = build(name, seed, bundle, exact=False)
                stats = optimize(fit_model, prior, train_state, weights, seed, budget)
                weights_cpu = {key: value.detach().cpu() for key, value in fit_model.correction.state_dict().items()}
                exact, exact_prior = build(name, seed, bundle)
                exact.correction.load_state_dict(weights_cpu)
                record = evaluate(exact, exact_prior, development_state)
                checkpoint = f"{budget}_{name}_{seed}.pt"
                torch.save(weights_cpu, OUTPUT / checkpoint)
                row = stats | {"budget": budget, "name": name, "seed": seed, "validation": record,
                               "local_checkpoint": checkpoint, "checkpoint_sha256": file_sha256(OUTPUT / checkpoint),
                               "parameters": sum(p.numel() for p in exact.correction.parameters())}
                with (OUTPUT / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                print(seed, budget, name, row["updates"], record["mean_nll_nats_per_vector"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()


def verify_config(config):
    checks = {"manifest_sha256": file_sha256(data.MANIFEST), "protocol_sha256": file_sha256(PROTOCOL),
              "fit_python_sha256": git_state.source_hash(config["fit_python_paths"]),
              "calibration_sha256": file_sha256(OUTPUT / "calibration.pt")}
    if any(config[key] != checksum for key, checksum in checks.items()):
        raise ValueError("fit sources, provenance or frozen calibration changed")


def lock():
    rows = ledger()
    if len(rows) != len(expected_keys()) or {(r["budget"], r["name"], r["seed"]) for r in rows} != expected_keys():
        raise ValueError("complete all registered fits before locking")
    config = json.loads((OUTPUT / "config.json").read_text(encoding="utf-8"))
    verify_config(config)
    common = json.loads((OUTPUT / "common_fits.json").read_text(encoding="utf-8"))
    checksums = {row["local_checkpoint"]: row["checkpoint_sha256"] for row in rows}
    checksums |= {f"common_{s}.pt": common[str(s)]["checkpoint_sha256"] for s in SEEDS}
    if any(file_sha256(OUTPUT / name) != checksum for name, checksum in checksums.items()):
        raise ValueError("a registered checkpoint changed")
    path = OUTPUT / "lock.json"
    if path.exists():
        raise FileExistsError(path)
    output = {"source_commit": git_state.command("rev-parse", "HEAD").decode().strip(),
              "manifest_sha256": config["manifest_sha256"], "settings": config, "checkpoints": checksums,
              "updates_name_seed": {f"{r['budget']}/{r['name']}/{r['seed']}": r["local_checkpoint"] for r in rows},
              "recorded_source_sha256_lf": hashlib.sha256((OUTPUT / "runs.jsonl").read_bytes()
                                                          .replace(b"\r\n", b"\n")).hexdigest()}
    io.write(path, output)


def main():
    if STAGE == "fit":
        fit()
    elif STAGE == "lock":
        lock()
    else:
        raise ValueError(STAGE)


if __name__ == "__main__":
    main()
