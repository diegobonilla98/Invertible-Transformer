import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.jena_wind_dependency_decomposition import load_development, monthly_bootstrap
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_e_jena_temporal import ScoreDirection, build as build_reference, fixed_noise
from experiments.stage_e_jena_wind import SHA256, SpectralPreprocessor
from src.architectures.circulant_whitening import CirculantWhitening, PositionWhitening
from src.architectures.fit import SequenceFlow
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.architectures.spline_transport import SplineFeatureTransport
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.overlap_cycle_phase import OverlapCyclePhase
from src.evaluators.energy_odds_dilation import fit_dilations


OUTPUT = Path(__file__).parent / "results" / "stage_e_jena_odds_transformer_v1"
DEVICE = "cuda"
CONFIG = {"seeds": [2411, 2417, 2423], "steps": 600, "seconds": 8.0, "batch": 96, "lr": 0.0025,
          "lag": 16, "lag_floor": 0.005, "scale_components": 16, "em_updates": 200,
          "jitter_seed": 7783, "train_noise_views": 4, "bootstrap_draws": 4000, "bootstrap_seed": 24809}
MODELS = ("dense_affine", "dense_spline", "shared_dense_spline", "shared_linear_affine", "odds_joint", "odds_local")
BUDGETS = ("updates", "wall_time")
ACTIVE_SEEDS = None


class FrozenOddsFlow(nn.Module):
    def __init__(self, encoder, flow):
        super().__init__()
        self.encoder = encoder
        self.flow = flow

    def forward(self, state):
        state, first = self.flow(state)
        output, second = self.encoder.inverse(state)
        return output, first + second

    def inverse(self, state):
        state, first = self.encoder(state)
        output, second = self.flow.inverse(state)
        return output, first + second


def build(name):
    if name.startswith("shared_"):
        return build_reference(name.removeprefix("shared_"))
    if not name.startswith("odds_"):
        return build_reference(name)
    contextual = name == "odds_joint"
    layers = iter(range(2))

    def mixer():
        if next(layers) == 0:
            return EnergyOddsTree(2, group_size=8, active_depths=(0, 1, 2), layout="interleaved", shift=1,
                                  heads=2, width=12, readout_scale=1.5, positional=True,
                                  context="factored" if contextual else "local")
        return OverlapCyclePhase(width=24, geometry="banked", context="factored" if contextual else "local")

    def features(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    return use_fused_feature_evaluator(SequenceFlow(2, mixer, 2, feature_factory=features))


@torch.no_grad()
def prepare_data(windows):
    train, development = windows["train"][0], windows["validation"][0]
    initial = SpectralPreprocessor(train)
    first = fixed_noise(train, initial, CONFIG["jitter_seed"]).double()
    validation = fixed_noise(development, initial, CONFIG["jitter_seed"]).double()
    position = PositionWhitening(first, floor=CONFIG["lag_floor"])
    position_fit, _ = position(first)
    lag = CirculantWhitening(position_fit, lag=CONFIG["lag"], floor=CONFIG["lag_floor"], periodic=True)
    whitened, _ = lag(position_fit)
    validation_position, lp = position(validation)
    validation_white, ll = lag(validation_position)
    correction = initial.logdet + lp + ll
    base = IsotropicScaleMixture.fit(whitened, components=CONFIG["scale_components"], updates=CONFIG["em_updates"])
    strengths = fit_dilations(whitened.numpy())
    odds = EnergyOddsTree(2, group_size=128).double().set_strengths(tuple(strengths)).requires_grad_(False)
    training = [whitened.float()]
    for seed in range(1, CONFIG["train_noise_views"]):
        view = fixed_noise(train, initial, CONFIG["jitter_seed"] + seed).double()
        training.append(lag(position(view)[0])[0].float())
    validation_encoded, odds_ld = odds(validation_white)
    recovered, opposite = odds.inverse(validation_encoded)
    for example in (recovered, validation_encoded, odds_ld):
        assert example.isfinite().all()
    dim = validation_white.shape[-2] * validation_white.shape[-1]
    static_score = -(base.log_density(validation_encoded) + correction + odds_ld) / dim
    mixture_score = -(base.log_density(validation_white) + correction) / dim
    audit = {"variance": base.variances.tolist(), "weights": base.log_weights.exp().tolist(), "strengths": list(strengths),
             "mixture_without_odds_mean": float(mixture_score.mean()), "mixture_with_odds_mean": float(static_score.mean()),
             "mixture_without_odds_losses": mixture_score.tolist(), "mixture_with_odds_losses": static_score.tolist(),
             "state_closure_max": float((recovered - validation_white).abs().max()),
             "logdet_closure_max": float((odds_ld + opposite).abs().max())}
    assert audit["state_closure_max"] < 1e-10 and audit["logdet_closure_max"] < 1e-9
    fit_state = {"initial_center": initial.center, "initial_scale": initial.scale, "position": position.state_dict(),
                 "lag": lag.state_dict(), "base": base.state_dict(), "odds": odds.state_dict()}
    inputs = torch.cat(training).to(DEVICE)
    odds, base = odds.to(device=DEVICE, dtype=torch.float32), base.to(device=DEVICE, dtype=torch.float32)
    return inputs, validation_white.to(DEVICE, dtype=torch.float32), correction.to(DEVICE, dtype=torch.float32), base, odds, audit, fit_state


@torch.no_grad()
def transform_batch(encoder, states):
    output, changes = zip(*(encoder(batch) for batch in states.split(512)))
    return torch.cat(output), torch.cat(changes)


@torch.no_grad()
def score(flow, validation, corrections, density, generator):
    dimension = validation.shape[-2] * validation.shape[-1]
    rows = []
    for states, changes in zip(validation.split(96), corrections.split(96)):
        latent, increment = flow.inverse(states)
        rows.append(-(density.log_density(latent) + increment + changes) / dimension)
    nll = torch.cat(rows).cpu().double().numpy()
    x = validation[:24]
    other = density.sample(len(x), x.shape[-2], x.shape[-1], generator=generator)
    y, first = flow.inverse(x)
    reconstructed, second = flow(y)
    z, third = flow(other)
    closed, fourth = flow.inverse(z)
    return {"mean_nll_nats_per_coord": float(nll.mean()), "window_losses": nll.tolist(),
            "state_closure_max": max(float((reconstructed - x).abs().max()), float((closed - other).abs().max())),
            "logdet_closure_max": max(float((first + second).abs().max()), float((third + fourth).abs().max()))}


def capture_audit(name, training, density):
    torch.manual_seed(24761)
    eager = ScoreDirection(build(name).to(DEVICE))
    replay = copy.deepcopy(eager)
    dimension = training.shape[-2] * training.shape[-1]
    optimizer = torch.optim.AdamW(eager.parameters(), lr=CONFIG["lr"], weight_decay=0, capturable=True)
    first = training[:CONFIG["batch"]]
    compiled = CapturedFlowUpdate(replay, first, lr=CONFIG["lr"], weight_decay=0, dimension=dimension, density=density.log_density)
    gap = []
    for batch in training[:3 * CONFIG["batch"]].split(CONFIG["batch"]):
        optimizer.zero_grad(set_to_none=True)
        expected = apply_training_update(eager, optimizer, batch, dimension, density.log_density)
        observed = compiled(batch)
        gap.append(float((expected - observed).abs()))
    with torch.no_grad():
        expected, ld = eager(first[:24])
        observed, held_ld = replay(first[:24])
    result = {"loss_max": max(gap), "state_max": float((expected - observed).abs().max()),
              "logdet_max": float((ld - held_ld).abs().max()), "setup_seconds": compiled.setup_seconds}
    assert result["loss_max"] < 1e-4 and result["state_max"] < 1e-3 and result["logdet_max"] < 0.03, (name, result)
    return result


def fit(name, budget, seed, training, validation, correction, density, odds):
    torch.manual_seed(seed)
    flow = build(name).to(DEVICE)
    after_odds = name.startswith(("shared_", "odds_"))
    if after_odds:
        forward = FrozenOddsFlow(odds, flow)
    else:
        forward = flow
    dimension = validation.shape[-2] * validation.shape[-1]
    captured = CapturedFlowUpdate(ScoreDirection(flow), training[:CONFIG["batch"]], lr=CONFIG["lr"], weight_decay=0,
                                  dimension=dimension, density=density.log_density)
    random = torch.Generator(device=DEVICE).manual_seed(seed + 6607)
    started = time.perf_counter()
    used = 0
    duration = 0.0
    while True:
        if (budget == "updates" and used >= CONFIG["steps"]) or (budget == "wall_time" and duration >= CONFIG["seconds"]):
            break
        count = min(8, CONFIG["steps"] - used) if budget == "updates" else 8
        indices = torch.randint(len(training), (count, CONFIG["batch"]), device=DEVICE, generator=random)
        for batch in training[indices].unbind(0):
            captured(batch)
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        used += count
    setup = captured.setup_seconds
    loss = float(captured.loss)
    del captured
    eval_rng = torch.Generator(device=DEVICE).manual_seed(24919)
    held = score(forward, validation, correction, density, eval_rng)
    filename = f"{budget}_{name}_{seed}.pt"
    torch.save(flow.state_dict(), OUTPUT / filename)
    return {"name": name, "seed": seed, "budget": budget, "post_odds": after_odds, "updates": used,
            "training_seconds": duration, "setup_seconds": setup, "last_loss": loss,
            "learnable_parameters": sum(item.numel() for item in flow.parameters()),
            "local_checkpoint": filename, "validation": held}


def summarize(rows, months, audit):
    rng = np.random.default_rng(CONFIG["bootstrap_seed"])
    groups = len(np.unique(months))
    indices = rng.integers(groups, size=(CONFIG["bootstrap_draws"], groups))
    output = {}
    for budget in BUDGETS:
        paired = {}
        selected = [row for row in rows if row["budget"] == budget]
        arrays = {name: np.stack([np.asarray(row["validation"]["window_losses"]) for row in selected if row["name"] == name])
                  for name in MODELS}
        for name, scores in arrays.items():
            reference = ("dense_affine", "dense_spline", "shared_dense_spline", "shared_linear_affine", "odds_local")
            results = {other: monthly_bootstrap(scores.mean(axis=0), arrays[other].mean(axis=0), months, indices)
                       for other in reference}
            results["static_odds"] = monthly_bootstrap(scores.mean(axis=0), np.asarray(audit["mixture_with_odds_losses"]), months, indices)
            paired[name] = {"validation_nll": float(scores.mean()), "seed_sd": float(scores.mean(axis=1).std(ddof=1)),
                            "paired": results}
        output[budget] = paired
    return output


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    windows = load_development()
    prefit_start = time.perf_counter()
    training, validation, correction, density, odds, audit, fit_state = prepare_data(windows)
    after_odds, _ = transform_batch(odds, training)
    torch.cuda.synchronize()
    audit["fixed_chart_and_prior_seconds"] = time.perf_counter() - prefit_start
    config = {"settings": CONFIG, "sha256": SHA256, "models": MODELS, "budgets": BUDGETS,
              "train_windows": len(windows["train"][0]), "validation_windows": len(windows["validation"][0]),
              "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(DEVICE)}
    config = json.loads(json.dumps(config))
    config_path = OUTPUT / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == config
        saved = json.loads((OUTPUT / "calibration.json").read_text(encoding="utf-8"))
        assert abs(saved["mixture_with_odds_mean"] - audit["mixture_with_odds_mean"]) < 1e-8
    else:
        config_path.write_text(json.dumps(config, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (OUTPUT / "calibration.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        torch.save(fit_state, OUTPUT / "calibration.pt")
    print("static", audit["mixture_without_odds_mean"], audit["mixture_with_odds_mean"], flush=True)
    numerical_path = OUTPUT / "capture_audit.json"
    if not numerical_path.is_file():
        numerical = {name: capture_audit(name, after_odds if name.startswith(("shared_", "odds_")) else training, density)
                     for name in MODELS}
        numerical_path.write_text(json.dumps(numerical, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    runs_path = OUTPUT / "runs.jsonl"
    rows = [json.loads(row) for row in runs_path.read_text(encoding="utf-8").splitlines()] if runs_path.is_file() else []
    complete = {(row["seed"], row["name"], row["budget"]) for row in rows}
    with runs_path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"] if ACTIVE_SEEDS is None else ACTIVE_SEEDS:
            offset = seed % len(MODELS)
            for budget in BUDGETS:
                for name in MODELS[offset:] + MODELS[:offset]:
                    if (seed, name, budget) in complete:
                        continue
                    inputs = after_odds if name.startswith(("shared_", "odds_")) else training
                    row = fit(name, budget, seed, inputs, validation, correction, density, odds)
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    print(seed, budget, name, row["updates"], row["validation"]["mean_nll_nats_per_coord"], flush=True)
    if len(rows) == len(MODELS) * len(BUDGETS) * len(CONFIG["seeds"]):
        months = windows["validation"][1].astype("datetime64[M]").astype(str)
        summary = summarize(rows, months, audit)
        (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
