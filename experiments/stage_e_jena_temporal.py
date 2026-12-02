import copy
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_e_jena_wind import SHA256, SpectralPreprocessor, jitter, load_windows
from src.architectures.circulant_whitening import CirculantWhitening, PositionWhitening
from src.architectures.fit import SequenceFlow
from src.architectures.fourier_coordinate_transport import FourierCoordinateTransport
from src.architectures.spline_transport import SplineFeatureTransport
from src.baselines.coupling import AttentionCoupling, AttentionSplineCoupling, IdentityMixer
from src.candidates.energy_tree import EnergyTreeTransport
from src.candidates.global_rms_radial import GlobalRMSRadialTransport
from src.candidates.overlap_cycle_phase import OverlapCyclePhase
from src.evaluators.synthetic import gaussian_log_density


OUTPUT = Path(__file__).parent / "results" / "stage_e_jena_temporal_v1"
DEVICE = "cuda"
CONFIG = {"seeds": [2333, 2339, 2341], "steps": 900, "seconds": 10.0, "batch": 96, "lr": 0.0025,
          "pointwise_seed": 2331, "pointwise_steps": 1200, "pointwise_batch": 3072, "pointwise_lr": 0.003,
          "pointwise_depth": 5, "pointwise_bins": 12, "train_noise_views": 4, "chosen_lag": 16,
          "lag_ablation": [0, 4, 16], "covariance_floor": 0.005, "bootstrap_draws": 2000}
RAW_MODELS = ("dense_affine", "linear_affine", "dense_spline", "sample_radial", "tree_coarse", "tree_static",
              "tree_interleaved", "tree_phase")
MODELS = (*RAW_MODELS, "tree_fourier")
BUDGETS = ("updates", "wall_time")
CHARTS = ("raw", "lagged")
ACTIVE_SEEDS = None


class ScoreDirection(nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, state):
        return self.flow.inverse(state)


def build(name):
    def features(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    def sample():
        return GlobalRMSRadialTransport(2, heads=2, width=8, bins=10, inner=(0.075, 3.75),
                                        max_deviation=0.9, positional=True, readout_scale=2.0)

    if name == "dense_spline":
        factory = lambda: AttentionSplineCoupling(2, width=12, positional=True, bins=8, bound=4.0)
    elif name in ("dense_affine", "linear_affine"):
        kernel = "linear" if name.startswith("linear") else "softmax"
        factory = lambda: AttentionCoupling(2, 24, positional=True, kernel=kernel)
    elif name == "sample_radial":
        factory = sample
    else:
        locations = iter(range(4))

        def factory():
            stage = next(locations)
            if stage == 0:
                return sample()
            if name in ("tree_phase", "tree_fourier") and stage == 3:
                return OverlapCyclePhase(width=12, geometry="banked", context="factored")
            interleaved = name == "tree_interleaved" or (name in ("tree_phase", "tree_fourier") and stage == 2)
            tree = EnergyTreeTransport(2, group_size=8 if interleaved else 128, heads=2, width=3, bins=6,
                                       move_root=False, positional=True, layout="interleaved" if interleaved else "adjacent",
                                       shift=(0, 0, 16, 48)[stage], readout_scale=0 if name == "tree_static" else 1.5,
                                       active_depths=(0, 1, 2), descriptor_groups=4, max_deviation=0.9)
            return FourierCoordinateTransport(tree) if name == "tree_fourier" and stage == 2 else tree

    return use_fused_feature_evaluator(SequenceFlow(2, factory, 4, feature_factory=features))


def fixed_noise(windows, preprocess, seed):
    random = torch.Generator(device=windows.device).manual_seed(seed)
    return preprocess.forward(jitter(windows, random))


def pointwise_flow():
    def features(width):
        return SplineFeatureTransport(width, bins=CONFIG["pointwise_bins"], bound=5.0)

    flow = SequenceFlow(2, IdentityMixer, CONFIG["pointwise_depth"], feature_factory=features)
    return use_fused_feature_evaluator(flow).to(DEVICE)


def fit_pointwise(training):
    settings = CONFIG
    torch.manual_seed(settings["pointwise_seed"])
    flow = pointwise_flow()
    flattened = training.reshape(-1, 1, 2)
    random = torch.Generator(device=training.device).manual_seed(settings["pointwise_seed"] + 17)
    template = flattened[:settings["pointwise_batch"]]
    training_step = CapturedFlowUpdate(ScoreDirection(flow), template, lr=settings["pointwise_lr"], weight_decay=0,
                                       dimension=2)
    started = time.perf_counter()
    for _ in range(settings["pointwise_steps"]):
        index = torch.randint(len(flattened), (settings["pointwise_batch"],), device=training.device, generator=random)
        training_step(flattened[index])
    torch.cuda.synchronize()
    timing = {"setup_seconds": training_step.setup_seconds, "training_seconds": time.perf_counter() - started,
              "parameters": sum(item.numel() for item in flow.parameters()), "last_objective": float(training_step.loss)}
    del training_step
    return flow.eval().requires_grad_(False), timing


@torch.no_grad()
def apply_pointwise(flow, windows):
    values, logdet = zip(*(flow.inverse(chunk) for chunk in windows.split(256)))
    return torch.cat(values), torch.cat(logdet)


def density_score(latent, changes):
    dimension = latent.shape[-2] * latent.shape[-1]
    return -(gaussian_log_density(latent) + changes) / dimension


@torch.no_grad()
def prepare_data(training_raw, validation_raw, preprocessor, output, chart):
    original_training = fixed_noise(training_raw, preprocessor, 33177)
    original_validation = fixed_noise(validation_raw, preprocessor, 7783)
    raw_nll = float(density_score(original_validation, preprocessor.logdet).mean())
    if chart == "raw":
        training = [original_training] + [fixed_noise(training_raw, preprocessor, 33177 + i)
                                          for i in range(1, CONFIG["train_noise_views"])]
        diagnostics = {"calibration_nll_nats_per_coord": {"original": raw_nll}}
        return torch.cat(training).contiguous(), original_validation, preprocessor.logdet.expand(len(validation_raw)), diagnostics
    checkpoint = output / "calibration.pt"
    saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True) if checkpoint.is_file() else None
    if saved is not None:
        pointwise = pointwise_flow().eval().requires_grad_(False)
        pointwise.load_state_dict(saved["pointwise"])
        torch.testing.assert_close(saved["initial_center"], preprocessor.center, atol=0, rtol=0)
        torch.testing.assert_close(saved["initial_scale"], preprocessor.scale, atol=0, rtol=0)
        timing = {"reused_frozen_calibration": True}
    else:
        with torch.enable_grad():
            pointwise, timing = fit_pointwise(original_training)
    fitted, ld = apply_pointwise(pointwise, original_training)
    validated, val_ld = apply_pointwise(pointwise, original_validation)
    position = PositionWhitening(fitted, floor=CONFIG["covariance_floor"])
    if saved is not None:
        position.load_state_dict(saved["position"])
    normalized, position_ld = position(fitted)
    normalized_val, position_val_ld = position(validated)
    val_chart_ld = preprocessor.logdet + val_ld
    scores = {"original": raw_nll,
              "pointwise": float(density_score(validated, val_chart_ld).mean()),
              "position": float(density_score(normalized_val, val_chart_ld + position_val_ld).mean())}
    for lag in CONFIG["lag_ablation"]:
        step = CirculantWhitening(normalized, lag=lag, floor=CONFIG["covariance_floor"], periodic=True)
        if lag == CONFIG["chosen_lag"] and saved is not None:
            step.load_state_dict(saved["circulant"])
        transformed, additional_val_ld = step(normalized_val)
        scores[f"lag_{lag}"] = float(density_score(transformed, val_chart_ld + position_val_ld + additional_val_ld).mean())
        if lag == CONFIG["chosen_lag"]:
            whitening = step
            validation = transformed
            validation_ld = val_chart_ld + position_val_ld + additional_val_ld
    recovered, _ = whitening.inverse(validation[:32])
    recovered, _ = position.inverse(recovered)
    recovered, _ = pointwise(recovered)
    reconstructed = preprocessor.inverse(recovered)
    closure = float((reconstructed - preprocessor.inverse(original_validation[:32])).abs().max())
    assert closure < 1e-4
    training = [whitening(normalized)[0]]
    for i in range(1, CONFIG["train_noise_views"]):
        view = fixed_noise(training_raw, preprocessor, 33177 + i)
        fitted_view, _ = apply_pointwise(pointwise, view)
        training.append(whitening(position(fitted_view)[0])[0])
    diagnostics = {"calibration_nll_nats_per_coord": scores, "pointwise_fit": timing,
                   "preprocessing_roundtrip_max": closure, "original_and_lag_logdet": [float(preprocessor.logdet),
                   float(whitening.whitening_logdet)], "mean_pointwise_ld": float(ld.mean()),
                   "position_ld": float(position_ld.mean())}
    if saved is None:
        torch.save({"pointwise": pointwise.state_dict(), "position": position.state_dict(), "circulant": whitening.state_dict(),
                    "initial_center": preprocessor.center, "initial_scale": preprocessor.scale}, checkpoint)
    return torch.cat(training).contiguous(), validation, validation_ld, diagnostics


@torch.no_grad()
def evaluate(flow, validation, pre_ld):
    scores = []
    for x, ld in zip(validation.split(128), pre_ld.split(128)):
        z, flow_ld = flow.inverse(x)
        scores.append(density_score(z, ld + flow_ld))
    losses = torch.cat(scores).cpu().double().numpy()
    x = validation[:24]
    y = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=torch.Generator(device=x.device).manual_seed(41111))
    latent, ld = flow.inverse(x)
    close, il = flow(latent)
    sample, direct = flow(y)
    reverse, opposite = flow.inverse(sample)
    measurements = {"nll_nats_per_coord": float(losses.mean()), "window_losses": losses.tolist(),
                    "two_sided_max": max(float((close - x).abs().max()), float((reverse - y).abs().max())),
                    "logdet_closure_max": max(float((ld + il).abs().max()), float((direct + opposite).abs().max()))}
    return measurements


def capture_audit(name, template):
    torch.manual_seed(2369)
    model = build(name).to(DEVICE)
    eager = ScoreDirection(model)
    replay = copy.deepcopy(eager)
    dimensions = template.shape[-2] * template.shape[-1]
    optimizer = torch.optim.AdamW(eager.parameters(), lr=CONFIG["lr"], weight_decay=0, capturable=True)
    captured = CapturedFlowUpdate(replay, template[:CONFIG["batch"]], lr=CONFIG["lr"], weight_decay=0, dimension=dimensions)
    losses, held = [], None
    for batch in template.split(CONFIG["batch"])[:3]:
        optimizer.zero_grad(set_to_none=True)
        expected = apply_training_update(eager, optimizer, batch, dimensions)
        observed = captured(batch)
        losses.append(float((expected - observed).abs()))
        held = batch[:24]
    with torch.no_grad():
        expected, expected_ld = eager(held)
        observed, observed_ld = replay(held)
    errors = {"loss_max": max(losses), "held_state_max": float((expected - observed).abs().max()),
              "held_logdet_max": float((expected_ld - observed_ld).abs().max()), "capture_setup_seconds": captured.setup_seconds}
    assert errors["loss_max"] < 1e-4 and errors["held_state_max"] < 1e-3 and errors["held_logdet_max"] < 0.03, (name, errors)
    return errors


def fit(name, budget, seed, training, validation, pre_ld, output):
    torch.manual_seed(seed)
    flow = build(name).to(DEVICE)
    dimensions = training.shape[-2] * training.shape[-1]
    template = training[:CONFIG["batch"]]
    captured = CapturedFlowUpdate(ScoreDirection(flow), template, lr=CONFIG["lr"], weight_decay=0, dimension=dimensions)
    random = torch.Generator(device=training.device).manual_seed(seed + 2749)
    updates = 0
    duration = 0.0
    started = time.perf_counter()
    while True:
        if (budget == "updates" and updates >= CONFIG["steps"]) or (budget == "wall_time" and duration >= CONFIG["seconds"]):
            break
        count = min(8, CONFIG["steps"] - updates) if budget == "updates" else 8
        indices = torch.randint(len(training), (count, CONFIG["batch"]), device=training.device, generator=random)
        for batch in training[indices].unbind(0):
            captured(batch)
        torch.cuda.synchronize()
        duration = time.perf_counter() - started
        updates += count
    setup = captured.setup_seconds
    del captured
    result = evaluate(flow, validation, pre_ld)
    parameters = sum(item.numel() for item in flow.parameters())
    state_file = f"{budget}_{name}_{seed}.pt"
    torch.save(flow.state_dict(), output / state_file)
    return {"seed": seed, "model": name, "budget": budget, "updates": updates, "training_seconds": duration,
            "setup_seconds": setup, "parameters": parameters, "validation": result, "local_checkpoint": state_file}


def summarize(rows, months, names):
    output = {}
    rng = np.random.default_rng(35851)
    references = ("dense_affine", "dense_spline", "linear_affine")
    for budget in BUDGETS:
        settings = {}
        for name in names:
            picked = {row["seed"]: row for row in rows if row["model"] == name and row["budget"] == budget}
            scores = [row["validation"]["nll_nats_per_coord"] for row in picked.values()]
            raw = {"nll_nats_per_coord": float(np.mean(scores)), "seed_sd": float(np.std(scores, ddof=1)),
                   "average_updates": float(np.mean([row["updates"] for row in picked.values()])), "pairs": {}}
            for other in references:
                baseline = {row["seed"]: row for row in rows if row["model"] == other and row["budget"] == budget}
                delta = np.stack([np.asarray(row["validation"]["window_losses"]) - baseline[seed]["validation"]["window_losses"]
                                  for seed, row in picked.items()]).mean(axis=0)
                groups = [delta[months == month] for month in np.unique(months)]
                counts = np.asarray([len(group) for group in groups])
                sums = np.asarray([group.sum() for group in groups])
                draw = rng.integers(len(groups), size=(CONFIG["bootstrap_draws"], len(groups)))
                values = sums[draw].sum(axis=-1) / counts[draw].sum(axis=-1)
                raw["pairs"][other] = {"mean_difference": float(delta.mean()), "ci_monthly_95": np.quantile(values, [0.025, 0.975]).tolist()}
            settings[name] = raw
        output[budget] = settings
    return output


def run(chart, raw_training, raw_validation, initial, metadata, months):
    output = OUTPUT / chart
    output.mkdir(parents=True, exist_ok=True)
    names = RAW_MODELS if chart == "raw" else MODELS
    training, validation, pre_ld, diagnostics = prepare_data(raw_training, raw_validation, initial, output, chart)
    print(chart, diagnostics, flush=True)
    configuration = {"settings": CONFIG, "models": list(names), "budgets": list(BUDGETS), "sha256": SHA256, "chart": chart,
                     "dataset": {key: metadata[key] for key in ("train", "validation")}, "torch": torch.__version__,
                     "numpy": np.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(DEVICE)}
    config_path = output / "config.json"
    if config_path.is_file():
        assert json.loads(config_path.read_text(encoding="utf-8")) == configuration
    else:
        config_path.write_text(json.dumps(configuration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    audit_path = output / "capture_audit.json"
    if not audit_path.is_file():
        numerical = {name: capture_audit(name, training[:3 * CONFIG["batch"]]) for name in names}
        audit_path.write_text(json.dumps({"capture_parity": numerical, "calibration": diagnostics}, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")
    gc.collect()
    torch.cuda.empty_cache()
    runs_path = output / "runs.jsonl"
    rows = [json.loads(row) for row in runs_path.read_text(encoding="utf-8").splitlines()] if runs_path.is_file() else []
    complete = {(row["seed"], row["model"], row["budget"]) for row in rows}
    with runs_path.open("a", encoding="utf-8", buffering=1) as stream:
        for seed in CONFIG["seeds"] if ACTIVE_SEEDS is None else ACTIVE_SEEDS:
            offset = seed % len(names)
            for budget in BUDGETS:
                for name in names[offset:] + names[:offset]:
                    if (seed, name, budget) in complete:
                        continue
                    row = fit(name, budget, seed, training, validation, pre_ld, output)
                    if ACTIVE_SEEDS is not None:
                        row["worker_scope"] = "isolated_seed"
                    rows.append(row)
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    print(chart, seed, budget, name, row["updates"], row["validation"]["nll_nats_per_coord"], flush=True)
    expected_count = len(CONFIG["seeds"]) * len(names) * len(BUDGETS)
    if len(rows) == expected_count:
        (output / "summary.json").write_text(json.dumps(summarize(rows, months, names), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    windows, metadata = load_windows()
    raw_training = windows["train"][0].to(DEVICE)
    raw_validation = windows["validation"][0].to(DEVICE)
    initial = SpectralPreprocessor(raw_training)
    for chart in CHARTS:
        run(chart, raw_training, raw_validation, initial, metadata, windows["validation"][1])


if __name__ == "__main__":
    main()
