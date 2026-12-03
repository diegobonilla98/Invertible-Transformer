import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import cross_site_prsa_data as data
from experiments import stage_e_jena_haar_residual as runner
from experiments.captured_flow_update import apply_training_update
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from experiments.stage_e_jena_signed_radial import SignBlindRadial
from src.architectures.fit import SequenceFlow
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.architectures.spline_transport import SplineFeatureTransport
from src.baselines.coupling import AttentionCoupling, AttentionSplineCoupling, IdentityMixer
from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.evaluators.mathematics import jacobian


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "cross_site_prsa_development_v1"
AUDIT = Path(__file__).parent / "results" / "cross_site_prsa_preparation_audit.json"
PROTOCOL = ROOT / "research" / "cross_site_prsa_fit_protocol.md"
DEPTH = 4
FEATURES = 4
SEEDS = (49131, 49139, 49157)
BUDGETS = ("updates", "wall_time")
UPDATES = 600
WALL_SECONDS = 8.0
BATCH = 96
LR = 0.0025
MODEL = "signed_joint"
PRIMARY = ("linear_affine", "dense_spline")
SECONDARY = ("sign_blind", "signed_pool")
MODELS = (MODEL, *SECONDARY, *PRIMARY)
CELLS = ("development_seen", "development_unseen")
ACTIVE_SEED = None
MARGIN = 0.005
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 49181
COVARIANCE_FLOOR = 0.005
PRIOR_COMPONENTS = 16
PRIOR_UPDATES = 200
RADIAL_WIDTH = 7
COUPLING_WIDTHS = {"linear_affine": 32, "dense_spline": 10}


class PhysicalAffineChart:
    def __init__(self, physical, center, whitener, colorer, token_logdet):
        self.physical = physical
        self.center = center
        self.whitener = whitener
        self.colorer = colorer
        self.token_logdet = token_logdet

    @classmethod
    @torch.no_grad()
    def fit(cls, first_perturbed_training):
        physical = data.PhysicalConcentrationChart.fit(first_perturbed_training)
        values = physical.forward(first_perturbed_training)[0].flatten(0, -2)
        center = values.mean(dim=0)
        residual = values - center
        covariance = (residual.mT @ residual) / len(residual)
        spectrum, basis = torch.linalg.eigh(covariance)
        spectrum = spectrum.clamp_min(COVARIANCE_FLOOR * covariance.diagonal().mean().clamp_min(1e-12))
        root = spectrum.sqrt()
        return cls(physical, center, (basis * root.reciprocal()) @ basis.mT,
                   (basis * root) @ basis.mT, -root.log().sum())

    def forward(self, physical):
        charted, logdet = self.physical.forward(physical)
        output = (charted - self.center.to(charted)) @ self.whitener.to(charted)
        return output, logdet + physical.shape[-2] * self.token_logdet.to(charted)

    def inverse(self, standardized):
        standardized = standardized.double()
        charted = standardized @ self.colorer.to(standardized) + self.center.to(standardized)
        output, logdet = self.physical.inverse(charted)
        return output, logdet - standardized.shape[-2] * self.token_logdet.to(standardized)

    def state(self):
        return {"physical_scales": self.physical.scales, "center": self.center, "whitener": self.whitener,
                "colorer": self.colorer, "token_logdet": self.token_logdet}

    @classmethod
    def restore(cls, state):
        return cls(data.PhysicalConcentrationChart(state["physical_scales"]), state["center"], state["whitener"],
                   state["colorer"], state["token_logdet"])


def build(name):
    if name not in MODELS:
        raise ValueError(f"unknown cross-site model {name}")
    levels = iter(range(DEPTH))

    def mixer():
        if name == "linear_affine":
            return AttentionCoupling(FEATURES, COUPLING_WIDTHS[name], heads=2, positional=True, kernel="linear")
        if name == "dense_spline":
            return AttentionSplineCoupling(FEATURES, COUPLING_WIDTHS[name], heads=2, positional=True, kernel="softmax",
                                           bins=8, bound=4.0)
        kind = SignBlindRadial if name == "sign_blind" else CompactPairRadialTransport
        return kind(FEATURES, heads=2, width=RADIAL_WIDTH, bins=5, inner=(0.16, 4.2), outer=(0.08, 6.4),
                    positional=True, shift=next(levels) % 2, mean_query=name == "signed_pool", readout_scale=2.0,
                    spline_builder=fused_quadratic_spline)

    def feature(width):
        return SplineFeatureTransport(width, bins=8, bound=4.0)

    return use_fused_feature_evaluator(SequenceFlow(FEATURES, mixer, DEPTH, feature_factory=feature))


def restore_calibration(saved):
    chart = PhysicalAffineChart.restore(saved["chart"])
    mixture = saved["mixture"]
    prior = IsotropicScaleMixture(mixture["log_weights"].exp(), mixture["variances"])
    prior.load_state_dict(mixture)
    return chart, prior


def fit_calibration(raw_training):
    first = data.jitter(raw_training, data.TRAIN_JITTER_SEEDS[0])
    chart = PhysicalAffineChart.fit(first)
    transformed = chart.forward(first)[0]
    prior = IsotropicScaleMixture.fit(transformed, components=PRIOR_COMPONENTS, updates=PRIOR_UPDATES)
    return {"chart": chart.state(), "mixture": prior.state_dict()}


def part_snapshot(part):
    contents = np.ascontiguousarray(part["windows"].numpy(), dtype="<f8")
    keys = [f"{timestamp}|{site}" for timestamp, site in zip(part["start"], part["station"], strict=True)]
    return {"shape": list(contents.shape), "values_sha256_le_f64": hashlib.sha256(contents.tobytes()).hexdigest(),
            "site_time_order_sha256": hashlib.sha256("\n".join(keys).encode("ascii")).hexdigest()}


def physical_development(cohorts, chart, device):
    prepared = [chart.forward(data.jitter(cohorts[name]["windows"], data.DEVELOPMENT_JITTER_SEED)) for name in CELLS]
    states, logdets = zip(*prepared, strict=True)
    return torch.cat(states).to(device=device, dtype=torch.float32), torch.cat(logdets).to(device=device)


def source_evidence():
    receipt_bytes = data.OUTPUT.read_bytes()
    receipt = json.loads(receipt_bytes)
    if receipt["archive"]["outer_sha256"] != data.SOURCE_SHA256:
        raise ValueError("the eligibility receipt names a different source")
    return {"eligibility_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
            "archive_sha256": data.SOURCE_SHA256,
            "fit_protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "shared_runner_sha256": hashlib.sha256(Path(runner.__file__).read_bytes()).hexdigest(),
            "models": list(MODELS), "seeds": list(SEEDS), "budgets": list(BUDGETS),
            "lengths": list(data.LENGTHS), "fixed_updates": UPDATES, "wall_time_seconds": WALL_SECONDS,
            "batch_size": BATCH, "learning_rate": LR, "features": FEATURES, "depth": DEPTH,
            "radial_width_per_head": RADIAL_WIDTH, "coupling_total_widths": COUPLING_WIDTHS,
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws": BOOTSTRAP_DRAWS,
            "prior_components": PRIOR_COMPONENTS, "prior_updates": PRIOR_UPDATES, "margin": MARGIN}


def check_runner():
    expected = {"steps": UPDATES, "seconds": WALL_SECONDS, "batch": BATCH, "lr": LR}
    if any(runner.CONFIG[key] != value for key, value in expected.items()) or tuple(runner.BUDGETS) != BUDGETS:
        raise ValueError("the shared training runner differs from the frozen fit budget")
    if FEATURES != len(data.CHANNELS):
        raise ValueError("the frozen physical chart and model disagree on channel count")
    if ACTIVE_SEED is not None and ACTIVE_SEED not in SEEDS:
        raise ValueError("use a registered fit seed")
    return expected


def cpu_audit():
    torch.set_num_threads(2)
    budgets = check_runner()
    by_length = {length: data.load_development(length) for length in data.LENGTHS}
    training = by_length[data.LENGTHS[0]]["train"]["windows"]
    saved = fit_calibration(training)
    chart, prior = restore_calibration(saved)
    physical = data.jitter(training[:2], data.TRAIN_JITTER_SEEDS[0])
    whitened, correction = chart.forward(physical)
    closed, opposite = chart.inverse(whitened)
    error = float(((closed - physical).abs() / (1 + physical.abs())).max())
    logdet_error = float((correction + opposite).abs().max())
    small = physical[0, :3]
    matrix = jacobian(chart.forward, small)
    derivative_error = float((torch.linalg.slogdet(matrix).logabsdet - chart.forward(small)[1]).abs())
    assert error < 1e-11 and logdet_error < 1e-9 and derivative_error < 1e-10
    train_state = chart.forward(data.jitter(training[:BATCH], data.TRAIN_JITTER_SEEDS[0]))[0].float()
    arms = {}
    with torch.random.fork_rng(devices=[]):
        for name in MODELS:
            torch.random.default_generator.manual_seed(SEEDS[0])
            model = build(name)
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            score = runner.temporal.ScoreDirection(model)
            optimizer = torch.optim.AdamW(score.parameters(), lr=LR, weight_decay=0)
            objective = apply_training_update(score, optimizer, train_state, data.LENGTHS[0] * FEATURES, prior.log_density)
            assert torch.isfinite(objective)
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            with torch.no_grad():
                z, a = model.inverse(train_state[:8])
                x, b = model(z)
                base = prior.sample(8, data.LENGTHS[0], FEATURES, generator=torch.Generator().manual_seed(24919)).float()
                y, c = model(base)
                independent, d = model.inverse(y)
                state_error = max(float((x - train_state[:8]).abs().max()), float((independent - base).abs().max()))
                ld_error = max(float((a + b).abs().max()), float((c + d).abs().max()))
                assert state_error < 2e-4 and ld_error < 1e-2
                arms[name] = {"parameters": parameter_count, "single_discarded_cpu_update_finite": True,
                              "normalized_state_closure_max": state_error, "logdet_closure_max": ld_error}
    assert all(arms[name]["parameters"] == arms[MODEL]["parameters"] for name in SECONDARY)
    development_shapes = {str(length): {name: part_snapshot(part) for name, part in cohorts.items()}
                          for length, cohorts in by_length.items()}
    result = {"source": source_evidence(), "shared_runner_budgets": budgets, "development_input_receipts": development_shapes,
              "candidate_counts": arms, "physical_asinh_scales": chart.physical.scales.tolist(),
              "whitening_token_logdet": float(chart.token_logdet), "fp64_physical_state_closure": error,
              "fp64_physical_logdet_closure": logdet_error, "fp64_ambient_logdet_ad_error": derivative_error,
              "prepared_train_view_count": len(data.TRAIN_JITTER_SEEDS) * len(training), "no_development_model_scores": True}
    AUDIT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(AUDIT, flush=True)


def compare_cell(scores, cohort):
    names = cohort["station"]
    months, membership = np.unique(cohort["months"], return_inverse=True)
    counts = np.bincount(membership)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(months), size=(BOOTSTRAP_DRAWS, len(months)))
    base = scores[MODEL].mean(axis=0)
    arms = {name: {"nll": float(matrix.mean()), "seed_means": matrix.mean(axis=1).tolist(),
                   "site_means": {site: float(matrix[:, names == site].mean()) for site in np.unique(names)}}
            for name, matrix in scores.items()}
    comparisons = {}
    for name in (*PRIMARY, *SECONDARY):
        difference = base - scores[name].mean(axis=0)
        totals = np.bincount(membership, weights=difference)
        sampled = totals[draws].sum(axis=-1) / counts[draws].sum(axis=-1)
        site_means, boot_by_site = {}, []
        for site in np.unique(names):
            selection = names == site
            site_means[site] = float(difference[selection].mean())
            site_total = np.bincount(membership[selection], weights=difference[selection], minlength=len(months))
            site_count = np.bincount(membership[selection], minlength=len(months))
            denominator = site_count[draws].sum(axis=-1)
            mean_draws = np.divide(site_total[draws].sum(axis=-1), denominator, where=denominator > 0,
                                   out=np.full(BOOTSTRAP_DRAWS, np.nan))
            boot_by_site.append(mean_draws)
        sensitivity = np.mean(np.stack(boot_by_site), axis=0)
        sensitivity = sensitivity[np.isfinite(sensitivity)]
        comparisons[name] = {"candidate_minus_reference": float(difference.mean()),
                             "two_sided_95": np.quantile(sampled, (0.025, 0.975)).tolist(),
                             "one_sided_95_upper": float(np.quantile(sampled, 0.95)),
                             "site_means": site_means,
                             "site_equal_candidate_minus_reference": float(np.mean(list(site_means.values()))),
                             "site_equal_two_sided_95": np.quantile(sensitivity, (0.025, 0.975)).tolist(),
                             "site_equal_valid_bootstrap_draws": len(sensitivity)}
    return {"occupied_months": months.tolist(), "month_window_counts": counts.tolist(), "arms": arms,
            "comparisons": comparisons}


def archive_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def append_row(path, row):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, allow_nan=False) + "\n")


def build_summary(rows, cohorts):
    cells = {}
    starts = np.cumsum([0, *[len(cohorts[name]["windows"]) for name in CELLS]])
    for index, cell in enumerate(CELLS):
        cells[cell] = {}
        for budget in BUDGETS:
            row_index = {(row["name"], row["seed"]): row for row in rows if row["budget"] == budget}
            matrices = {arm: np.stack([np.asarray(row_index[(arm, seed)]["validation"]["window_losses"], dtype=np.float64)
                                       for seed in SEEDS])[:, starts[index]:starts[index + 1]] for arm in MODELS}
            if any(not np.isfinite(matrix).all() or matrix.shape != (len(SEEDS), starts[index + 1] - starts[index])
                   for matrix in matrices.values()):
                raise ValueError("development per-window likelihood archive does not align with the fixed cohort")
            cells[cell][budget] = compare_cell(matrices, cohorts[cell])
    return cells


def write(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


def train_cuda():
    check_runner()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    device = "cuda"
    runner.DEVICE = device
    cohorts = data.load_development(data.LENGTHS[0])
    OUTPUT.mkdir(parents=True, exist_ok=True)
    config = source_evidence() | {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                                  "gpu": torch.cuda.get_device_name(),
                                  "input_receipts": {name: part_snapshot(part) for name, part in cohorts.items()}}
    config_path = OUTPUT / "config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("the resumed run differs from the recorded fit configuration")
    write(config_path, config)
    calibration = OUTPUT / "calibration.pt"
    if not calibration.is_file():
        torch.save(fit_calibration(cohorts["train"]["windows"]), calibration)
    saved = torch.load(calibration, map_location="cpu", weights_only=True)
    chart, prior = restore_calibration(saved)
    prior = prior.to(device=device, dtype=torch.float32)
    prefix = IdentityMixer().to(device)
    training = torch.cat([chart.forward(data.jitter(cohorts["train"]["windows"], seed))[0]
                          for seed in data.TRAIN_JITTER_SEEDS]).to(device=device, dtype=torch.float32)
    validation, correction = physical_development(cohorts, chart, device)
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
        rotation = seed % len(MODELS)
        for budget in BUDGETS:
            for name in MODELS[rotation:] + MODELS[:rotation]:
                key = (budget, seed, name)
                if key in seen:
                    continue
                row = runner.fit(name, budget, seed, training, validation, correction, prior, prefix, factory=build, output=OUTPUT)
                append_row(path, row)
                rows.append(row)
                print("cross-site development", name, budget, seed, row["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(rows) != len(expected):
        return
    write(OUTPUT / "summary_64.json", build_summary(rows, cohorts))
    transfer_length = data.LENGTHS[1]
    sensitivity_cohorts = data.load_development(transfer_length)
    transfer_v, transfer_c = physical_development(sensitivity_cohorts, chart, device)
    sensitivity_rows = []
    with torch.no_grad():
        for row in rows:
            model = build(row["name"]).to(device).eval()
            model.load_state_dict(torch.load(OUTPUT / row["local_checkpoint"], map_location="cpu", weights_only=True))
            flow = FrozenOddsFlow(prefix, model).eval()
            score = runner.temporal.score(flow, transfer_v, transfer_c, prior, torch.Generator(device=device).manual_seed(24919))
            if score["state_closure_max"] >= 2e-4 or score["logdet_closure_max"] >= 1e-2:
                raise FloatingPointError((row["local_checkpoint"], score))
            sensitivity_rows.append(row | {"validation": score, "transfer_length": transfer_length})
    write(OUTPUT / "transfer_128.json", sensitivity_rows)
    write(OUTPUT / "summary_128.json", build_summary(sensitivity_rows, sensitivity_cohorts))


if __name__ == "__main__":
    cpu_audit()
