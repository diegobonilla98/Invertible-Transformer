import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import noaa_ndbc_data as data
from experiments import stage_e_jena_haar_residual as runner
from experiments import stage_e_jena_signed_radial as signed
from experiments.noaa_ndbc_confirmation import file_sha256
from experiments.stage_e_jena_odds_transformer import transform_batch
from experiments.stage_e_jena_wind import SpectralPreprocessor
from src.architectures.circulant_whitening import CirculantWhitening, PositionWhitening
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.haar_energy_calibration import HaarConjugate, packed_haar
from src.evaluators.energy_odds_dilation import fit_dilations


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).parent / "results" / "stage_e_noaa_wind_v1"
PROTOCOL = ROOT / "research" / "noaa_ndbc_fit_protocol.md"
DEVICE = "cuda"
CANDIDATE = "signed_fused"
PRIMARY = ("shared_linear_affine", "shared_dense_spline")
SECONDARY = ("sign_blind", "signed_pool")
MODELS = (CANDIDATE, *SECONDARY, *PRIMARY)
BUDGETS = ("updates", "wall_time")
SEEDS = (3511, 3527, 3541)
TRAIN_JITTER = (91217, 91218, 91219, 91220)
DEVELOPMENT_JITTER = 91229
CONFIRMATION_JITTER = 91243
BOOTSTRAP_SEED = 91307
BOOTSTRAP_DRAWS = 10000
JITTER_HALF_WIDTH = 0.05
MARGIN = 0.005
ACTIVE_SEED = None


def build(name):
    if name not in MODELS:
        raise ValueError(f"unknown NOAA density model {name}")
    model = runner.build(name) if name in PRIMARY else signed.build(
        "signed_joint" if name == CANDIDATE else name)
    for module in model.modules():
        if isinstance(module, CompactPairRadialTransport):
            module.spline_builder = fused_quadratic_spline
    return model


def jitter(windows, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.rand(windows.shape, dtype=torch.float64, generator=generator)
    return (windows.double() + (noise * (2 * JITTER_HALF_WIDTH) - JITTER_HALF_WIDTH)).float()


def write(path, value):
    pending = path.with_suffix(path.suffix + ".part")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(path)


class PhysicalChart:
    def __init__(self, initial, position, lag):
        self.initial, self.position, self.lag = initial, position, lag

    def forward(self, windows):
        initial = self.initial.forward(windows.double())
        position, first = self.position(initial)
        whitened, second = self.lag(position)
        return whitened, self.initial.logdet + first + second

    def inverse(self, windows):
        lag, first = self.lag.inverse(windows.double())
        position, second = self.position.inverse(lag)
        return self.initial.inverse(position), first + second - self.initial.logdet

    def state(self):
        return {"center": self.initial.center, "scale": self.initial.scale, "logdet": self.initial.logdet,
                "position": self.position.state_dict(), "lag": self.lag.state_dict()}

    @classmethod
    def restore(cls, saved):
        initial = SpectralPreprocessor.__new__(SpectralPreprocessor)
        initial.center, initial.scale, initial.logdet = saved["center"], saved["scale"], saved["logdet"]
        buffers = {"center", "whitener", "colorer", "whitening_logdet"}
        layers = []
        for kind, state in ((PositionWhitening, saved["position"]), (CirculantWhitening, saved["lag"])):
            if state.keys() != buffers:
                raise ValueError("unexpected physical chart checkpoint buffers")
            layer = kind.__new__(kind)
            nn.Module.__init__(layer)
            for name, value in state.items():
                layer.register_buffer(name, value)
            layers.append(layer)
        position, lag = layers
        lag.tokens, lag.features = position.center.shape
        return cls(initial, position, lag)


def calibrated_prefix(chronological, haar):
    first = EnergyOddsTree(2, group_size=data.LENGTH).double().set_strengths(tuple(chronological))
    second = EnergyOddsTree(2, group_size=data.LENGTH).double().set_strengths(tuple(haar))
    return runner.FrozenPrefix(first, HaarConjugate(second)).requires_grad_(False)


@torch.no_grad()
def fit_calibration(first):
    initial = SpectralPreprocessor(first.double())
    spectral = initial.forward(first.double())
    position = PositionWhitening(spectral, floor=0.005)
    lag = CirculantWhitening(position(spectral)[0], lag=16, floor=0.005, periodic=True)
    chart = PhysicalChart(initial, position, lag)
    whitened, _ = chart.forward(first)
    density = IsotropicScaleMixture.fit(whitened, components=16, updates=200)
    chronological = fit_dilations(whitened.numpy())
    odds = EnergyOddsTree(2, group_size=data.LENGTH).double().set_strengths(tuple(chronological))
    haar = fit_dilations(packed_haar(odds(whitened)[0]).numpy())
    return {"chart": chart.state(), "mixture": density.state_dict(),
            "chronological_strengths": chronological, "haar_strengths": haar}


def restore_calibration(saved):
    chart = PhysicalChart.restore(saved["chart"])
    mixture = saved["mixture"]
    density = IsotropicScaleMixture(mixture["log_weights"].exp(), mixture["variances"])
    density.load_state_dict(mixture)
    prefix = calibrated_prefix(saved["chronological_strengths"], saved["haar_strengths"])
    return chart, density, prefix


@torch.no_grad()
def prepare(cohorts, saved):
    chart, density, prefix = restore_calibration(saved)
    train = cohorts["train"]["windows"]
    held = jitter(cohorts["development"]["windows"], DEVELOPMENT_JITTER)
    validation, correction = chart.forward(held)
    transformed, first = prefix(validation)
    decoded, inverse = prefix.inverse(transformed)
    recovered, opposite = chart.inverse(decoded)
    state_gap = float((recovered - held).abs().max())
    det_gap = float((first + inverse + correction + opposite).abs().max())
    if not state_gap < 1e-10 or not det_gap < 1e-8:
        raise FloatingPointError((state_gap, det_gap))
    nll = -(density.log_density(transformed) + first + correction) / (data.LENGTH * 2)
    audit = {"physical_chart_and_prefix_state_max_abs_m_s": state_gap, "logdet_closure_max": det_gap,
             "static_window_losses": nll.tolist(), "static_nll": float(nll.mean()),
             "chronological_strengths": saved["chronological_strengths"], "haar_strengths": saved["haar_strengths"],
             "prior_variances": density.variances.tolist(), "prior_weights": density.log_weights.exp().tolist()}
    training = torch.cat([chart.forward(jitter(train, seed))[0].float() for seed in TRAIN_JITTER]).to(DEVICE)
    density, prefix = (module.to(device=DEVICE, dtype=torch.float32) for module in (density, prefix))
    training, _ = transform_batch(prefix, training)
    return training, validation.float().to(DEVICE), correction.float().to(DEVICE), density, prefix, audit


def expected_keys():
    return {(budget, name, seed) for budget in BUDGETS for name in MODELS for seed in SEEDS}


def read_runs():
    path = OUTPUT / "runs.jsonl"
    return [json.loads(row) for row in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def configuration(cohorts):
    return {"seeds": list(SEEDS), "models": list(MODELS), "budgets": list(BUDGETS), "batch_size": 96,
            "updates": 600, "optimizer_seconds": 8.0, "learning_rate": 0.0025,
            "training_jitter_seeds": list(TRAIN_JITTER), "development_jitter_seed": DEVELOPMENT_JITTER,
            "jitter_half_width_m_s": JITTER_HALF_WIDTH, "confirm_jitter_seed": CONFIRMATION_JITTER,
            "bootstrap_draws": BOOTSTRAP_DRAWS, "bootstrap_seed": BOOTSTRAP_SEED, "margin": MARGIN,
            "eligibility_sha256": file_sha256(data.AUDIT), "protocol_sha256": file_sha256(PROTOCOL),
            "windows": {name: len(split["windows"]) for name, split in cohorts.items()},
            "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(DEVICE)}


def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cohorts, eligibility = data.load_development()
    if json.loads(json.dumps(eligibility)) != json.loads(data.AUDIT.read_text(encoding="utf-8")):
        raise ValueError("training and development archives disagree with the fixed eligibility receipt")
    config = configuration(cohorts)
    if any((runner.CONFIG[key] != value for key, value in (("batch", 96), ("steps", 600), ("seconds", 8.0), ("lr", 0.0025)))):
        raise ValueError("underlying optimizer settings disagree with the prospective protocol")
    config_file = OUTPUT / "config.json"
    calibration_file = OUTPUT / "calibration.pt"
    if config_file.exists() and json.loads(config_file.read_text(encoding="utf-8")) != config:
        raise ValueError("cannot resume with a different development configuration")
    if not calibration_file.exists():
        starting_view = jitter(cohorts["train"]["windows"], TRAIN_JITTER[0])
        torch.save(fit_calibration(starting_view), calibration_file)
    training, validation, correction, prior, prefix, calibration = prepare(
        cohorts, torch.load(calibration_file, map_location="cpu", weights_only=True))
    write(config_file, config)
    write(OUTPUT / "calibration.json", calibration)
    print("static NOAA development NLL", calibration["static_nll"], flush=True)
    audit_file = OUTPUT / "capture_audit.json"
    if not audit_file.exists():
        write(audit_file, {name: runner.audit(name, training, prior, factory=build) for name in MODELS})
    runs = read_runs()
    seen = {(row["budget"], row["name"], row["seed"]) for row in runs}
    if len(seen) != len(runs) or not seen <= expected_keys():
        raise ValueError("development run IDs do not form a unique subset of the locked design")
    for seed in SEEDS if ACTIVE_SEED is None else (ACTIVE_SEED,):
        offset = seed % len(MODELS)
        for budget in BUDGETS:
            for name in MODELS[offset:] + MODELS[:offset]:
                if (budget, name, seed) in seen:
                    continue
                row = runner.fit(name, budget, seed, training, validation, correction, prior, prefix,
                                 factory=build, output=OUTPUT)
                with (OUTPUT / "runs.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(row, allow_nan=False) + "\n")
                runs.append(row)
                print(seed, budget, name, row["validation"]["mean_nll_nats_per_coord"], flush=True)
                gc.collect()
                torch.cuda.empty_cache()
    if len(runs) == len(expected_keys()):
        months = cohorts["development"]["months"]
        write(OUTPUT / "summary.json", runner.summarize(runs, months, calibration, MODELS, BUDGETS))


if __name__ == "__main__":
    main()
