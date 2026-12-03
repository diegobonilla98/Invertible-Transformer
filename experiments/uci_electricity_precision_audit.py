import json

import numpy as np
import torch

from experiments import stage_e_uci_electricity as study
from experiments import stage_e_uci_electricity_confirmation as confirmation
from experiments import uci_electricity_data as data
from experiments import uci_electricity_release as release
from experiments.stage_e_jena_odds_transformer import FrozenOddsFlow
from src.baselines.coupling import IdentityMixer


OUTPUT = study.OUTPUT / "confirmation_precision.json"


def residual_error(expected, actual):
    error = (actual - expected).abs()
    return {"max_abs": float(error.max()), "max_relative_to_1_plus_abs": float((error / (1 + expected.abs())).max())}


def report_path(flow, chart, density, physical, normalized, correction, dtype):
    device = study.DEVICE
    before = normalized.to(device=device, dtype=dtype)
    latent, first = flow.inverse(before)
    reconstructed, second = flow(latent)
    recovered, opposite = chart.inverse(reconstructed.cpu().double())
    random = torch.Generator(device=device).manual_seed(24919)
    independent = density.sample(len(before), before.shape[-2], before.shape[-1], generator=random)
    standardized, third = flow(independent)
    generated, reverse = chart.inverse(standardized.cpu().double())
    recharted, correction_inverse = chart.forward(generated)
    closed, fourth = flow.inverse(recharted.to(standardized))
    return {"observed_kw": residual_error(physical, recovered),
            "observed_normalized": residual_error(before, reconstructed),
            "independent_latent": residual_error(independent, closed),
            "observed_logdet_max_abs": float((first.cpu().double() + second.cpu().double() + correction + opposite).abs().max()),
            "latent_logdet_max_abs": float((third.cpu().double() + fourth.cpu().double() + reverse
                                          + correction_inverse).abs().max())}


@torch.no_grad()
def main():
    if not confirmation.RESULT.is_file():
        raise FileNotFoundError("the completed registered score archive is required for the diagnostic")
    _, commit = confirmation.verify_lock()
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    fixed_report = json.loads(confirmation.RESULT.read_text(encoding="utf-8"))
    if fixed_report["lock_commit"] != commit:
        raise ValueError("the confirmation outcome and checkpoint lock disagree")
    results = {}
    for length in data.LENGTHS:
        cohort, _ = release.load_confirmation(verify_lock=confirmation.verify_lock, length=length)
        scoped = fixed_report["lengths"][str(length)]
        raw = data.jitter(cohort, data.CONFIRMATION_JITTER_SEED)
        if confirmation.bytes_digest(raw.numpy(), "<f4") != scoped["windows"]["jittered_windows_sha256_le_f32"]:
            raise ValueError("the diagnostic inputs differ from the frozen likelihood inputs")
        physical = raw[np.asarray(scoped["windows"]["closure_window_positions"], dtype=np.int64)]
        saved = torch.load(study.OUTPUT / f"calibration_{length}.pt", map_location="cpu", weights_only=True)
        chart, _, _ = study.restore_calibration(saved)
        normalized, correction = chart.forward(physical)
        without_quantization = chart.inverse(normalized)[0]
        with_quantization = chart.inverse(normalized.float().double())[0]
        diagnostics = {"chart_only_fp64": residual_error(physical, without_quantization),
                       "chart_only_quantize_once_at_normalized_state_to_fp32": residual_error(physical, with_quantization)}
        models = {}
        for dtype in (torch.float32, torch.float64):
            _, density, transform = study.restore_calibration(saved)
            density, transform = (layer.to(device=study.DEVICE, dtype=dtype) for layer in (density, transform))
            precision = {"prefix_only": report_path(FrozenOddsFlow(transform, IdentityMixer()), chart,
                                                     density, physical, normalized, correction, dtype)}
            for budget in study.BUDGETS:
                for name in study.MODELS:
                    for seed in study.SEEDS:
                        tag = f"{budget}_{name}_{seed}"
                        model = study.wind.build(name).to(device=study.DEVICE, dtype=dtype).eval()
                        model.load_state_dict(torch.load(study.OUTPUT / f"{tag}.pt", map_location="cpu", weights_only=True))
                        precision[tag] = report_path(FrozenOddsFlow(transform, model), chart, density, physical,
                                                     normalized, correction, dtype)
            models[str(dtype)] = precision
        results[str(length)] = {"chart": diagnostics, "flows": models}
    study.wind.write(OUTPUT, {"lock_commit": commit, "scope": "post-release round trips only, no likelihood refit or rescoring",
                              "lengths": results})
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
