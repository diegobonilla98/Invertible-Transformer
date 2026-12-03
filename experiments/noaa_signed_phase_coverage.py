import json
from pathlib import Path

import torch

from experiments import noaa_ndbc_data
from experiments import stage_e_noaa_wind as wind
from src.candidates.monomial_fibre import MonomialFibreTransport


ROOT = Path(__file__).parent / "results"


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    cohorts, _ = noaa_ndbc_data.load_development()
    train = wind.jitter(cohorts["train"]["windows"], wind.TRAIN_JITTER[0]).double()
    held = wind.jitter(cohorts["development"]["windows"], wind.DEVELOPMENT_JITTER).double()
    scale = train.square().sum(-1).mean().sqrt()
    saved = torch.load(wind.OUTPUT / "calibration.pt", map_location="cpu", weights_only=True)
    chart, _, prefix = wind.restore_calibration(saved)
    model = MonomialFibreTransport().double()
    variants = {"raw_physical": held, "raw_training_rms": held / scale,
                "historical_frozen_chart_and_odds": prefix(chart.forward(held)[0])[0]}
    report = {"training_rms_speed_m_s": float(scale), "pairs_per_variant": held.numel() // 4, "variants": {}}
    for name, state in variants.items():
        z, w = state.unflatten(-2, (-1, 2)).unbind(-2)
        _, energy, product_gate, gate, signature = model._guard(z, w)
        _, lower, upper, _ = model.energy_bounds
        report["variants"][name] = {
            "angular_eligible_fraction": float((gate > 0).double().mean()),
            "radial_eligible_fraction": float(((energy > lower) & (energy < upper) & (product_gate > 0)).double().mean()),
            "mean_angular_gate": float(gate.mean()),
            "mean_signature_magnitude": float(signature.square().sum(-1).sqrt().mean()),
        }
    (ROOT / "noaa_signed_phase_coverage.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
