import json
from pathlib import Path

import torch

from experiments.complementary_pair_recovery_checks import IndependentPairTeacher, chart_quality
from src.evaluators.complementary_pair_recovery import fit_global_givens_angle, givens_chart, recover_complementary_pairs


OUTPUT = Path(__file__).parent / "results" / "complementary_pair_givens_stress.json"
ANGLE = 0.60
PLANES = 128
SEEDS = (6691, 6697, 6701)


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing exploratory angle evidence at {OUTPUT}")
    torch.set_num_threads(2)
    rows = []
    for seed in SEEDS:
        teacher = IndependentPairTeacher(PLANES, seed, noncoincident=True)
        pilot = givens_chart(teacher.sample(8192, seed + 11000, kurtotic=True), ANGLE)
        observations = givens_chart(teacher.sample(6144, seed + 10000, kurtotic=True), ANGLE)
        fitted, signal = fit_global_givens_angle(pilot)
        raw = chart_quality(recover_complementary_pairs(observations), teacher.destination)
        corrected = chart_quality(recover_complementary_pairs(givens_chart(observations, -fitted)), teacher.destination)
        rows.append({"seed": seed, "estimate": float(fitted), "absolute_angle_error": float((fitted - ANGLE).abs()),
                     "angle_moment_magnitude": float(signal), "raw": raw, "after_angle_fit": corrected})
    result = {"mode": "exploratory follow-up fixed after the primary 0.31-radian audit", "device": "cpu",
              "planes": PLANES, "true_angle": ANGLE, "pilot_draws": 8192, "independent_pair_discovery_draws": 6144, "rows": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
