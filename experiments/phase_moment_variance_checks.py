import json
import math
from pathlib import Path

import torch

from experiments.stage_e_phase_moment_routing import CONFIG, create_samples, phase_and_powers


ROOT = Path(__file__).parent / "results"


def squared_distance_fourth_sum(powers):
    a = powers.square().sum(dim=-1)
    sum_power = powers.sum(dim=-2)
    weighted_sum = (powers * a[..., None]).sum(dim=-2)
    gram = powers.mT @ powers
    return (powers.shape[-2] * a.square().sum(-1) + a.sum(dim=-1).square()
            - 4 * (sum_power * weighted_sum).sum(dim=-1) + 2 * gram.square().sum(dim=(-2, -1)))


def main():
    torch.manual_seed(91743)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    powers = torch.randn(4, 17, 8, dtype=torch.float64).sigmoid()
    first, second = torch.triu_indices(17, 17, offset=1)
    explicit = (powers[:, first] - powers[:, second]).square().sum(dim=-1).square().sum(-1)
    compressed = squared_distance_fourth_sum(powers)
    discrepancy = (explicit - compressed).abs().max().item()
    assert discrepancy < 1e-10
    audits = []
    for seed in CONFIG["seeds"]:
        samples, _ = create_samples(CONFIG["selection_samples"], CONFIG["tokens"], seed + 10000)
        _, powers = phase_and_powers(samples.double())
        fourth_moment = squared_distance_fourth_sum(powers).clamp_min(0)
        bound = 2 / powers.shape[-1] * fourth_moment.sum().item() / len(powers)**2
        audits.append({
            "seed": seed,
            "conditional_frobenius_mean_square_upper_bound": bound,
            "conditional_frobenius_rms_upper_bound": math.sqrt(bound),
            "conditional_operator_norm_95_percent_markov_upper_bound": math.sqrt(bound / 0.05),
        })
    checks = {"pair_fourth_sum_max_discrepancy": discrepancy, "conditional_noise_bounds": audits}
    path = ROOT / "phase_moment_variance_checks.json"
    path.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()
