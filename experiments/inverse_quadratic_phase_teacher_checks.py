import json
from pathlib import Path

import torch

from src.evaluators.inverse_quadratic_phase_teacher import (
    inverse_quadratic_gains,
    inverse_quadratic_phase_forward,
    inverse_quadratic_phase_inverse,
)
from src.evaluators.mathematics import examine, relative_error


ROOT = Path(__file__).parent / "results"
SEED = 765812


class Teacher:
    def __call__(self, x):
        return inverse_quadratic_phase_forward(x)

    def inverse(self, y):
        return inverse_quadratic_phase_inverse(y)


def state_from_radii(active_radii, aligned_source_radii):
    source = (aligned_source_radii / (1 - aligned_source_radii)).sqrt().roll(-1, dims=-1)
    active = (active_radii / (1 - active_radii)).sqrt()
    frozen = torch.stack((source, torch.zeros_like(source)), dim=-1).flatten(-2)
    moving = torch.stack((torch.zeros_like(active), active), dim=-1).flatten(-2)
    return torch.cat((frozen, moving), dim=0)


def intervention():
    lower = torch.tensor([[0.16, 0.5, 0.5], [0.5, 0.5, 0.20], [0.5, 0.5, 0.82]], dtype=torch.float64)
    keys = torch.tensor([[0.50, 0.5, 0.5], [0.17, 0.5, 0.5], [0.83, 0.5, 0.50]], dtype=torch.float64)
    low = state_from_radii(lower, keys)
    remote_high = lower.clone()
    remote_high[1, 2] = 0.85
    modified_remote = state_from_radii(remote_high, keys)
    assert torch.equal(low[[0, 3]], modified_remote[[0, 3]])
    low_gain = float(inverse_quadratic_gains(low)[0, 0])
    remote_gain = float(inverse_quadratic_gains(modified_remote)[0, 0])
    low_output, _ = inverse_quadratic_phase_forward(low)
    remote_output, _ = inverse_quadratic_phase_forward(modified_remote)
    target_change = float((low_output[3, :2] - remote_output[3, :2]).norm())
    assert low_gain < -0.5 and remote_gain > 0.5 and target_change > 0.1

    query_high = lower.clone()
    query_high[0, 0] = 0.84
    modified_query = state_from_radii(query_high, keys)
    assert torch.equal(low[[1, 2, 4, 5]], modified_query[[1, 2, 4, 5]])
    query_gain = float(inverse_quadratic_gains(modified_query)[0, 0])
    assert query_gain > 0.5

    self_value = lower.clone()
    self_value[0, 2] = 0.85
    self_key = keys.clone()
    self_key[0, :2] = 0.1
    self_changed = state_from_radii(self_value, self_key)
    excluded = bool(torch.equal(inverse_quadratic_gains(self_changed)[0], inverse_quadratic_gains(low)[0]))
    assert excluded
    return {
        "target_gain_before_intervention": low_gain,
        "target_gain_after_remote_value_intervention_with_local_pair_fixed": remote_gain,
        "target_output_change_l2": target_change,
        "target_gain_after_query_change_with_remote_edges_fixed": query_gain,
        "self_value_and_self_key_exclusion_exact": excluded,
    }


def radii_squared(x):
    return x.unflatten(-1, (-1, 2)).square().sum(dim=-1)


def signal_estimate(tokens):
    sample_count = 4096
    z = torch.randn(sample_count, tokens, 6, dtype=torch.float64)
    gains = inverse_quadratic_gains(z)
    _, logdet = inverse_quadratic_phase_forward(z)
    per_coordinate = -logdet / z[0].numel()
    result = {
        "sample_count": sample_count,
        "negative_gain_fraction": float((gains < 0).double().mean()),
        "gain_mean": float(gains.mean()),
        "gain_sd": float(gains.std()),
        "teacher_advantage_over_independent_gaussian_nats_per_coordinate": float(per_coordinate.mean()),
        "gaussian_advantage_mc_sample_standard_error": float(per_coordinate.std() / sample_count**0.5),
    }
    assert 0.25 < result["negative_gain_fraction"] < 0.75
    assert result["teacher_advantage_over_independent_gaussian_nats_per_coordinate"] > 0.01
    return result


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    teacher = Teacher()
    keys = ("inverse_forward_relative", "forward_inverse_independent_relative",
            "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error", "logdet_closure",
            "radius_preservation_relative")
    cases = {}
    with torch.no_grad():
        diagnostics = intervention()
        for tokens, features in ((2, 2), (4, 2), (5, 4), (7, 6)):
            x = torch.randn(tokens, features, dtype=torch.float64)
            x[0, :2] = 0
            x[-1, -2:] = 0
            sampled_y = torch.randn_like(x)
            result = examine(teacher, x, sampled_y)
            mapped, _ = teacher(x)
            result["radius_preservation_relative"] = relative_error(radii_squared(mapped), radii_squared(x))
            split = (tokens + 1) // 2
            result["source_identity_exact"] = bool(torch.equal(mapped[:split], x[:split]))
            assert max(result[name] for name in keys) < 1e-10
            assert result["source_identity_exact"]
            if tokens == 2:
                assert torch.equal(mapped, x)
            cases[f"{tokens}x{features}"] = result
        x = torch.randn(2, 3, 12, 6, dtype=torch.float64)
        y, logdet = teacher(x)
        restored, inverse = teacher.inverse(y)
        multi_batch = {
            "roundtrip_relative_error": relative_error(restored, x),
            "maximum_logdet_closure": float((logdet + inverse).abs().max()),
        }
        assert y.shape == x.shape and logdet.shape == x.shape[:-2]
        assert max(multi_batch.values()) < 1e-12
        signal = {str(tokens): signal_estimate(tokens) for tokens in (12, 24)}
    evidence = {"seed": SEED, "device": "cpu", "torch": torch.__version__, "cases": cases,
                "multi_batch": multi_batch, "intervention": diagnostics, "teacher_signal": signal}
    path = ROOT / "inverse_quadratic_phase_teacher_checks.json"
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({"intervention": diagnostics, "teacher_signal": signal})


if __name__ == "__main__":
    main()
