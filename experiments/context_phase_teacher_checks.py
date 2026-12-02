import json
import math
from pathlib import Path

import torch

from src.evaluators.context_phase_teacher import context_phase_forward, context_phase_gains, context_phase_inverse
from src.evaluators.mathematics import examine, relative_error


class Teacher:
    def __call__(self, x):
        return context_phase_forward(x)

    def inverse(self, y):
        return context_phase_inverse(y)


def radii_squared(x):
    return x.unflatten(-1, (-1, 2)).square().sum(-1)


def remote_intervention():
    low = torch.tensor([
        [0.8, 0.1, 1.4, 0.0], [1.0, 0.0, 0.45, 0.0], [0.9, 0.0, 2.0, 0.0],
        [0.3, 1.1, 1.0, 0.0], [1.2, 0.0, 0.25, 0.0], [0.75, 0.0, 0.35, 0.0],
    ], dtype=torch.float64)
    high = low.clone()
    high[4:, 2] = torch.tensor([2.0, 3.0], dtype=low.dtype)
    local = torch.tensor([0, 3])
    assert torch.equal(low[local], high[local])
    low_gains = context_phase_gains(low)
    high_gains = context_phase_gains(high)
    low_out, _ = context_phase_forward(low)
    high_out, _ = context_phase_forward(high)
    changed_value = float((high_out[3, :2] - low_out[3, :2]).norm())
    assert low_gains[0, 0] < -1 and high_gains[0, 0] > 1
    assert changed_value > 0.1
    excluded = low.clone()
    excluded[3, 2] *= 3
    excluded[0, 2] *= 3
    assert torch.equal(context_phase_gains(excluded)[0], low_gains[0])

    different_queries = low.clone()
    different_queries[5, 2] = 2.8
    query_low = different_queries.clone()
    query_high = different_queries.clone()
    query_low[3, :2] *= 0.2
    query_high[3, :2] *= 2.0
    qlow, qhigh = (float(context_phase_gains(point)[0, 0]) for point in (query_low, query_high))
    assert qlow < -0.5 and qhigh > 0.5
    uniform_low, uniform_high = (float(context_phase_gains(point, temperature=1e-8)[0, 0])
                                 for point in (query_low, query_high))
    assert abs(uniform_low - uniform_high) < 1e-6
    return {
        "gain_remote_low": float(low_gains[0, 0]),
        "gain_remote_high": float(high_gains[0, 0]),
        "active_output_change_with_identical_local_pair": changed_value,
        "self_value_and_self_key_exclusion_exact": True,
        "fixed_remote_context_low_query_gain": qlow,
        "fixed_remote_context_high_query_gain": qhigh,
        "nearly_uniform_context_query_gain_difference": abs(uniform_low - uniform_high),
    }


def relative_phase_log_density(alpha, cosine):
    return torch.log1p(-alpha.square()) - torch.log1p(alpha.square() - 2 * alpha * cosine)


def signal_estimate(tokens, sample_count=4096, remote_draws=512):
    z = torch.randn(sample_count, tokens, 6, dtype=torch.float64)
    observed, logdet = context_phase_forward(z)
    gains = context_phase_gains(z)
    split = (tokens + 1) // 2
    w, y = observed[:, 0, -2:], observed[:, split, :2]
    r2, s2 = y.square().sum(-1), w.square().sum(-1)
    cosine = (w * y).sum(-1) / (r2 * s2).sqrt()
    local_strength = r2.sqrt() * (s2 / (1 + s2)).sqrt() / (1 + r2)
    true_log_density = relative_phase_log_density(gains[:, 0, 0] * local_strength, cosine)
    query = torch.tanh(4.2 * (r2 / (1 + r2) - 0.53))
    sample_log_marginal = []
    for q, scale, angle in zip(query.split(64), local_strength.split(64), cosine.split(64)):
        shape = (q.shape[0], remote_draws, tokens // 2 - 1)
        key_radii = -2 * torch.rand(shape, dtype=z.dtype).clamp_min(1e-15).log()
        value_radii = -2 * torch.rand(shape, dtype=z.dtype).clamp_min(1e-15).log()
        key = torch.tanh(4.2 * (key_radii / (1 + key_radii) - 0.53))
        value = torch.tanh(4.0 * (value_radii / (1 + value_radii) - 0.55))
        probabilities = (2.4 * q[:, None, None] * key).softmax(-1)
        hypothetical = 1.85 * torch.tanh(2.6 * (probabilities * value).sum(-1))
        marginal_density = relative_phase_log_density(hypothetical * scale[:, None], angle[:, None])
        sample_log_marginal.append(marginal_density.logsumexp(-1) - math.log(remote_draws))
    conditional_gap = (true_log_density - torch.cat(sample_log_marginal)) / 4
    return {
        "sample_count": sample_count,
        "independent_remote_draws_per_sample": remote_draws,
        "negative_gain_fraction": float((gains < 0).double().mean()),
        "gain_mean": float(gains.mean()),
        "gain_sd": float(gains.std()),
        "oracle_advantage_over_independent_gaussian_nats_per_coordinate": float((-logdet / z[0].numel()).mean()),
        "local_only_conditional_information_estimate_nats_per_coordinate": float(conditional_gap.mean()),
        "local_only_conditional_information_mc_sample_stderr": float(conditional_gap.std() / sample_count**0.5),
        "local_only_estimate_scope": "probe feature zero, one representative edge; finite inner draws in log-mixture",
    }


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    teacher = Teacher()
    cases = {}
    with torch.no_grad():
        for tokens, features in ((2, 2), (4, 2), (5, 4), (7, 6)):
            x = torch.randn(tokens, features, dtype=torch.float64)
            x[0, :2] = 0
            x[-1, -2:] = 0
            y = torch.randn_like(x)
            result = examine(teacher, x, y)
            mapped, _ = teacher(x)
            result["radius_preservation_relative"] = relative_error(radii_squared(mapped), radii_squared(x))
            split = (tokens + 1) // 2
            result["source_identity_exact"] = bool(torch.equal(mapped[:split], x[:split]))
            checks = ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error",
                      "logdet_closure", "radius_preservation_relative")
            assert max(result[name] for name in checks) < 1e-9, result
            assert result["source_identity_exact"]
            if tokens == 2:
                assert torch.equal(mapped, x)
            cases[f"{tokens}x{features}"] = result
        x = torch.randn(2, 3, 16, 6, dtype=torch.float64)
        y, logdet = teacher(x)
        restored, inverse = teacher.inverse(y)
        assert y.shape == x.shape and logdet.shape == x.shape[:-2]
        assert relative_error(restored, x) < 1e-12
        assert float((logdet + inverse).abs().max()) < 1e-12
        diagnostics = {"intervention": remote_intervention()}
        for tokens in (16, 32):
            signal = signal_estimate(tokens)
            assert 0.3 < signal["negative_gain_fraction"] < 0.7
            assert signal["local_only_conditional_information_estimate_nats_per_coordinate"] > 0.01
            diagnostics[str(tokens)] = signal
    evidence = {"seed": 20261202, "device": "cpu", "torch": torch.__version__, "cases": cases,
                "multi_batch_roundtrip": relative_error(restored, x), **diagnostics}
    path = Path(__file__).parent / "results" / "context_phase_teacher_checks.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "context phase teacher checks passed")


if __name__ == "__main__":
    main()
