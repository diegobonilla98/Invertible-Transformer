import json
import math
from pathlib import Path

import torch

from src.architectures.fit import FeatureTransport
from src.architectures.hybrid import Composition
from src.architectures.spectral_torus import SpectralTorus
from src.candidates.directional_gram import DirectionalGramAttention
from src.candidates.gram_adaptive import GramAdaptive
from src.candidates.gram_span import GramSpanAdaptive
from src.candidates.moving_fibre_spline import MovingFibreSpline
from src.candidates.paired_token_rotation import PairedTokenRotation
from src.evaluators.mathematics import directional_check, examine, jacobian


ROOT = Path(__file__).parent / "results"


def receiver_derivative(model, x):
    tokens, features = x.shape
    boundary = (tokens // 2) * features
    full = jacobian(model, x)
    return full[:boundary, boundary:]


def measure_rank(name, model, state, cap):
    cross = receiver_derivative(model, state)
    singulars = torch.linalg.svdvals(cross)
    count = int((singulars > 1e-10).sum())
    assert count <= cap
    return {"model": name, "shape": list(state.shape), "upper_bound": cap, "observed_rank": count,
            "cross_block_singular_values": singulars.tolist()}


def dimension_limits():
    rows = []
    features = 3
    probe_stack = []
    state = torch.randn(16, features, dtype=torch.float64)
    for layers in (1, 2, 4):
        while len(probe_stack) < 2 * layers:
            local = FeatureTransport(features).double()
            local.shape.data.normal_(std=0.25)
            probe_stack.extend([local, GramAdaptive(features, strength=0.6).double()])
        model = Composition(probe_stack)
        rows.append(measure_rank(f"{layers}_moving_probes", model, state, layers * features))
    model = DirectionalGramAttention(features, kernel="softmax", strength=0.6, heads=2).double()
    rows.append(measure_rank("directional_gram_softmax", model, state, features))
    model = GramSpanAdaptive(features, strength=0.6).double()
    rows.append(measure_rank("moving_span", model, state, 2 * features))
    model = MovingFibreSpline(features, initial_a=1.35).double()
    with torch.no_grad():
        model.log_heights.normal_(std=0.6)
    rows.append(measure_rank("moving_fibre_spline", model, state, features))
    state = torch.randn(24, 2, dtype=torch.float64)
    model = SpectralTorus(2, rank=1, width=2, heads=1, kernel="linear").double()
    rows.append(measure_rank("linear_spectral_torus", model, state, 2 * 1 * 2 + 1 * (2**2 + 2)))
    state = torch.randn(16, 4, dtype=torch.float64)
    model = PairedTokenRotation(4, level=3, initial_angle=math.pi / 2).double()
    with torch.no_grad():
        model.base_angle.fill_(math.atanh(0.5))
    transfer = receiver_derivative(model, state)
    torch.testing.assert_close(transfer, -torch.eye(32, dtype=torch.float64), rtol=0, atol=1e-13)
    target = torch.cat((-state[8:], state[:8]), dim=-2)
    torch.testing.assert_close(model(state)[0], target, rtol=0, atol=1e-13)
    rows.append(measure_rank("paired_quarter_turn", model, state, 32))
    return rows


def rotation_audit():
    rows = []
    for kernel in ("linear", "softmax"):
        for label, tokens in (("tall", 8), ("odd", 5), ("zero", 6), ("large", 6)):
            model = PairedTokenRotation(4, width=3, level=1, initial_angle=0.4, kernel=kernel).double()
            with torch.no_grad():
                model.output.weight.normal_(std=0.6)
                model.output.bias.normal_(std=0.4)
                model.base_angle[1] *= -0.8
            x = torch.randn(tokens, 4, dtype=torch.float64)
            if label == "zero":
                x[:2].zero_()
            if label == "large":
                x[:, :2] *= 1e70
            y = torch.randn_like(x)
            result = examine(model, x, y)
            keys = ("inverse_forward_relative", "forward_inverse_independent_relative",
                    "forward_logdet_error", "inverse_logdet_error", "inverse_jacobian_product_error")
            assert max(result[key] for key in keys) < 2e-12
            if label == "tall":
                result["finite_differences"] = directional_check(model, x)
                assert max(result["finite_differences"].values()) < 2e-8
            rows.append({"kernel": kernel, "case": label, "tokens": tokens, "result": result})
    return rows


def main():
    torch.manual_seed(95711)
    torch.set_num_threads(2)
    ranks = dimension_limits()
    rotations = rotation_audit()
    report = {"restricted_cross_block_ranks": ranks, "rotation_audit": rotations}
    (ROOT / "shared_summary_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                   encoding="utf-8")
    print({"ranks": [(row["model"], row["observed_rank"], row["upper_bound"]) for row in ranks],
           "max_rotation_logdet_error": max(row["result"]["forward_logdet_error"] for row in rotations)})


if __name__ == "__main__":
    main()
