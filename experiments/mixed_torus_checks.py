import json
import math
from pathlib import Path

import torch
from torch.func import functional_call

from experiments.torus_checks import squared_radii
from src.architectures.hybrid import MixedTorus
from src.evaluators.mathematics import directional_check, examine, jacobian, relative_error


def fixed_scale(model, scale):
    with torch.no_grad():
        scale = torch.as_tensor(scale, dtype=model.mean_log_scale.dtype)
        model.mean_log_scale.copy_(scale.log().atanh().expand_as(model.mean_log_scale))


def rank_witness():
    model = MixedTorus(2, width=3, kernel="linear", positional=False).double()
    fixed_scale(model, 2)
    mixed = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.float64)
    point = model._mix(mixed, -1).detach()
    results = []
    for magnitude in (0.01, 0.03, 0.1, 0.3):
        with torch.no_grad():
            model.mixer.output.weight.zero_()
            model.mixer.output.bias.copy_(torch.tensor([magnitude, 0.0], dtype=torch.float64))
        default = jacobian(model.mixer, point).reshape(2, 2, 2, 2)[0, :, 1, :]
        conjugated = jacobian(model, point).reshape(2, 2, 2, 2)[0, :, 1, :]
        assert float(default.norm()) == 0
        assert float(conjugated.det()) > 0
        results.append({
            "raw_control": magnitude,
            "off_diagonal_rank": int(torch.linalg.matrix_rank(conjugated)),
            "off_diagonal_singular_values": torch.linalg.svdvals(conjugated).tolist(),
            "off_diagonal_det": float(conjugated.det()),
            "det_normalized_by_control_squared": float(conjugated.det() / magnitude**2),
            "predicted_normalized_limit": (9 / 64) * (math.pi / 4)**2,
        })
    return results


def configure_positional_features(model, tokens):
    angle = 2 * math.pi * (torch.arange(tokens, dtype=torch.float64) + 0.5) / tokens
    phase = 0.39
    projected = (angle + phase).sin().sort().values
    thresholds = (projected[:-1] + projected[1:]) / 2
    steepness = 16
    mixer = model.mixer
    with torch.no_grad():
        weight = mixer.project.weight.reshape(3, mixer.heads, mixer.width, -1)
        bias = mixer.project.bias.reshape(3, mixer.heads, mixer.width)
        weight.zero_()
        bias.zero_()
        bias[:, 0, 0] = 1
        weight[:, 0, 1:tokens, 1] = steepness * math.cos(phase)
        weight[:, 0, 1:tokens, 2] = steepness * math.sin(phase)
        bias[:, 0, 1:tokens] = -steepness * thresholds
        mixer.output.weight.zero_()
        mixer.output.bias.zero_()


def controllability_witness(kernel, tokens):
    models = [MixedTorus(2, width=tokens, kernel=kernel, positional=True).double() for _ in range(3)]
    for model, scale in zip(models, (1, 0.7, 1.5)):
        fixed_scale(model, scale)
        configure_positional_features(model, tokens)
    q = 1 + torch.arange(tokens, dtype=torch.float64) / tokens
    p = torch.arange(1, tokens + 1, dtype=torch.float64)
    p[-1] = -p[:-1].sum()
    point = torch.stack((q, p), dim=-1)
    controls = torch.zeros(3, tokens, dtype=torch.float64)

    def transform(control):
        out = point
        for model, row in zip(models, control):
            first = torch.cat((row, torch.zeros_like(row)))
            weight = torch.stack((first, torch.zeros_like(first)))
            out, _ = functional_call(model, {"mixer.output.weight": weight}, (out,))
        return out

    matrix = torch.autograd.functional.jacobian(transform, controls).reshape(2 * tokens, 3 * tokens)
    rank = int(torch.linalg.matrix_rank(matrix))
    assert rank == 2 * tokens, (kernel, tokens, torch.linalg.svdvals(matrix))
    return {"rank": rank, "singular_values": torch.linalg.svdvals(matrix).tolist()}


def invariant_witness(model, x, scale):
    fixed_scale(model, scale)
    with torch.no_grad():
        out, _ = model(x)
        warped_radii = squared_radii(model._mix(out, 1))
        input_radii = squared_radii(model._mix(x, 1))
        theta = torch.as_tensor(scale, dtype=x.dtype)
        weighted_before = (theta * (x[0].square() - x[1].square())).sum()
        weighted_after = (theta * (out[0].square() - out[1].square())).sum()
    return {
        "mixed_radii_relative": relative_error(warped_radii, input_radii),
        "weighted_original_radii_difference_abs_error": float((weighted_before - weighted_after).abs()),
        "ordinary_original_radii_difference_change": float(
            ((x[0].square() - x[1].square()) - (out[0].square() - out[1].square())).sum().abs()),
    }


def main():
    torch.manual_seed(8505)
    torch.set_num_threads(2)
    cases = {}
    for features, tokens in ((2, 2), (3, 5), (6, 4)):
        model = MixedTorus(features, width=4).double()
        state = torch.randn(tokens, features, dtype=torch.float64)
        y = torch.randn_like(state)
        result = examine(model, state, y)
        result["input_parameter_gradient"] = directional_check(model, state)
        result["inverse_parameter_gradient"] = directional_check(model, y, -1)
        result["fixed_mixed_radii_relative"] = relative_error(
            squared_radii(model._mix(model(state)[0], 1)), squared_radii(model._mix(state, 1))
        )
        for check in ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "fixed_mixed_radii_relative",
                      "inverse_jacobian_product_error"):
            assert result[check] < 1e-8, (features, tokens, check, result[check])
        cases[f"{tokens}x{features}"] = result
    model = MixedTorus(2, width=3, positional=True).double()
    point = torch.tensor([[0.0, 0.6], [1.4, -0.75]], dtype=torch.float64)
    with torch.no_grad():
        model.mixer.output.bias.fill_(0.85)
    invariants = {name: invariant_witness(model, point, scale)
                  for name, scale in (("isotropic", [2, 2]), ("anisotropic", [2, 0.7]))}
    assert invariants["isotropic"]["ordinary_original_radii_difference_change"] < 1e-13
    assert invariants["anisotropic"]["weighted_original_radii_difference_abs_error"] < 1e-13
    assert invariants["anisotropic"]["ordinary_original_radii_difference_change"] > 1e-5
    controllability = {kernel: {tokens: controllability_witness(kernel, tokens) for tokens in (3, 5, 7)}
                       for kernel in ("softmax", "linear")}
    data = {"seed": 8505, "cases": cases, "rank_witness": rank_witness(),
            "invariants": invariants, "controllability": controllability}
    path = Path(__file__).parent / "results" / "stage_a_mixed_torus.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "mixed torus checks passed")


if __name__ == "__main__":
    main()
