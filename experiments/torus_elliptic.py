import json
import math
from pathlib import Path

import torch

from experiments.torus_checks import contextuality, precision_stress
from src.candidates.torus import TorusAttention
from src.evaluators.mathematics import directional_check, examine


def reference(model, x, sign):
    shapes = [2] * (model.features // 2)
    if model.features % 2:
        shapes[-1] += 1
    blocks = x.split(shapes, dim=-1)
    radii_squared = tuple(block.square().sum(-1, keepdim=True) for block in blocks)
    energy = torch.cat(tuple(radius / (1 + radius) for radius in radii_squared), dim=-1)
    contexts = model._attention(energy).split(shapes, dim=-1)
    outputs = []
    logdet = x.new_zeros(x.shape[:-2])
    for z, r2, context in zip(blocks, radii_squared, contexts):
        direction = model.limit * context / (1 + context.square().sum(-1, keepdim=True)).sqrt()
        b = direction / (1 + r2)
        s = r2 * b.square().sum(-1, keepdim=True)
        d = (b * z).sum(-1, keepdim=True)
        pre = (1 + 2 * d + s)
        z = ((1 - s) * z + 2 * (1 + d) * r2 * b) / pre
        theta = sign * math.pi * context[..., :1].tanh() * r2 / (1 + r2).square()
        first, second = z[..., :1], z[..., 1:2]
        z = torch.cat((first * theta.cos() - second * theta.sin(),
                       first * theta.sin() + second * theta.cos(), z[..., 2:]), dim=-1)
        d = -(b * z).sum(-1, keepdim=True)
        post = (1 + 2 * d + s)
        outputs.append(((1 - s) * z - 2 * (1 + d) * r2 * b) / post)
        logdet += (z.shape[-1] - 1) * (2 * (1 - s).log() - pre.log() - post.log()).sum(dim=(-2, -1))
    return torch.cat(outputs, dim=-1), logdet


@torch.no_grad()
def compare(model, x, sign):
    run = model if sign == 1 else model.inverse
    actual, logdet = run(x)
    expected, expected_logdet = reference(model, x, sign)
    return {
        "output": float((actual - expected).abs().max()),
        "logdet": float((logdet - expected_logdet).abs().max()),
    }


def main():
    torch.manual_seed(8260)
    torch.set_num_threads(2)
    cases = {}
    for kernel in ("softmax", "linear"):
        model = TorusAttention(5, heads=3, width=4, kernel=kernel, elliptic=True).double()
        x = torch.randn(4, 5, dtype=torch.float64)
        independent = torch.randn_like(x)
        singular = x.clone()
        singular[1, 2:] = 0
        singular[2] = 0
        checks = {}
        for label, point in (("general", x), ("singular", singular), ("origin", torch.zeros_like(x))):
            result = examine(model, point, independent)
            output_agreement = {
                "forward": compare(model, point, 1),
                "inverse": compare(model, point, -1),
            }
            assert all(max(v.values()) < 2e-14 for v in output_agreement.values()), output_agreement
            result["reference_agreement"] = output_agreement
            for name in ("inverse_forward_relative", "forward_inverse_independent_relative",
                         "forward_logdet_error", "inverse_logdet_error",
                         "inverse_jacobian_product_error", "logdet_closure"):
                assert result[name] < 1e-8, (name, result)
            checks[label] = result
        witness = contextuality(model, x)
        assert witness["first_token_displacement_from_remote_radial_change"] > 1e-8
        assert witness["first_token_displacement_from_remote_phase_change"] < 1e-14
        assert abs(float(model(x)[1].detach())) > 1e-6
        checks["contextuality"] = witness
        checks["gradients"] = {
            "forward": directional_check(model, x),
            "inverse": directional_check(model, independent, -1),
        }
        assert all(max(check.values()) < 2e-6 for check in checks["gradients"].values())
        cases[kernel] = checks
    torch.manual_seed(72651)
    weights = TorusAttention(8, heads=3, width=4)
    with torch.no_grad():
        weights.output.bias.fill_(0.45)
    state = weights.state_dict()
    precision = {}
    for elliptic in (False, True):
        for kernel in ("softmax", "linear"):
            model = TorusAttention(8, heads=3, width=4, kernel=kernel, elliptic=elliptic)
            model.load_state_dict(state)
            label = f"{kernel}_{'elliptic' if elliptic else 'hyperbolic'}"
            precision[label] = report = {}
            for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
                torch.manual_seed(457)
                report[str(dtype)] = precision_stress(model, "cpu", dtype)
    path = Path(__file__).parent / "results" / "stage_a_torus_elliptic_fused.json"
    data = {"seed": 8260, "depth_weight_seed": 72651, "depth_input_seed": 457, "cases": cases,
            "precision": precision, "device": "cpu", "torch": torch.__version__}
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "elliptic checks passed")


if __name__ == "__main__":
    main()
