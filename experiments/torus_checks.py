import json
import math
from pathlib import Path

import torch

from src.candidates.torus import TorusAttention
from src.evaluators.mathematics import directional_check, examine, jacobian, relative_error


def squared_radii(x):
    features = x.shape[-1]
    paired_features = features - (3 if features % 2 else 0)
    squared = x[..., :paired_features].square().reshape(*x.shape[:-1], paired_features // 2, 2).sum(-1)
    if paired_features < features:
        squared = torch.cat((squared, x[..., paired_features:].square().sum(-1, keepdim=True)), dim=-1)
    return squared


def dense_kernel(model, energy):
    conditioning = model._conditioning_features(energy)
    q, k, v = model.project(conditioning).reshape(*energy.shape[:-1], 3, model.heads, model.width).unbind(-3)
    q, k, v = (part.transpose(-2, -3).tanh() for part in (q, k, v))
    if model.kernel == "linear":
        weights = (1 + 0.5 * q) @ (1 + 0.5 * k).mT
        weights = weights / weights.sum(-1, keepdim=True)
    else:
        weights = ((q @ k.mT) / math.sqrt(model.width)).softmax(-1)
    value = (weights @ v).transpose(-2, -3).reshape(*energy.shape[:-1], -1)
    return model.output(value), weights


@torch.no_grad()
def contextuality(model, x):
    y = model(x)[0]
    first = x.clone()
    first[-1] *= 2
    phase = x.clone()
    phase[-1] = -phase[-1]
    energy = squared_radii(x)
    energy = energy / (1 + energy)
    value, weights = dense_kernel(model, energy)
    angles_killed = []
    derivative = jacobian(model, x).reshape(*x.shape, *x.shape)
    for token in range(1, x.shape[-2]):
        v = torch.zeros_like(x[token])
        a, b = x[token, :2].unbind()
        v[:2] = torch.stack((-b, a))
        angles_killed.append(float((derivative[0, :, token, :] @ v).norm()))
    return {
        "first_token_displacement_from_remote_radial_change": float((model(first)[0][0] - y[0]).norm()),
        "first_token_displacement_from_remote_phase_change": float((model(phase)[0][0] - y[0]).norm()),
        "query_specific_weight_row_difference": float((weights[..., 0, :] - weights[..., 1, :]).norm()),
        "dense_kernel_equivalence": relative_error(value, model._attention(energy)),
        "remote_phase_jacobian_max": max(angles_killed),
    }


def precision_stress(model, device, dtype):
    model = model.to(device=device, dtype=torch.float64 if dtype == torch.float64 else torch.float32)
    reports = []
    with torch.no_grad():
        points = torch.randn(4, 17, model.features, device=device, dtype=dtype)
        independent = torch.randn_like(points)
        for magnitude in (0.01, 1, 1000):
            x = points * magnitude
            z = independent * magnitude
            for depth in (1, 8, 24):
                y, w = x, z
                logdet = torch.zeros(4, device=device, dtype=model.project.weight.dtype)
                for _ in range(depth):
                    y, partial = model(y)
                    logdet += partial
                    w, _ = model.inverse(w)
                for _ in range(depth):
                    y, partial = model.inverse(y)
                    logdet += partial
                    w, _ = model(w)
                reports.append({
                    "depth": depth,
                    "scale": magnitude,
                    "inverse_after_forward_relative": relative_error(y.double(), x.double()),
                    "forward_after_independent_inverse_relative": relative_error(w.double(), z.double()),
                    "logdet_closure_max": float(logdet.abs().max()),
                })
    return reports


def main():
    torch.manual_seed(31957)
    torch.set_num_threads(2)
    cases = {}
    with torch.no_grad():
        for kernel in ("softmax", "linear"):
            for features in (2, 3, 5, 6):
                model = TorusAttention(features, heads=3, width=4, kernel=kernel).double()
                x = torch.randn(4, features, dtype=torch.float64)
                y = torch.randn_like(x)
                singular = x.clone()
                singular[0] = 0
                singular[2, :2] = 0
                cases[f"{kernel}_{features}"] = subcases = {}
                for label, point in (("general", x), ("singular", singular), ("origin", torch.zeros_like(x))):
                    result = examine(model, point, y)
                    result["radius_error"] = relative_error(squared_radii(model(point)[0]), squared_radii(point))
                    subcases[label] = result
                    for field in ("radius_error", "forward_logdet_error", "inverse_logdet_error",
                                  "logdet_closure", "inverse_jacobian_product_error", "permutation_error",
                                  "inverse_forward_relative", "forward_inverse_independent_relative"):
                        assert result[field] < 5e-8, (field, result)
                witness = contextuality(model, x)
                assert witness["dense_kernel_equivalence"] < 1e-12
                assert witness["first_token_displacement_from_remote_radial_change"] > 1e-8
                assert witness["query_specific_weight_row_difference"] > 1e-8
                assert witness["first_token_displacement_from_remote_phase_change"] < 1e-14
                assert witness["remote_phase_jacobian_max"] < 1e-14
                subcases["contextuality"] = witness
                with torch.enable_grad():
                    subcases["gradients"] = {
                        "forward": directional_check(model, x),
                        "inverse": directional_check(model, y, -1),
                    }
                assert all(max(check.values()) < 2e-6 for check in subcases["gradients"].values())
    device = "cpu"
    precision = {}
    for kernel in ("softmax", "linear"):
        model = TorusAttention(8, heads=3, width=4, kernel=kernel)
        precision[kernel] = {str(dtype): precision_stress(model, device, dtype)
                             for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16)}
    data = {"seed": 31957, "device": device, "torch": torch.__version__, "cases": cases, "precision": precision}
    path = Path(__file__).parent / "results" / "stage_a_torus.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, len(cases), "configuration checks passed")


if __name__ == "__main__":
    main()
