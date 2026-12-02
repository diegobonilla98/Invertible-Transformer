import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jacrev

from src.candidates.overlap_cycle_phase import OverlapCyclePhase, cycle_stride


OUTPUT = Path(__file__).parent / "results" / "overlap_cycle_phase_checks.json"


def characters(geometry, vertices):
    step = cycle_stride(vertices) if geometry == "far" else 1
    matrix = np.zeros((vertices, 2 * vertices), dtype=np.int64)
    for vertex in range(vertices):
        target = (vertex + step) % vertices
        if geometry == "banked":
            differences = [(vertex, 1, -1), (vertices + vertex, (-1)**vertex, (-1)**vertex)]
        else:
            differences = [(2 * vertex, 1, 1), (2 * vertex + 1, 1, -1)]
        for plane, leading, trailing in differences:
            matrix[vertex, plane] = leading
            matrix[target, plane] = trailing
    return matrix


def reference(x, matrix, center, floor, damping):
    z = x[:matrix.shape[1], 0] + 1j * x[:matrix.shape[1], 1]
    radius = np.abs(z)
    supports = abs(matrix)
    amplitude = center / np.sqrt(1 + damping * (supports @ radius**2))
    amplitude *= np.exp(supports @ np.log(radius / np.sqrt(floor**2 + radius**2)))
    theta = matrix @ np.angle(z)
    offset = np.conj(amplitude) * np.exp(1j * theta)
    delta = -2 * np.angle(1 + offset)
    transported = z * np.exp(0.25j * (matrix.T @ delta))
    output = np.column_stack((transported.real, transported.imag))
    logdet = np.sum(np.log1p(-abs(amplitude)**2) - 2 * np.log(abs(1 + offset)))
    return np.concatenate((output, x[matrix.shape[1]:])), logdet


@torch.no_grad()
def measure(geometry, tokens, scenario, rng):
    model = OverlapCyclePhase(width=3, geometry=geometry).double()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.6, generator=rng)
        model.readout.bias.copy_(torch.tensor([0.6, -0.5], dtype=torch.float64))
    x = torch.randn(tokens, 2, dtype=torch.float64, generator=rng)
    y = torch.randn(tokens, 2, dtype=torch.float64, generator=rng)
    if scenario == "zeros":
        x[::3].zero_()
        y[::2].zero_()
    if scenario == "unequal":
        x *= torch.logspace(-5, 5, tokens, dtype=x.dtype).unsqueeze(-1)
        y *= torch.logspace(5, -5, tokens, dtype=y.dtype).unsqueeze(-1)
    u, logdet = model(x)
    recovered, inverse_logdet = model.inverse(u)
    independent, te = model.inverse(y)
    closed, af = model(independent)
    jacobian = jacrev(lambda state: model(state)[0])(x).reshape(x.numel(), x.numel())
    inverse_jacobian = jacrev(lambda state: model.inverse(state)[0])(u).reshape(x.numel(), x.numel())
    sign, logdet_auto = torch.linalg.slogdet(jacobian)
    assert sign.item() == 1
    singulars = torch.linalg.svdvals(jacobian)
    result = {"geometry": geometry, "tokens": tokens, "scenario": scenario,
              "forward_inverse": float((recovered - x).norm() / (1 + x.norm())),
              "inverse_forward": float((closed - y).norm() / (1 + y.norm())),
              "logdet_closure": max(float(abs(logdet + inverse_logdet)), float(abs(te + af))),
              "logdet_error": float(abs(logdet - logdet_auto)),
              "jacobian_chain_error": float((inverse_jacobian @ jacobian - torch.eye(x.numel())).abs().max()),
              "singular_min": float(singulars[-1]), "singular_max": float(singulars[0])}
    if scenario == "regular":
        vertices = tokens // 2
        matrix = characters(geometry, vertices)
        assert np.array_equal(matrix @ matrix.T, 4 * np.eye(vertices))
        if geometry == "banked":
            signs = (-1.0)**np.arange(vertices)
            canonical = torch.stack((x[vertices:2 * vertices] * torch.from_numpy(np.column_stack((
                np.ones(vertices), signs))), x[:vertices]), dim=-2)
        else:
            canonical = x[:2 * vertices].unflatten(-2, (vertices, 2))
        step = cycle_stride(vertices) if geometry == "far" else 1
        _, descriptor, _ = model._head_state(canonical, step)
        values = model._center(descriptor).detach().numpy()
        ref, expected = reference(x.detach().numpy(), matrix, values[:, 0] + 1j * values[:, 1],
                                  model.floor, model.damping)
        result["dense_reference_error"] = float(np.max(np.abs(ref - u.detach().numpy())))
        result["dense_reference_logdet_error"] = float(abs(expected - float(logdet)))
    for key in ("forward_inverse", "inverse_forward", "logdet_closure", "logdet_error", "jacobian_chain_error",
                "dense_reference_error", "dense_reference_logdet_error"):
        assert result.get(key, 0) <= 3e-11, result
    return result


@torch.no_grad()
def parameter_checks(rng):
    model = OverlapCyclePhase(width=3, geometry="banked").double()
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.6, generator=rng)
    x = torch.randn(10, 2, dtype=torch.float64, generator=rng)
    params = dict(model.named_parameters())
    tangent = {name: torch.randn(parameter.shape, dtype=parameter.dtype, generator=rng)
               for name, parameter in params.items()}

    def objective(parameters):
        output, logdet = functional_call(model, parameters, (x,))
        return output.square().sin().sum() + logdet

    gradients = jacrev(objective)(params)
    exact = sum((gradients[name] * tangent[name]).sum() for name in params)
    epsilon = 1e-4
    shifted = [objective({name: params[name] + scale * epsilon * tangent[name] for name in params})
               for scale in (-2, -1, 1, 2)]
    difference = (shifted[0] - 8 * shifted[1] + 8 * shifted[2] - shifted[3]) / (12 * epsilon)
    error = float(abs(exact - difference))
    assert error <= 2e-8, (error, exact, difference)
    return {"parameter_directional_derivative": float(exact), "finite_difference_error": error}


@torch.no_grad()
def remote_checks(rng):
    model = OverlapCyclePhase(width=4, geometry="banked").double()
    with torch.no_grad():
        model.readout.weight.normal_(0, 1, generator=rng)
        model.readout.bias.copy_(torch.tensor([0.6, -0.5], dtype=torch.float64))
    x = torch.randn(32, 2, dtype=torch.float64, generator=rng)
    probe = 0
    donor = 7
    derivative = jacrev(lambda state: model(state)[0][probe])(x)[:, donor]
    local = OverlapCyclePhase(width=4, geometry="banked", context="local").double()
    local.load_state_dict(model.state_dict())
    derivative_local = jacrev(lambda state: local(state)[0][probe])(x)[:, donor]
    changed = x.clone()
    changed[donor] *= 1.8
    changed_derivative = jacrev(lambda state: model(state)[0][probe])(changed)[:, donor]
    result = {"factored_remote_block_norm": float(derivative.norm()),
              "local_remote_block_norm": float(derivative_local.norm()),
              "change_in_remote_derivative_norm": float((changed_derivative - derivative).norm())}
    assert result["factored_remote_block_norm"] > 1e-7
    assert result["local_remote_block_norm"] == 0
    assert result["change_in_remote_derivative_norm"] > 1e-8
    return result


def precision_checks(rng):
    rows = []
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        model = OverlapCyclePhase(width=8, geometry="banked").to(dtype)
        with torch.no_grad():
            model.readout.weight.copy_(torch.randn(model.readout.weight.shape, generator=rng))
            model.readout.bias.fill_(0.65)
        for length in (32, 512, 2048):
            x = torch.randn(16, length, 2, generator=rng).to(dtype)
            with torch.no_grad():
                y, ld = model(x)
                recovered, ild = model.inverse(y)
            error = float((recovered.double() - x.double()).norm() / x.double().norm())
            logdet_error = float((ld + ild).abs().max() / length)
            assert math.isfinite(error) and error <= 0.005
            assert math.isfinite(logdet_error) and logdet_error <= 0.002
            rows.append({"dtype": str(dtype), "length": length, "relative_error": error,
                         "logdet_error_per_plane": logdet_error})
    return rows


def main():
    torch.manual_seed(2113)
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(2129)
    rows = [measure(geometry, n, scenario, rng) for geometry in ("adjacent", "far", "banked")
            for n in (4, 9, 20, 32) for scenario in ("regular", "zeros", "unequal")]
    results = {"torch": torch.__version__, "numpy": np.__version__, "jacobians": rows,
               "parameter_audit": parameter_checks(rng), "remote_context": remote_checks(rng),
               "precision": precision_checks(rng)}
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(max(row["logdet_error"] for row in rows), max(row["jacobian_chain_error"] for row in rows))
    print(results["parameter_audit"], results["remote_context"])


if __name__ == "__main__":
    main()
