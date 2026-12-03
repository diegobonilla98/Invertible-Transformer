import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from experiments import zebrafish_motion_capacity as capacity
from experiments import zebrafish_motion_fit as fit
from research.independent_audit.implementation.trained_routing import load_model
from src.architectures.spline_transport import rational_quadratic_spline, spline_derivatives, spline_knots
from src.baselines.temporal_bivariate import TemporalBivariateCoupling
from src.candidates.attention_kernel import bounded_attention


OUTPUT = Path(__file__).with_name("numerical_checks.json")
DTYPE = torch.float64
SEED = 4511


def direct_attention(query, key, value):
    gram = (1 + query / 2) @ (1 + key / 2).mT
    return (gram / gram.sum(-1, keepdim=True)) @ value


def rectangular_attention():
    rows = []
    for query_count, key_count in [(3, 2), (2, 3), (2, 2), (1, 7)]:
        query = torch.rand(2, query_count, 4, dtype=DTYPE, requires_grad=True)
        key = torch.rand(2, key_count, 4, dtype=DTYPE, requires_grad=True)
        values = torch.randn(2, key_count, 3, dtype=DTYPE, requires_grad=True)
        original = direct_attention(query, key, values)
        current = bounded_attention(query, key, values, "linear")
        probe = torch.randn_like(original)
        actual = torch.autograd.grad((current * probe).sum(), (query, key, values))
        expected = torch.autograd.grad((original * probe).sum(), (query, key, values))
        error = float((original - current).abs().max().detach())
        grad_error = max(float((a - b).abs().max()) for a, b in zip(actual, expected, strict=True))
        old_context = (1 + key / 2).mT @ (torch.ones_like(values) / query_count)
        old_constant = ((1 + query / 2) @ old_context) / ((1 + query / 2) @ (1 + key / 2).mean(-2, keepdim=True).mT)
        assert error < 1e-14 and grad_error < 1e-13
        rows.append({"query_tokens": query_count, "key_tokens": key_count, "forward_error": error,
                     "gradient_error": grad_error, "historical_output_on_ones": float(old_constant.mean().detach())})
    for parity in [0, 1]:
        current = TemporalBivariateCoupling(width=8, kernel="linear", parity=parity).double()
        with torch.no_grad():
            current.readout.weight.normal_(0, .15)
            current.readout.bias.normal_(0, .15)
        x = torch.randn(5, 2, dtype=DTYPE)
        y, ld = current(x)
        replay, inverse_ld = current.inverse(y)
        assert float((replay - x).detach().abs().max()) < 1e-12
        assert float((ld + inverse_ld).detach().abs()) < 1e-12
    return rows


def scalar_forward(x, xs, ys, derivatives):
    if x <= xs[0] or x >= xs[-1]:
        return x
    idx = np.searchsorted(xs[1:], x, side="right")
    width = xs[idx + 1] - xs[idx]
    height = ys[idx + 1] - ys[idx]
    t = (x - xs[idx]) / width
    scale = height / width
    numerator = scale * t ** 2 + derivatives[idx] * t * (1 - t)
    denominator = scale + (derivatives[idx] + derivatives[idx + 1] - 2 * scale) * t * (1 - t)
    return ys[idx] + height * numerator / denominator


def scalar_inverse(y, xs, ys, derivatives):
    if y <= ys[0] or y >= ys[-1]:
        return y
    lo, hi = xs[0], xs[-1]
    for _ in range(75):
        middle = (lo + hi) / 2
        if scalar_forward(middle, xs, ys, derivatives) < y:
            lo = middle
        else:
            hi = middle
    return (lo + hi) / 2


def spline_stress():
    maxima = {"state_error": 0., "logdet_error": 0., "min_slope": math.inf}
    for _ in range(12):
        xs = spline_knots(torch.randn(1, 8, dtype=DTYPE) * 5, 3.)
        ys = spline_knots(torch.randn(1, 8, dtype=DTYPE) * 5, 3.)
        derivatives = spline_derivatives(torch.randn(1, 7, dtype=DTYPE) * 5)
        tables = [t.flatten().numpy() for t in (xs, ys, derivatives)]
        for direction in (1, -1):
            knots = xs if direction == 1 else ys
            offsets = torch.tensor([-1e-8, -1e-11, 0, 1e-11, 1e-8], dtype=DTYPE)
            x = (knots[..., None] + offsets).flatten(1).requires_grad_()
            delta, analytic = rational_quadratic_spline(x, xs, ys, derivatives, 3., direction, displacement=True)
            actual = x + delta
            slope = torch.autograd.grad(actual.sum(), x)[0]
            reference = scalar_forward if direction == 1 else scalar_inverse
            expected = np.array([reference(item, *tables) for item in x.detach().numpy().ravel()])
            error = float(np.max(np.abs(actual.detach().numpy().ravel() - expected)))
            maxima["state_error"] = max(maxima["state_error"], error)
            maxima["logdet_error"] = max(maxima["logdet_error"], float((slope.log() - analytic.detach()).abs().max()))
            maxima["min_slope"] = min(maxima["min_slope"], float(slope.min()))
    assert maxima["state_error"] < 2e-10 and maxima["logdet_error"] < 2e-8 and maxima["min_slope"] > 0
    return maxima


def objective(action, inputs, weights):
    mapped, ld = action(inputs)
    return torch.sum(mapped * weights) + .27 * ld


def trained_checks(layer):
    report = {}
    for name in ("forward", "inverse"):
        action = layer if name == "forward" else layer.inverse
        undo = layer.inverse if name == "forward" else layer
        x = (.35 * torch.randn(8, 2, dtype=DTYPE)).requires_grad_()
        weights = torch.randn_like(x)
        y, ld = action(x)
        replay, ild = undo(y)
        jacobian = torch.autograd.functional.jacobian(lambda v: action(v)[0], x, vectorize=True).reshape(16, 16)
        sign, truth = torch.linalg.slogdet(jacobian)
        assert sign > 0
        score = objective(action, x, weights)
        named = list(layer.named_parameters())
        input_grad, *parameter_grad = torch.autograd.grad(score, (x, *[parameter for _, parameter in named]))
        eps = 2e-6
        tangent = torch.randn_like(x)
        tangent /= tangent.norm()
        with torch.no_grad():
            finite = (objective(action, x + eps * tangent, weights) - objective(action, x - eps * tangent, weights)) / (2 * eps)
            param_errors = {}
            for (pname, parameter), grad in zip(named, parameter_grad, strict=True):
                initial = parameter.clone()
                direction = torch.randn_like(parameter)
                direction /= direction.norm()
                parameter.copy_(initial + eps * direction)
                upper = objective(action, x, weights)
                parameter.copy_(initial - eps * direction)
                lower = objective(action, x, weights)
                parameter.copy_(initial)
                param_errors[pname] = float(((upper - lower) / (2 * eps) - (grad * direction).sum()).abs())
        item = {"state_composition": float((replay - x).abs().max().detach()), "logdet_closure": float((ild + ld).abs().detach()),
                "full_ambient_logdet_error": float((ld - truth).abs().detach()),
                "input_gradient_direction_error": float((finite - (tangent * input_grad).sum()).abs()),
                "parameter_gradient_direction_errors": param_errors, "jacobian_condition": float(torch.linalg.cond(jacobian))}
        assert max(item[key] for key in ["state_composition", "logdet_closure", "full_ambient_logdet_error"]) < 1e-10
        assert max(item["input_gradient_direction_error"], max(param_errors.values())) < 1e-6
        report[name] = item
    return report


def find_compression(layer):
    x = (.35 * torch.randn(8, 2, dtype=DTYPE)).requires_grad_()
    tangent = torch.randn_like(x).requires_grad_()
    optimizer = torch.optim.Adam([x, tangent], lr=.015)
    best_ratio = -math.inf
    ratios = []
    for _ in range(40):
        optimizer.zero_grad()
        unit = tangent / tangent.norm()
        _, response = torch.autograd.functional.jvp(lambda v: layer.inverse(v)[0], x, unit, create_graph=True)
        ratio = response.norm()
        ratios.append(float(ratio.detach()))
        if ratios[-1] > best_ratio:
            best_ratio = ratios[-1]
            best_state = x.detach().clone()
        (-ratio).backward(inputs=(x, tangent))
        optimizer.step()
        with torch.no_grad():
            x.clamp_(-2, 2)
    jacobian = torch.autograd.functional.jacobian(lambda z: layer.inverse(z)[0], best_state, vectorize=True).reshape(16, 16)
    singulars = torch.linalg.svdvals(jacobian)
    return {"start_directional_gain": ratios[0], "peak_directional_gain": best_ratio,
            "at_best_singular_range": [float(singulars[-1]), float(singulars[0])],
            "steps": len(ratios), "state": best_state.tolist()}


def compose(action, state, repetitions):
    determinant = torch.zeros(state.shape[:-2], dtype=torch.float64)
    for _ in range(repetitions):
        state, increment = action(state)
        determinant += increment.double()
    return state, determinant


@torch.no_grad()
def deep_precision(correction):
    result = []
    probes = [torch.randn(16, 16, 2, dtype=DTYPE) * scale for scale in (.35, 1.)]
    for repeats in (1, 4, 16):
        for label, inputs in zip(("forward", "inverse"), probes, strict=True):
            action, undo = (correction, correction.inverse) if label == "forward" else (correction.inverse, correction)
            for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
                initial = inputs.to(dtype)
                expected, expected_ld = compose(action, initial.double(), repeats)
                mapped, ld = compose(action, initial, repeats)
                recovered, ild = compose(undo, mapped, repeats)
                result.append({"spans": 2 * repeats, "direction": label, "input_dtype": str(dtype),
                               "relative_roundtrip": float((recovered.double() - initial.double()).norm() / initial.double().norm()),
                               "relative_state_vs_double": float((mapped.double() - expected).norm() / expected.norm()),
                               "max_logdet_error_vs_double": float((ld - expected_ld).abs().max()),
                               "max_logdet_closure": float((ld + ild).abs().max())})
    return result


def main():
    torch.manual_seed(370361)
    torch.set_num_threads(2)
    bundle = fit.read_bundle()
    correction = load_model(SEED, bundle)[0].correction
    phase = correction.layers[0].transport
    temporal = capacity.build("pre_temporal", SEED, bundle)[0].correction
    checkpoint = capacity.ROOT / f"updates_pre_temporal_{SEED}.pt"
    temporal.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with sdpa_kernel(SDPBackend.MATH):
        result = {"torch": str(torch.__version__), "rectangular_linear_attention": rectangular_attention(),
                  "spline_boundary_bisection_reference": spline_stress(), "trained_relative_layer": trained_checks(phase),
                  "trained_temporal_layer": trained_checks(temporal.transport.layers[0]),
                  "adversarial_inverse_directional_gain": find_compression(phase),
                  "repeat_trained_two_span_correction": deep_precision(correction)}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
