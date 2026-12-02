import bisect
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import torch

from experiments.compact_pair_radial_checks import cartesian, maximum_error, uniform_state
from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement
from src.candidates.radial_phase_transport import RadialPhaseTransport
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "radial_phase_transport_checks.json"


def build(features, phase_mode, contextual=True, **configuration):
    model = RadialPhaseTransport(features, phase_mode=phase_mode, initial_phase=0.5, **configuration).double()
    with torch.no_grad():
        if contextual:
            model.project.weight.normal_(std=0.9)
            model.project.bias.normal_(std=0.3)
            model.readout.weight.normal_(std=1.1)
            model.base_table.normal_(std=0.8)
        else:
            model.base_table.copy_(torch.tensor([1.2, 0.0, -1.2], dtype=torch.float64).expand_as(model.base_table))
    return model


@torch.no_grad()
def audited_case(model, x, independent_y):
    y, ld = model(x)
    inverse_x, ild = model.inverse(y)
    independent_x, independent_ild = model.inverse(independent_y)
    recovered_y, independent_ld = model(independent_x)
    jf = jacobian(model, x)
    ji = jacobian(model.inverse, y)
    independent_ji = jacobian(model.inverse, independent_y)
    sign, full = torch.linalg.slogdet(jf)
    inverse_sign, inverse_full = torch.linalg.slogdet(ji)
    independent_sign, independent_full = torch.linalg.slogdet(independent_ji)
    spectrum = torch.linalg.svdvals(jf)
    assert sign == inverse_sign == independent_sign == 1
    _, active = model.pair_guards(x)
    x_pairs, y_pairs = (model._layout(state)[1] for state in (x, y))
    assert torch.equal(x_pairs.masked_select(~active.unsqueeze(-2)), y_pairs.masked_select(~active.unsqueeze(-2)))
    output = {"forward_inverse_max": maximum_error(recovered_y, independent_y),
              "inverse_forward_max": maximum_error(inverse_x, x), "forward_logdet_error": float((ld - full).abs()),
              "inverse_logdet_error": float((ild - inverse_full).abs()),
              "independent_inverse_logdet_error": float((independent_ild - independent_full).abs()),
              "logdet_closure": max(float((ld + ild).abs()), float((independent_ld + independent_ild).abs())),
              "inverse_jacobian_product_max": maximum_error(ji @ jf, torch.eye(x.numel(), dtype=x.dtype))}
    assert max(output.values()) < 4e-12
    output.update(sigma_min=float(spectrum[-1]), sigma_max=float(spectrum[0]), active=int(active.sum()))
    return output


def ambient_checks(mode):
    model = build(5, mode, positional=True, shift=-1, readout_scale=2.0)
    untouched = torch.randn(1, 5, dtype=torch.float64)
    x = torch.cat((uniform_state(3, 5), untouched)).roll(-1, dims=-2)
    y = torch.cat((uniform_state(3, 5), -untouched)).roll(-1, dims=-2)
    report = {"odd_shift": audited_case(model, x, y)}
    for label, direction, sample in (("forward", 1, x), ("inverse", -1, y)):
        discrepancy = directional_check(model, sample, direction)
        assert max(discrepancy.values()) < 2e-6
        report["odd_shift"][label + "_derivatives"] = discrepancy
    bounds = build(6, mode, mean_query=True, attention_kind="positive")
    radii = torch.tensor([[0.0, 0.125, 0.25, 3.0, 4.0, 1.12], [0.19, 3.54, 2.45, 0.81, 0.0, 0.0]],
                         dtype=torch.float64)
    theta = torch.tensor([[math.pi] * 6, [0.42, 0.38, 0.71, 0.86, 0.0, 0.0]], dtype=torch.float64)
    edge = cartesian(radii, theta)
    edge[2, -2], edge[3, -2] = 1e200, -1e200
    edge[2, -1], edge[3, -1] = -1e-230, 1e-230
    report["origin_cutoffs_and_extremes"] = audited_case(bounds, edge, edge.flip(-2))
    return report


def manual_spline(r, table, a, b, delta, direction):
    values = [math.tanh(value) for value in table]
    center = sum(values) / len(values)
    slopes = [1.0, *(1 + 0.5 * delta * (v - center) for v in values), 1.0]
    bins = len(slopes) - 1
    width = (b - a) / bins
    output_knots = [a]
    for left, right in zip(slopes[:-1], slopes[1:]):
        output_knots.append(output_knots[-1] + width * (left + right) / 2)
    if r <= a or r >= b:
        return r, 0.0
    if direction == 1:
        index = min(int((r - a) / width), bins - 1)
        tau = (r - a - width * index) / width
    else:
        index = bisect.bisect_right(output_knots, r) - 1
        height = (r - output_knots[index]) / width
        lower = slopes[index]
        tau = 2 * height / (lower + math.sqrt(lower**2 + 2 * (slopes[index + 1] - lower) * height))
    left = slopes[index]
    change = slopes[index + 1] - left
    value = (output_knots[index] + width * (left * tau + 0.5 * change * tau**2) if direction == 1
             else a + width * (index + tau))
    return value, direction * math.log(left + change * tau)


def scalar_reference(z, model, direction):
    r = abs(z)
    if r <= model.inner[0] or r >= model.inner[1]:
        return z, 0.0
    coefficient = model.phase_limit * math.tanh(float(model.phase.detach()[0]))
    R, log_slope = manual_spline(r, model.base_table.detach()[0].tolist(), *model.inner,
                                 model.max_deviation, direction)
    unit = z / r
    if model.phase_mode == "mobius":
        b_r = coefficient * r / (1 + r)
        b_R = coefficient * R / (1 + R)
        invariant = (unit + b_r) / (1 + b_r * unit)
        result = (invariant - b_R) / (1 - b_R * invariant)
        angle_logdet = math.log((1 - b_r**2) / abs(1 + b_r * unit)**2)
        angle_logdet += math.log((1 - b_R**2) / abs(1 - b_R * invariant)**2)
    else:
        angle = 2 * (math.atan(coefficient * R) - math.atan(coefficient * r))
        result = unit * complex(math.cos(angle), math.sin(angle))
        angle_logdet = 0.0
    return R * result, log_slope + math.log(R / r) + angle_logdet


def scalar_checks(mode):
    model = build(1, mode, contextual=False)
    samples = (0j, complex(-1.6, 0.0), complex(-1.6, 1e-11), complex(-1.6, -1e-11),
               complex(0.0001, 1.6), complex(1.6, -0.0001), 0.3 + 0.05j, 2.91 - 0.2j,
               3.1 - 1j, complex(1e210, -1e210))
    report = {}
    with torch.no_grad():
        for label, transform, direction in (("forward", model, 1), ("inverse", model.inverse, -1)):
            errors, determinants = [], []
            for z in samples:
                state = torch.tensor([[z.real], [z.imag]], dtype=torch.float64)
                expected, expected_logdet = scalar_reference(z, model, direction)
                actual, logdet = transform(state)
                errors.append(abs(complex(*actual.flatten().tolist()) - expected))
                determinants.append(abs(float(logdet) - expected_logdet))
            report[label] = {"max_scalar_map_error": max(errors), "max_scalar_logdet_error": max(determinants)}
            assert max(errors + determinants) < 3e-14
    states = [torch.tensor([[z.real], [z.imag]], dtype=torch.float64) for z in samples[1:6]]
    left_jacobian, right_jacobian = (jacobian(model, x) for x in states[1:3])
    seam_jump = maximum_error(model(states[1])[0], model(states[2])[0])
    jacobian_gap = maximum_error(left_jacobian, right_jacobian)
    assert max(seam_jump, jacobian_gap) < 1e-10
    switched_axis, sign_probe = (0, states[3]) if mode == "mobius" else (1, states[4])
    crossing, logdet = model(sign_probe)
    assert crossing[switched_axis].item() * sign_probe[switched_axis].item() < 0
    assert abs(float(logdet.detach())) > 0.02
    report.update(seam_state_gap=seam_jump, seam_jacobian_gap=jacobian_gap,
                  crossing_coordinate_before=float(sign_probe[switched_axis]),
                  crossing_coordinate_after=float(crossing[switched_axis].detach()),
                  crossing_logdet=float(logdet.detach()))
    return report


def context_and_controls(mode):
    model = build(3, mode, readout_scale=3.0, positional=True, shift=1)
    x = uniform_state(3, 3).roll(1, dims=-2)
    changed = x.clone()
    changed[3, 0], changed[4, 0] = -x[4, 0], x[3, 0]
    outputs = [model(sample)[0] for sample in (x, changed)]
    input_coords = model._phase_coordinates(model._layout(x)[1])
    output_coords = model._phase_coordinates(model._layout(outputs[0])[1])
    signature_error = maximum_error(input_coords[3], output_coords[3])
    assert signature_error < 2e-15
    a = torch.complex(*outputs[0][1:3].unbind(-2))
    b = torch.complex(*outputs[1][1:3].unbind(-2))
    radius_response = maximum_error(a.abs(), b.abs())
    angle_response = maximum_error(a / a.abs(), b / b.abs())
    mean_query = deepcopy(model)
    mean_query.mean_query = True
    query_response = maximum_error(outputs[0], mean_query(x)[0])
    assert min(radius_response, angle_response, query_response) > 1e-7
    initial = RadialPhaseTransport(3, phase_mode=mode, positional=True, shift=1).double()
    initialized, initial_logdet = initial(x)
    assert torch.equal(initialized, x) and initial_logdet == 0
    baseline = CompactPairRadialTransport(3, positional=True, shift=1, readout_scale=3.0).double()
    zero_phase = deepcopy(model)
    with torch.no_grad():
        zero_phase.phase.zero_()
    baseline.load_state_dict({k: v for k, v in zero_phase.state_dict().items() if k != "phase"})
    assert all(torch.equal(a, b) for a, b in zip(baseline(x), zero_phase(x)))
    assert all(torch.equal(a, b) for a, b in zip(baseline.inverse(x), zero_phase.inverse(x)))
    return {"recoverable_signature_error": signature_error, "receiver_radius_response": radius_response,
            "receiver_unit_phase_response": angle_response, "same_weight_mean_query_gap": query_response,
            "exact_zero_phase_control": True, "exact_identity_initialization": True}


@torch.no_grad()
def gaussian_angle_quadrature():
    radii = torch.linspace(1e-6, 8, 513, dtype=torch.float64)
    angles = 2 * math.pi * torch.arange(64, dtype=torch.float64) / 64
    r, theta = torch.meshgrid(radii, angles, indexing="ij")
    rayleigh = radii * (-0.5 * radii.square()).exp()
    x = cartesian(r[..., None, None], theta[..., None, None])
    report = {}
    for mode in ("rotation", "mobius"):
        model = build(1, mode, contextual=False)
        y = model(x)[0]
        u = torch.complex(y[..., 0, 0], y[..., 1, 0])
        radius = u.abs()
        observed = (u / radius).mean(dim=1)
        R = radius.mean(dim=1)
        coefficient = model.phase_limit * model.phase[0].tanh()
        b_r, b_R = (coefficient * q / (1 + q) for q in (radii, R))
        predicted = ((b_r - b_R) / (1 - b_r * b_R) if mode == "mobius" else torch.zeros_like(radii))
        error = maximum_error(observed, predicted)
        moment = torch.trapezoid(observed * rayleigh, radii)
        assert error < 2e-14
        assert moment.real < -0.004 if mode == "mobius" else moment.abs() < 2e-14
        report[mode] = {"conditional_angular_mean_error": error, "gaussian_output_angular_mean": float(moment.real),
                        "gaussian_output_angular_imaginary_mean": float(moment.imag),
                        "gaussian_angular_kl_lower_bound_nats": float(moment.real.square())}
    return report


def backend_dispatch():
    builds = []

    def injected(values, logits, gate, bound, maximum, direction):
        assert gate.shape == (1,)
        builds.append(direction)
        return quadratic_spline_displacement(values, logits, gate, bound, maximum, direction)

    original = build(1, "mobius", spline_builder=injected)
    x = uniform_state(2, 1)
    result = original.inverse(original(x)[0])[0]
    assert maximum_error(result, x) < 1e-12 and builds == [1, -1]
    return builds


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    source = Path(__file__).parents[1] / "src" / "candidates" / "radial_phase_transport.py"
    modes = {mode: {"ambient": ambient_checks(mode), "scalar": scalar_checks(mode),
                    "context": context_and_controls(mode)} for mode in ("mobius", "rotation")}
    audit = {"torch": torch.__version__, "device": "cpu", "threads": 2, "seed": 20261202,
             "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "modes": modes,
             "gaussian_angular_quadrature": gaussian_angle_quadrature(), "injected_spline_dispatch": backend_dispatch()}
    OUTPUT.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
