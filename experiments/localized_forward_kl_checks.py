import json
import math
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from scipy.integrate import quad
from scipy.special import ndtr

from src.candidates.localized_phase_radial import AnnularLocalPhase, AnnularRadialTranslation, AnnularRelativePhase
from src.candidates.periodic_mobius import phase_plane, radius_statistics


ROOT = Path(__file__).parent / "results"
LOWER, UPPER = 0.25, 2.25
PLANES = 4
SHIFT = 0.8
ANGLE = torch.tensor([0.3, -0.21], dtype=torch.float64)


def compact_gate(radii):
    u = (radii - LOWER) / (UPPER - LOWER)
    active = (u > 0) & (u < 1)
    safe = torch.where(active, u, 0.5)
    gate = torch.exp(4 - 1 / (safe * (1 - safe)))
    return torch.where(active, gate, 0.0)


def radial_chart(u):
    return (2 * u - 1) / (u * (1 - u))


def inverse_chart(s):
    size = torch.hypot(s, torch.full_like(s, 2.0))
    inner = (1 + 2 / (size + s.abs())) / (size + 2)
    outer = torch.where(s < 0, inner, 1 - inner)
    central = 0.5 * (1 + s / (2 + size))
    return torch.where(s.abs() <= 8, central, outer)


def shift_chart(s, shift):
    central = s.abs() <= 8
    small = torch.where(central, s, 0.0)
    central_value = torch.asinh(torch.sinh(small) + shift)
    outer = torch.where(central, 9.0, s)
    exp_negative = torch.exp(-outer.abs())
    delta = outer.sign() * shift * exp_negative
    center = (1 - exp_negative**2) / 2
    hypot_before = (1 + exp_negative**2) / 2
    hypot_after = torch.hypot(center + delta, exp_negative)
    increment = torch.log1p(delta * (1 + (2 * center + delta) / (hypot_after + hypot_before)))
    outer_value = outer + outer.sign() * increment
    return torch.where(central, central_value, outer_value)


def log_chart_derivative(u, s):
    log_cosh = torch.logaddexp(s, -s) - math.log(2)
    return log_cosh + torch.log(u**2 + (1 - u)**2) - 2 * torch.log(u) - 2 * torch.log1p(-u)


def gated_radial(state, direction=1, reader=0):
    radii = torch.linalg.vector_norm(state, dim=-1)
    focus = radii[..., 0]
    normalized = (focus - LOWER) / (UPPER - LOWER)
    active = (normalized > 0) & (normalized < 1)
    u = torch.where(active, normalized, 0.5)
    safe_radius = torch.where(active, focus, 1.0)
    harmonic = state[..., 0, reader] / safe_radius
    shift = direction * SHIFT * torch.tanh(0.7 * harmonic) * compact_gate(radii[..., 1:]).prod(dim=-1)
    s = radial_chart(u)
    next_s = shift_chart(s, shift)
    displacement = inverse_chart(next_s) - inverse_chart(s)
    next_u = u + displacement
    ratio = (UPPER - LOWER) * displacement / safe_radius
    changed = state[..., :1, :] * (1 + torch.where(active, ratio, 0.0)[..., None, None])
    logdet = log_chart_derivative(u, s) - log_chart_derivative(next_u, next_s) + torch.log1p(ratio)
    return torch.cat((changed, state[..., 1:, :]), dim=-2), torch.where(active, logdet, 0.0)


def gated_local(state, direction=1):
    radii = torch.linalg.vector_norm(state, dim=-1)
    gate = compact_gate(radii).prod(dim=-1)
    energy, _ = radius_statistics(state[..., 0, 0], state[..., 0, 1])
    reader = torch.tanh(0.4 * energy)
    amplitude = direction * (gate * reader)[..., None] * ANGLE.to(state)
    left, right, logdet = phase_plane(state[..., 0, 0], state[..., 0, 1], amplitude, 1)
    changed = torch.stack((left, right), dim=-1)[..., None, :]
    return torch.cat((changed, state[..., 1:, :]), dim=-2), logdet


def gated_relative(state, direction=1):
    radii = torch.linalg.vector_norm(state, dim=-1)
    gate = compact_gate(radii).prod(dim=-1)
    plane = torch.complex(state[..., 0], state[..., 1])
    unit = plane / torch.where(radii > 0, radii, 1.0)
    left, right = unit[..., 0::2], unit[..., 1::2]
    coefficient = direction * gate**2 * torch.complex(ANGLE[0], ANGLE[1]).to(plane)
    d = coefficient[..., None] * (left.conj() * right)
    denominator = 1 + d
    rotation = denominator / denominator.abs()
    pairs = torch.stack((plane[..., 0::2] * rotation, plane[..., 1::2] * rotation.conj()), dim=-1)
    transformed = torch.view_as_real(pairs.flatten(-2))
    logdet = (torch.log1p(-(d.abs()**2)) - 2 * torch.log(denominator.abs())).sum(dim=-1)
    return transformed, logdet


def composed(state, direction=1):
    maps = (gated_local, gated_relative, gated_radial)
    if direction < 0:
        maps = tuple(reversed(maps))
    result, total = state, state.new_zeros(state.shape[:-2])
    for mapper in maps:
        result, logdet = mapper(result, direction)
        total = total + logdet
    return result, total


def fixture():
    radii = torch.tensor([[1.25, 1.1, 1.4, 1.65], [1.32, 1.55, 1.13, 1.36], [0.1, 0.9, 1.4, 1.5],
                          [1.2, 1.5, 2.4, 1.5], [0, 1.0, 1.1, 1.4], [1e200, 1.2, 1.1, 1.45],
                          [LOWER + 1e-10, 1.15, 1.07, 1.34], [UPPER - 1e-10, 1.24, 1.2, 1.3]],
                         dtype=torch.float64)
    angles = torch.tensor([0.41, -0.72, 1.17, 2.03], dtype=torch.float64)
    return radii[..., None] * torch.stack((angles.cos(), angles.sin()), dim=-1)


def map_checks():
    x = fixture()
    independent_y = torch.roll(x, 1, dims=-1)
    results = {}
    for label, mapper in (("local", gated_local), ("relative", gated_relative), ("radial", gated_radial),
                          ("radial_sine", lambda state, direction=1: gated_radial(state, direction, 1)),
                          ("composition", composed)):
        y, forward_logs = mapper(x)
        preimage, inverse_logs = mapper(independent_y, -1)
        first = mapper(y, -1)[0]
        second = mapper(preimage)[0]
        reconstruction = max(float((first - x).abs().max()), float((second - independent_y).abs().max()))
        forward_jac = torch.autograd.functional.jacobian(lambda source: mapper(source)[0], x[0], vectorize=True)
        inverse_jac = torch.autograd.functional.jacobian(lambda source: mapper(source, -1)[0],
                                                        independent_y[1], vectorize=True)
        forward_det = torch.linalg.slogdet(forward_jac.reshape(8, 8))
        inverse_det = torch.linalg.slogdet(inverse_jac.reshape(8, 8))
        assert forward_det.sign == inverse_det.sign == 1
        det_error = max(float((forward_det.logabsdet - forward_logs[0]).abs()),
                        float((inverse_det.logabsdet - inverse_logs[1]).abs()))
        tails = max(float((y[2:6] - x[2:6]).abs().max()), float(forward_logs[2:6].abs().max()))
        endpoint = max(float((y[6:] - x[6:]).abs().max()), float(forward_logs[6:].abs().max()))
        assert reconstruction < 1e-12
        assert det_error < 1e-11
        assert tails == 0
        assert endpoint < 1e-12
        results[label] = {"both_roundtrip_max_abs": reconstruction, "ambient_logdet_max_abs_error": det_error,
                          "outside_support_max_abs": tails, "near_endpoints_max_abs": endpoint}
    return results


def production_checks():
    local = AnnularLocalPhase(power_reader=True).double()
    relative = AnnularRelativePhase().double()
    radial = AnnularRadialTranslation().double()
    radial_sine = AnnularRadialTranslation(component=1).double()
    modules = (local, relative, radial)
    with torch.no_grad():
        for module in (local, relative):
            module.raw.copy_(ANGLE / (module.limit**2 - ANGLE.square().sum()).sqrt())
        for module in (radial, radial_sine):
            module.raw.fill_(math.atanh(SHIFT / module.limit))

    def production_stack(state, direction=1):
        order = modules if direction == 1 else tuple(reversed(modules))
        total = state.new_zeros(state.shape[:-2])
        for module in order:
            state, logdet = module(state) if direction == 1 else module.inverse(state)
            total = total + logdet
        return state, total

    state = fixture()
    results = {}
    cases = (("local", local, gated_local), ("relative", relative, gated_relative),
             ("radial", radial, gated_radial),
             ("radial_sine", radial_sine, lambda x, direction: gated_radial(x, direction, 1)),
             ("stack", production_stack, composed))
    for label, model, reference in cases:
        forward_map = model
        inverse_map = model.inverse if label != "stack" else lambda x: production_stack(x, -1)
        independent = state.roll(1, dims=-1)
        y, jac = forward_map(state)
        recovered, inverse_logs = inverse_map(independent)
        yf, jf = reference(state, 1)
        yr, jr = reference(independent, -1)
        state_error = max((y - yf).abs().max(), (recovered - yr).abs().max()).detach()
        ld_error = max((jac - jf).abs().max(), (inverse_logs - jr).abs().max()).detach()
        forward_roundtrip = (inverse_map(y)[0] - state).abs().max().detach()
        inverse_roundtrip = (forward_map(recovered)[0] - independent).abs().max().detach()
        jacobian = torch.autograd.functional.jacobian(lambda source: forward_map(source)[0], state[0], vectorize=True)
        inverse_jacobian = torch.autograd.functional.jacobian(lambda source: inverse_map(source)[0], independent[1],
                                                            vectorize=True)
        autograd_error = max((torch.linalg.slogdet(jacobian.reshape(8, 8)).logabsdet - jac[0]).abs(),
                             (torch.linalg.slogdet(inverse_jacobian.reshape(8, 8)).logabsdet - inverse_logs[1]).abs())
        exterior = max((y[2:6] - state[2:6]).abs().max(), jac[2:6].abs().max()).detach()
        assert state_error < 1e-12 and ld_error < 1e-11
        assert max(forward_roundtrip, inverse_roundtrip, autograd_error) < 1e-11
        assert exterior == 0
        results[label] = {"reference_state_max_abs": float(state_error), "reference_logdet_max_abs": float(ld_error),
                          "both_roundtrip_max_abs": float(max(forward_roundtrip, inverse_roundtrip)),
                          "ambient_logdet_autograd_max_abs": float(autograd_error.detach()),
                          "outside_support_max_abs": float(exterior)}
    with torch.no_grad():
        odd = torch.cat((state[:2], state[:2, :1, :]), dim=-2)
        shifted = AnnularRelativePhase(shift=1).double()
        shifted.raw.copy_(relative.raw)
        shift_out, shift_ld = shifted(odd)
        ref_out, ref_ld = relative(odd.roll(-1, dims=-2))
        assert torch.equal(shift_out, ref_out.roll(1, dims=-2)) and torch.equal(shift_ld, ref_ld)
        assert (shifted.inverse(shift_out)[0] - odd).abs().max() < 1e-12
    identity_gradient = {}
    for model in (AnnularLocalPhase().double(), AnnularRelativePhase().double(), AnnularRadialTranslation().double()):
        transformed, ld = model(state[0])
        assert torch.equal(transformed, state[0]) and ld == 0
        gradient = torch.autograd.grad(transformed[0, 0] + ld, model.raw)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
        identity_gradient[model.__class__.__name__] = float(gradient.abs().max())
    return {"controls": results, "odd_shift_relayout_exact": True, "identity_parameter_gradients": identity_gradient}


def bracket(left, right):
    omega, u = left
    eta, v = right
    return omega + eta, u.dot(eta) * v - v.dot(omega) * u


def algebra_checks():
    g, h_i, h_j = sp.symbols("G h_i h_j", positive=True)
    i, j = sp.eye(2).col(0), sp.eye(2).col(1)
    zero = sp.zeros(2, 1)
    local_i, local_j = (i, g * i), (j, g * j)
    edge = (i - j, g**2 * (i - j))
    frequency, value = bracket(bracket(bracket(edge, local_j), local_i), (-i, g * i))
    assert (frequency, value / -4) == (i, g**5 * j)
    a, b = (i, g**5 * j), (j, g**5 * i)
    carrier = bracket(a, bracket(a, local_j))
    assert carrier == (2 * i + j, g**11 * j)
    omega, shear = bracket((-j, g * j), carrier)
    combined_frequency, combined = bracket((omega, shear / 2), b)
    weighted_j = carrier
    for _ in range(3):
        weighted_j = bracket((zero, g**2 * j), weighted_j)
    assert weighted_j[0] == combined_frequency
    restored = bracket((-j, g * j), (combined_frequency, combined + 2 * weighted_j[1]))
    assert restored == (2 * i, g**18 * i)
    frequency, value = bracket((zero, g**2 * h_i * i), carrier)
    frequency, value = bracket((zero, g**2 * h_j * j), (frequency, value / 2))
    assert (frequency, value) == (2 * i + j, g**15 * h_i * h_j * j)
    return {"cancelled_weighted_shear": str(g**5), "weighted_local_second_harmonic": str(restored[1][0]),
            "two_radius_polynomial_example": str(value[1])}


def boundary_checks():
    classes = (AnnularLocalPhase, AnnularRelativePhase, AnnularRadialTranslation)
    boundary_dtypes = (torch.float32, torch.float64, torch.float16, torch.bfloat16)
    for dtype in boundary_dtypes:
        for layer in classes:
            control = layer().to(dtype)
            with torch.no_grad():
                control.raw.fill_(0.3)
            for radius in (0.0, LOWER, UPPER):
                state = torch.tensor([[radius, 0.0], [1.25, 0.0]], dtype=dtype, requires_grad=True)
                for transform in (control, control.inverse):
                    result, logdet = transform(state)
                    jacobian = torch.autograd.functional.jacobian(lambda source: transform(source)[0], state,
                                                                  vectorize=True)
                    assert torch.equal(result, state) and logdet == 0
                    assert torch.equal(jacobian.reshape(4, 4), torch.eye(4, dtype=dtype))
    wide_bounds = ((torch.float32, 1e-37, 1e30), (torch.float64, 1e-200, 1e200))
    for dtype, lower, upper in wide_bounds:
        for layer in classes:
            control = layer(lower=lower, upper=upper).to(dtype)
            with torch.no_grad():
                control.raw.fill_(0.3)
            state = torch.tensor([[1.0, 0.0], [upper / 2, 0.0]], dtype=dtype, requires_grad=True)
            result, logdet = control(state)
            gradient = torch.autograd.grad(result.sum() + logdet, state)[0]
            assert torch.equal(result, state) and logdet == 0 and torch.equal(gradient, torch.ones_like(state))
    disk_cases = ((AnnularLocalPhase, [[-1.25, 0.0], [1.25, 0.0]]),
                  (AnnularRelativePhase, [[1.25, 0.0], [-1.25, 0.0]]))
    disk_errors = {}
    for dtype in (torch.float32, torch.float64):
        errors = []
        for layer, point in disk_cases:
            control = layer(limit=1 - 1e-16).to(dtype)
            with torch.no_grad():
                control.raw.copy_(torch.tensor([1e20, 0.0], dtype=dtype))
            state = torch.tensor(point, dtype=dtype, requires_grad=True)
            result, logdet = control(state)
            reconstructed, inverse_logdet = control.inverse(result)
            gradient = torch.autograd.grad(result.sum() + logdet, state)[0]
            assert torch.equal(reconstructed, state) and torch.isfinite(gradient).all()
            error = (logdet + inverse_logdet).abs().detach()
            assert error < 64 * torch.finfo(dtype).eps
            errors.append(float(error))
        disk_errors[str(dtype)] = max(errors)
    return {"identity_boundary_state_jacobian_and_logdet_dtypes": [str(dtype) for dtype in boundary_dtypes],
            "extreme_bounds_finite_rounded_identity": [[str(dtype), lower, upper] for dtype, lower, upper in wide_bounds],
            "near_singular_disk_cancellation_max_abs": disk_errors}


def normal_logpdf(x, scale):
    return -0.5 * (x / scale)**2 - math.log(scale) - 0.5 * math.log(2 * math.pi)


def patch_kl_checks():
    rows = []
    for radii in (2, 4, 8, 16, 32, 64):
        low, high = 1 / radii, radii

        def patch(x):
            u = min((x - low / 2) / (low / 2), (2 * high - x) / high)
            u = max(0.0, min(1.0, u))
            return u**2 * (3 - 2 * u)

        regions = ((0, low / 2), (low / 2, low), (low, high), (high, 2 * high), (2 * high, np.inf))
        p_mass = sum(quad(lambda x: patch(x) * math.exp(normal_logpdf(x, 1.0)), a, b)[0] for a, b in regions)
        q_mass = sum(quad(lambda x: patch(x) * math.exp(normal_logpdf(x, 1.55)), a, b)[0] for a, b in regions)
        coefficient = p_mass / q_mass

        def relative_entropy(x):
            logq = normal_logpdf(x, 1.55)
            q = math.exp(logq)
            if q == 0.0:
                return 0.0
            weight = patch(x)
            if weight == 0:
                log_model = normal_logpdf(x, 1.0)
            elif weight == 1:
                log_model = math.log(coefficient) + logq
            else:
                log_model = float(np.logaddexp(math.log1p(-weight) + normal_logpdf(x, 1.0),
                                              math.log(weight * coefficient) + logq))
            return q * (logq - log_model)

        kl = 2 * sum(quad(relative_entropy, a, b, epsabs=1e-12)[0] for a, b in regions)
        rows.append({"outer_plateau_radius": radii, "normalization_factor": coefficient, "forward_kl": kl})
    assert all(first["forward_kl"] > second["forward_kl"] for first, second in zip(rows, rows[1:]))
    return rows


def rough_support_checks():
    intervals = ((0.85, 1.15), (1.65, 2.1))
    level = 1 / (2 * sum(high - low for low, high in intervals))
    symmetric = tuple((-high, -low) for low, high in reversed(intervals)) + intervals
    rows = []
    for outer_radius, eta, sigma in ((4, 0.15, 0.1), (8, 0.06, 0.05), (16, 0.025, 0.025), (32, 0.01, 0.0125)):
        inner = 1 / outer_radius

        def patch(x):
            u = min((x - inner / 2) / (inner / 2), (2 * outer_radius - x) / outer_radius)
            u = max(0.0, min(1.0, u))
            return u**2 * (3 - 2 * u)

        def smoother(x):
            variance_factor = 1 - sigma**2
            center = x / variance_factor
            scale = sigma / math.sqrt(variance_factor)
            support = sum(ndtr((high - center) / scale) - ndtr((low - center) / scale) for low, high in symmetric)
            convolved = level * math.exp(x**2 * sigma**2 / (2 * variance_factor)) * support
            convolved /= math.sqrt(variance_factor)
            return eta * math.exp(normal_logpdf(x, 1.0)) + (1 - eta) * convolved

        nodes = sorted({0, inner / 2, inner, outer_radius, 2 * outer_radius, *(edge for pair in intervals for edge in pair)})
        integration_segments = tuple(zip(nodes, nodes[1:]))
        p_mass = sum(quad(lambda x: patch(x) * math.exp(normal_logpdf(x, 1.0)), a, b)[0]
                     for a, b in integration_segments)
        q_mass = sum(quad(lambda x: patch(x) * smoother(x), a, b)[0] for a, b in integration_segments)
        coefficient = p_mass / q_mass

        def patched_density(x):
            return (1 - patch(x)) * math.exp(normal_logpdf(x, 1.0)) + patch(x) * coefficient * smoother(x)

        forward = 2 * sum(quad(lambda x: level * math.log(level / patched_density(x)), a, b)[0] for a, b in intervals)
        model_gap = 2 * quad(patched_density, intervals[0][1], intervals[1][0])[0]
        assert model_gap > 0
        rows.append({"outer_radius": outer_radius, "mollifier_scale": sigma, "floor": eta,
                     "forward_kl": forward, "model_gap_mass": model_gap, "reverse_kl_infinite": True})
    assert all(first["forward_kl"] > second["forward_kl"] for first, second in zip(rows, rows[1:]))
    return rows


def heavy_tail_checks():
    def integrand(x):
        logq = -math.log(math.pi * (1 + x**2))
        return math.exp(logq) * (logq - normal_logpdf(x, 1.0))

    return [{"truncation_radius": radius, "cauchy_to_gaussian_integral_on_interval":
             2 * quad(integrand, 0, radius)[0]} for radius in (4, 16, 64, 256)]


def main():
    torch.set_num_threads(2)
    report = {"torch": str(torch.__version__), "annulus": [LOWER, UPPER], "planes": PLANES,
              "map_checks": map_checks(), "production": production_checks(), "boundaries": boundary_checks(),
              "symbolic": algebra_checks(),
              "forward_kl_cutoff": patch_kl_checks(), "rough_support": rough_support_checks(),
              "heavy_tail": heavy_tail_checks()}
    path = ROOT / "localized_forward_kl_checks.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
