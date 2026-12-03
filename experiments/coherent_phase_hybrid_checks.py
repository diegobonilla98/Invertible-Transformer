import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import i0e, ive
from torch.func import jacrev

from src.candidates.coherent_phase_hybrid import CoherentHybridPhaseWindowTransport, hybrid_detail_transport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_phase_hybrid_checks.json"


def chart(states):
    a, b = states.unflatten(-2, (states.shape[-2] // 2, 2)).unbind(-2)
    return (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)


def physical(mean, detail):
    return torch.stack((mean + detail, mean - detail), dim=-2).flatten(-3, -2) / math.sqrt(2)


def configured(model):
    model = model.double()
    generator = torch.Generator(device="cpu").manual_seed(519304)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.54 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        recipe = [.78, .51, -.51, .49, .62, -.55]
        model.local.bias.copy_(torch.tensor(recipe[:len(model.local.bias)], dtype=DTYPE))
    return model


def direct_detail(value, strength, center, contrast, angle, direction, mode):
    def radial(vector):
        energy = vector.abs().square() / 2
        if direction == -1:
            linear = 1 + strength - energy
            root = (linear.square() + 4 * energy).sqrt()
            energy = torch.where(linear >= 0, 2 * energy / (root + linear), .5 * (root - linear))
        return vector * (1 + strength / (1 + energy)).pow(direction * .5)

    def angular(vector):
        product = direction * center * vector.conj() / (1 + vector.abs().square())
        return vector * torch.exp(2j * (1 + product).angle())

    def antipodal(vector):
        if mode == "circular":
            b = contrast * torch.exp(2j * angle)
            product = direction * b * vector.conj().square() / (1 + vector.abs().square()).pow(1.5)
            return vector * torch.exp(1j * (1 + product).angle())
        rotated = vector * torch.exp(1j * angle / (1 + vector.abs().square()).sqrt())
        components = torch.stack((rotated.real, rotated.imag))
        component_strengths = torch.stack((contrast, -contrast))
        e = .5 * components.square()
        if direction == -1:
            linear = 1 + component_strengths - e
            root = (linear.square() + 4 * e).sqrt()
            e = torch.where(linear >= 0, 2 * e / (root + linear), .5 * (root - linear))
        moved = components * (1 + component_strengths / (1 + e)).pow(direction * .5)
        vector = torch.complex(*moved)
        return vector * torch.exp(-1j * angle / (1 + vector.abs().square()).sqrt())

    vector = torch.complex(*value)
    if direction == 1:
        mapped = angular(antipodal(radial(vector)))
    else:
        mapped = radial(antipodal(angular(vector)))
    return torch.stack((mapped.real, mapped.imag))


def standalone_checks():
    strength = torch.tensor(.64, dtype=DTYPE)
    center = torch.tensor([.63, -.38], dtype=DTYPE)
    contrast = torch.tensor(.41, dtype=DTYPE)
    angle = torch.tensor(.67, dtype=DTYPE)
    points = torch.tensor([[0, 0], [1e-14, -2e-14], [1, 0], [.51, -.62], [-15., 30.]], dtype=DTYPE)
    report = {}
    for mode in ("circular", "radial"):
        errors = []
        for direction in (1, -1):
            def transport(x):
                return hybrid_detail_transport(x, strength, center, contrast, angle, direction, antipodal=mode)

            for point in points:
                moved, ld = transport(point)
                expected = direct_detail(point, strength, torch.complex(*center), contrast, angle, direction, mode)
                jac = jacrev(lambda v: transport(v)[0])(point)
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                errors.append(torch.stack(((moved - expected).abs().max(), (ld - exact_ld).abs())))
        errors = torch.stack(errors).amax(dim=0)
        assert errors.max() < 1e-13
        report[mode] = {"independent_reference_error": float(errors[0]), "standalone_logdet_error": float(errors[1])}
    return report


def ambient_checks():
    generator = torch.Generator(device="cpu").manual_seed(38371)
    point = .77 * torch.randn((8, 2), dtype=DTYPE, generator=generator)
    means = torch.tensor([[0, 0], [math.sqrt(.01), 0], [math.sqrt(.04), 0], [math.sqrt(8), 0]], dtype=DTYPE)
    details = torch.tensor([[.78, -.21], [0, 0], [1.32, .85], [.62, -.93]], dtype=DTYPE)
    edge = physical(means, details)
    reports = {}
    for mode in ("circular", "radial"):
        for independent in (False, True):
            model = configured(CoherentHybridPhaseWindowTransport(antipodal=mode, independent_axes=independent))
            rows = []
            for original in (point, edge):
                for direction in (1, -1):
                    apply, reverse = (model, model.inverse) if direction == 1 else (model.inverse, model)
                    initial = original if direction == 1 else original.flip(0)
                    result, ld = apply(initial)
                    restored, inverse_ld = reverse(result)
                    jac = jacrev(lambda v: apply(v.reshape_as(point))[0].flatten())(initial.flatten())
                    dual = jacrev(lambda v: reverse(v.reshape_as(point))[0].flatten())(result.flatten())
                    sign, exact = torch.linalg.slogdet(jac)
                    assert sign == 1
                    rows.append(torch.stack(((initial - restored).abs().max(), (ld + inverse_ld).abs(),
                                             (ld - exact).abs(),
                                             (dual @ jac - torch.eye(point.numel(), dtype=DTYPE)).abs().max())))
            errors = torch.stack(rows).amax(dim=0).detach()
            assert errors.max() < 5e-14
            names = ("closure", "logdet_closure", "full_ad_error", "jacobian_product")
            reports[f"{mode},independent={independent}"] = {name: float(error) for name, error in zip(names, errors)}
            reports[f"{mode},independent={independent}"]["trainable_scalars"] = sum(
                parameter.numel() for parameter in model.parameters())
    return reports


def circular_density():
    angles = 2 * math.pi * torch.arange(4096, dtype=DTYPE) / 4096
    r = 1.53
    points = r * torch.stack((angles.cos(), angles.sin()), dim=-1)
    contrast, axis = torch.tensor(.43, dtype=DTYPE), torch.tensor(.37, dtype=DTYPE)
    b = contrast * r**2 / (1 + r**2)**1.5 * torch.exp(2j * axis)
    result = {}
    for center in (torch.tensor([.74, -.51], dtype=DTYPE), torch.zeros(2, dtype=DTYPE)):
        c = torch.complex(*center) * r / (1 + r**2)
        mapped, ld = hybrid_detail_transport(points, axis * 0, center, contrast, axis, 1)
        direction = torch.complex(*mapped.unbind(dim=-1)) / r
        roots = torch.stack((b.sqrt(), -b.sqrt()))
        centers = (roots + c) / (1 + c.conj() * roots)
        mixture_density = ((1 - centers.abs().square()) / (
            1 - centers.conj() * direction[..., None]).abs().square()).mean(dim=-1)
        density_error = (mixture_density.log() + ld).abs().max()
        expected = [centers.pow(order).mean() for order in range(1, 5)]
        actual = [direction.pow(order).mean() for order in range(1, 5)]
        moment_error = max((x - y).abs() for x, y in zip(expected, actual))
        gap = actual[1] - actual[0].square()
        exact_gap = (1 - c.abs().square()).square() * b / (1 - c.conj().square() * b).square()
        assert max(density_error, moment_error, (gap - exact_gap).abs()) < 2e-14
        assert gap.abs() > .1
        label = "no_dipole" if center.eq(0).all() else "with_dipole"
        result[label] = {"mixture_log_density_discrepancy": float(density_error), "moment_discrepancy": float(moment_error),
                         "first_moment_norm": float(actual[0].abs()), "moment_gap_norm": float(gap.abs())}
    return result


def elliptical_conditional_gain():
    amplitude = .40
    orders = np.arange(1, 41)

    def integrate(e):
        k = .75 * e
        density = math.exp(-.5 * e) * i0e(k)
        concentration = k * (ive(1, k) / i0e(k) - 1) - math.log(i0e(k))
        b = amplitude * 2 * e / (1 + 2 * e)**1.5
        cross = math.log1p(-b * b) + 2 * np.sum(b**orders / orders * ive(orders, k) / i0e(k))
        return density, concentration, cross

    best_old_penalty, old_error = quad(lambda x: integrate(x)[0] * integrate(x)[1], 0, np.inf, epsabs=1e-12)
    cross, cross_error = quad(lambda x: integrate(x)[0] * integrate(x)[2], 0, np.inf, epsabs=1e-12)
    assert cross > .05 and best_old_penalty > cross
    return {"pre_guard_even_center": amplitude, "previous_best_conditional_kl": best_old_penalty,
            "admissible_hybrid_conditional_kl": best_old_penalty - cross,
            "conditional_gain_nats_per_detail": cross, "quadrature_error_estimate": old_error + cross_error}


def identifiability_and_legacy():
    generator = torch.Generator(device="cpu").manual_seed(39262)
    sample = torch.randn((3, 7, 2), dtype=DTYPE, generator=generator)
    ordinary = configured(CoherentPhaseWindowTransport())
    hybrid = configured(CoherentHybridPhaseWindowTransport(anisotropy_limit=0.))
    with torch.no_grad():
        hybrid.load_state_dict(ordinary.state_dict())
        for method in ("forward", "inverse"):
            first = getattr(ordinary, method)(sample)
            second = getattr(hybrid, method)(sample)
            assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    strengths = torch.tensor([.24, .38, .43, .52, .43], dtype=DTYPE)
    point = torch.tensor([.63, -.82], dtype=DTYPE)
    reports = {}
    for mode in ("circular", "radial"):
        for direction in (1, -1):
            def evaluation(p):
                y, ld = hybrid_detail_transport(point, p[0], p[1:3], p[3], p[4], direction, antipodal=mode)
                return torch.cat((y, ld[None]))

            jac = jacrev(evaluation)(strengths)
            step = 1e-5 * torch.eye(5, dtype=DTYPE)
            finite = torch.stack([(evaluation(strengths + d) - evaluation(strengths - d)) / 2e-5 for d in step], dim=-1)
            error = (jac - finite).abs().max()
            assert error < 1e-8 and jac.norm(dim=0).min() > .01
            reports[f"{mode},{direction}"] = float(error)
    return {"legacy_exact_state_and_logdet": True, "finite_difference_parameter_error": reports}


def main():
    torch.set_num_threads(1)
    report = {"standalone": standalone_checks(), "ambient": ambient_checks(), "circle_density": circular_density(),
              "elliptical_conditional_quadrature": elliptical_conditional_gain(), "legacy_and_parameters": identifiability_and_legacy()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
