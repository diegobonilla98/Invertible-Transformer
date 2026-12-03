import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import i0e, i1e
from torch.func import jacrev

from src.candidates.coherent_phase_anisotropic import CoherentAnisotropicPhaseWindowTransport, anisotropic_detail_transport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_phase_anisotropy_checks.json"


def physical(mean, detail):
    return torch.stack((mean + detail, mean - detail), dim=-2).flatten(-3, -2) / math.sqrt(2)


def chart(states):
    z, w = states.unflatten(-2, (states.shape[-2] // 2, 2)).unbind(-2)
    return (z + w) / math.sqrt(2), (z - w) / math.sqrt(2)


def configured(model, seed):
    model = model.double()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.5 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        model.local.bias.copy_(torch.tensor([.71, .72, -.71, .68], dtype=DTYPE))
    return model


def phase_moments():
    points = 4096
    phase = 2 * math.pi * torch.arange(points, dtype=DTYPE) / points
    radii = torch.tensor([.89, .78, 1.17], dtype=DTYPE)
    angular_grid = torch.stack((phase, 3 * phase + .34, 5 * phase - .43), dim=1)
    details = radii[None, :, None] * torch.stack((angular_grid.cos(), angular_grid.sin()), dim=-1)
    mean = torch.tensor([[.48, .81], [.62, -.59], [-.91, .21]], dtype=DTYPE).expand(points, 3, 2)
    state = physical(mean, details)
    ordinary = [configured(CoherentPhaseWindowTransport(phase_strength=strength, detail_scale=scale), seed)
                for strength, scale, seed in ((1.2, 1., 3896), (.37, .7, 3938), (1.45, 1.6, 10528))]
    repaired = configured(CoherentAnisotropicPhaseWindowTransport(), 3896)
    assert sum(parameter.numel() for parameter in ordinary[0].parameters()) == sum(
        parameter.numel() for parameter in repaired.parameters())
    with torch.no_grad():
        y = state
        rows = {}
        for count, model in enumerate(ordinary, start=1):
            y, _ = model(y)
            output_mean, output_detail = chart(y)
            energy = output_detail.square().sum(dim=-1) / 2
            complex_detail = torch.complex(*output_detail[:, 0].unbind(dim=-1))
            unit = complex_detail / complex_detail.abs()
            one, two, three = (unit.pow(order).mean() for order in (1, 2, 3))
            discrepancy = max(abs(two - one.square()), abs(three - one.pow(3)))
            energy_variation = (energy.amax(dim=0) - energy.amin(dim=0)).max()
            mean_variation = (output_mean.amax(dim=0) - output_mean.amin(dim=0)).max()
            assert max(discrepancy, energy_variation, mean_variation) < 1e-14
            rows[str(count)] = {"m1_magnitude": float(one.abs()), "m2_magnitude": float(two.abs()),
                                "max_moment_identity_error": float(discrepancy),
                                "detail_energy_range": float(energy_variation), "physical_mean_range": float(mean_variation)}
        repaired_mean, repaired_detail = chart(repaired(state)[0])
        repaired_energy = repaired_detail.square().sum(dim=-1) / 2
        restored_energy_variation = (repaired_energy.amax(dim=0) - repaired_energy.amin(dim=0)).max()
        restored_mean_variation = (repaired_mean.amax(dim=0) - repaired_mean.amin(dim=0)).max()
        assert restored_energy_variation > .05 and restored_mean_variation > .05
        return {"ordinary_shared_matching": rows, "anisotropic_detail_energy_range": float(restored_energy_variation),
                "anisotropic_physical_mean_range": float(restored_mean_variation)}


def gaussian_floor():
    alpha, beta = 1.25, .75

    def radial_density(energy):
        return math.exp(-(alpha - beta) * energy) * i0e(beta * energy)

    def angle_kl(energy):
        k = beta * energy
        return k * (i1e(k) / i0e(k) - 1) - math.log(i0e(k))

    integral, quadrature_error = quad(lambda e: radial_density(e) * angle_kl(e), 0, np.inf, epsabs=1e-12)
    mass, _ = quad(radial_density, 0, np.inf, epsabs=1e-12)
    assert abs(mass - 1) < 1e-12 and integral > .1
    angle = 2 * np.pi * np.arange(8192) / 8192
    sigma = np.exp(1j * angle)
    density = np.exp(beta * np.cos(2 * angle) - beta) / i0e(beta)
    scores = {}
    for center in (0, .13j, .37, .43 + .19j, .81):
        density_ratio = (1 - abs(center)**2) / np.abs(1 - np.conjugate(center) * sigma)**2
        cross = np.mean(density * np.log(density_ratio))
        assert cross <= 1e-14
        scores[str(center)] = float(cross)
    return {"variance_eigenvalues": [2., .5], "density_normalization": mass, "expected_angular_kl_nats": integral,
            "quadrature_error_estimate": quadrature_error, "first_angle_moment_at_unit_energy": float(
                abs(np.mean(density * sigma))), "second_angle_moment_at_unit_energy": float(
                np.mean(density * sigma**2).real), "mean_log_poisson_ratio_at_unit_energy": scores}


def independent_detail(values, strengths, angle, direction):
    def twist(vector, sign):
        complex_vector = torch.complex(*vector.unbind(dim=-1))
        rotated = complex_vector * torch.exp(1j * sign * angle / (1 + complex_vector.abs().square()).sqrt())
        return torch.stack((rotated.real, rotated.imag), dim=-1)

    aligned = twist(values, 1)
    energy = aligned.square() / 2
    if direction == -1:
        coefficient = 1 + strengths - energy
        root = (coefficient.square() + 4 * energy).sqrt()
        source = torch.where(coefficient >= 0, 2 * energy / (root + coefficient), (root - coefficient) / 2)
    else:
        source = energy
    return twist(aligned * (1 + strengths / (1 + source)).pow(direction * .5), -1)


def ambient_checks():
    model = configured(CoherentAnisotropicPhaseWindowTransport(), 62801)
    ordinary = CoherentPhaseWindowTransport().double()
    with torch.no_grad():
        for reference, learned in zip(ordinary.parameters(), model.parameters()):
            reference.copy_(learned)
    strengths = torch.tensor([.68, -.42], dtype=DTYPE)
    axis = torch.tensor(.73, dtype=DTYPE)
    maximums = []
    for point in (torch.zeros(2, dtype=DTYPE), torch.tensor([1., 0.], dtype=DTYPE),
                  torch.tensor([.67, -1.02], dtype=DTYPE), torch.tensor([-27., 8.], dtype=DTYPE)):
        for direction in (1, -1):
            mapped, ld = anisotropic_detail_transport(point, strengths, axis, direction)
            expected = independent_detail(point, strengths, axis, direction)
            jacobian = jacrev(lambda v: anisotropic_detail_transport(v, strengths, axis, direction)[0])(point)
            sign, exact_ld = torch.linalg.slogdet(jacobian)
            assert sign == 1
            maximums.append(torch.stack(((mapped - expected).abs().max(), (ld - exact_ld).abs())))
    errors = torch.stack(maximums).amax(dim=0)
    assert errors.max() < 1e-12
    generator = torch.Generator(device="cpu").manual_seed(798011)
    state = .8 * torch.randn((8, 2), dtype=DTYPE, generator=generator)
    ambient = []
    for direction in (1, -1):
        apply, reverse = (model, model.inverse) if direction == 1 else (model.inverse, model)
        point = state if direction == 1 else -.71 * state.flip(0)
        mapped, ld = apply(point)
        recovered, inverse_ld = reverse(mapped)
        jacobian = jacrev(lambda v: apply(v.reshape_as(point))[0].flatten())(point.flatten())
        inverse_jacobian = jacrev(lambda v: reverse(v.reshape_as(point))[0].flatten())(mapped.flatten())
        sign, exact_ld = torch.linalg.slogdet(jacobian)
        assert sign == 1
        ambient.append(torch.stack(((point - recovered).abs().max(), (ld + inverse_ld).abs(), (ld - exact_ld).abs(),
                                    (inverse_jacobian @ jacobian - torch.eye(point.numel(), dtype=DTYPE)).abs().max())))
    ambient_errors = torch.stack(ambient).amax(dim=0)
    assert ambient_errors.max() < 1e-13

    def transverse(layer, values):
        mean = torch.tensor([[.31, .82], [.54, -.37]], dtype=DTYPE)
        detail = torch.stack((values, torch.zeros_like(values)))
        return chart(layer(physical(mean, detail))[0])[1][0]

    with torch.no_grad():
        for layer in (ordinary, model):
            layer.local.weight.zero_()
            layer.remote.weight.zero_()
            layer.local.bias.copy_(torch.tensor([.71, .8, -.8, .68], dtype=DTYPE))
    center = torch.zeros(2, dtype=DTYPE)
    ordinary_slopes = torch.linalg.svdvals(jacrev(lambda v: transverse(ordinary, v))(center))
    anisotropic_slopes = torch.linalg.svdvals(jacrev(lambda v: transverse(model, v))(center))
    assert ordinary_slopes.diff().abs().max() < 1e-14 and anisotropic_slopes.diff().abs().max() > .1, (
        ordinary_slopes.tolist(), anisotropic_slopes.tolist())
    return {"standalone_state_comparison_error": float(errors[0]), "standalone_logdet_error": float(errors[1]),
            "full_state_closure": float(ambient_errors[0].detach()), "full_logdet_closure": float(ambient_errors[1].detach()),
            "full_logdet_error": float(ambient_errors[2].detach()), "full_jacobian_product_error": float(
                ambient_errors[3].detach()), "ordinary_coherent_detail_singular_values": ordinary_slopes.detach().tolist(),
            "anisotropic_coherent_detail_singular_values": anisotropic_slopes.detach().tolist()}


def rotating_axes_tail():
    strengths = torch.tensor([.58, -.35], dtype=DTYPE)
    zero = strengths.new_zeros(())
    rows = []
    for radius in (1., 1e2, 1e4, 1e6):
        point = torch.tensor([0., radius], dtype=DTYPE)

        def guarded(angle):
            return anisotropic_detail_transport(point, strengths, angle, 1)[0]

        def naive(angle):
            source = torch.complex(*point.unbind()) * torch.exp(1j * angle)
            aligned = torch.stack((source.real, source.imag))
            mapped = aligned * (1 + strengths / (1 + aligned.square() / 2)).sqrt()
            result = torch.complex(*mapped.unbind()) * torch.exp(-1j * angle)
            return torch.stack((result.real, result.imag))

        rows.append({"radius": radius, "guarded_axis_derivative": float(jacrev(guarded)(zero).norm()),
                     "naive_axis_derivative": float(jacrev(naive)(zero).norm())})
    assert rows[-1]["guarded_axis_derivative"] < 1 and rows[-1]["naive_axis_derivative"] > 1e5
    return rows


def main():
    torch.set_num_threads(1)
    result = {"phase_moments": phase_moments(), "gaussian_kl_floor": gaussian_floor(),
              "ambient_checks": ambient_checks(), "axis_tail_obstruction": rotating_axes_tail()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
