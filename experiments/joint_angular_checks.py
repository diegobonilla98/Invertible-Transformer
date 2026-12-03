import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jacfwd, jacrev

from src.candidates.joint_angular import JointAngularBallTransport, joint_angular_ball


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "joint_angular_checks.json"


def rotation(vector, angle):
    a, b = vector[..., 0], vector[..., 1]
    c, s = angle.cos(), angle.sin()
    return torch.cat(((a * c - b * s)[..., None], (a * s + b * c)[..., None], vector[..., 2:]), dim=-1)


def mass_from_unbounded(vector):
    return 2 / (1 + (1 + 4 * vector.square().sum(dim=-1)).sqrt())


def independent_ball(values, translation, twist, direction):
    input_mass = 1 - values.square().sum(dim=-1)
    embedded = values / input_mass[..., None]
    if direction == -1:
        embedded = rotation(embedded, -twist * input_mass.square())
    shifted = embedded + direction * translation
    mass = mass_from_unbounded(shifted)
    if direction == 1:
        shifted = rotation(shifted, twist * mass.square())
    output = mass[..., None] * shifted
    density_chart = lambda t: (values.shape[-1] + 1) * t.log() - (2 - t).log()
    return output, density_chart(mass) - density_chart(input_mass)


class PhaseFixture(JointAngularBallTransport):
    def _coefficients(self, energy):
        fixed = energy.new_zeros((3, self.features - 1))
        fixed[1, 0] = 2.0
        fixed[0, -1] = 0.9
        return fixed.expand(*energy.shape, *fixed.shape)


class RadiusFixture(JointAngularBallTransport):
    def _coefficients(self, energy):
        fixed = energy.new_zeros((3, self.features - 1))
        fixed[0, 0] = 1
        receiver = (energy[..., 1] - .5)[..., None, None] * fixed
        return torch.stack((receiver, torch.zeros_like(receiver)), dim=-3)


def full_jacobian(layer, fixture, independent):
    moved, reported = layer(fixture)
    restored, reverse = layer.inverse(moved)
    latent, inverse_logdet = layer.inverse(independent)
    reencoded, independent_forward_logdet = layer(latent)
    jacobian = jacrev(lambda x: layer(x)[0])(fixture).reshape(fixture.numel(), fixture.numel())
    back = jacrev(lambda x: layer.inverse(x)[0])(moved).reshape_as(jacobian)
    second = jacrev(lambda x: layer.inverse(x)[0])(independent).reshape_as(jacobian)
    sign, logdet = torch.linalg.slogdet(jacobian)
    opposite_sign, opposite = torch.linalg.slogdet(second)
    errors = {
        "forward_relative_closure": float(((restored - fixture).abs() / (1 + fixture.abs())).max().detach()),
        "independent_inverse_relative_closure": float(((reencoded - independent).abs() /
                                                       (1 + independent.abs())).max().detach()),
        "logdet_closure": float(torch.maximum((reported + reverse).abs(),
                                              (inverse_logdet + independent_forward_logdet).abs()).detach()),
        "forward_logdet_error": float((logdet - reported).abs().detach()),
        "independent_inverse_logdet_error": float((opposite - inverse_logdet).abs().detach()),
        "inverse_jacobian_product_error": float(
            (back @ jacobian - torch.eye(fixture.numel(), dtype=DTYPE)).abs().max().detach()),
    }
    assert sign == opposite_sign == 1 and max(errors.values()) < 2e-13
    return errors | {"jacobian_condition": float(torch.linalg.cond(jacobian).detach())}


def ball_checks(generator):
    results = {}
    for dimensions in (2, 3, 5):
        samples = torch.randn((256, dimensions), generator=generator, dtype=DTYPE)
        samples = samples / samples.norm(dim=-1, keepdim=True)
        samples *= torch.linspace(0, .98, len(samples), dtype=DTYPE)[..., None]
        independent = samples.roll(77, dims=0).flip(-1)
        translation = torch.linspace(-.4, .45, dimensions, dtype=DTYPE)
        twist = .8
        forward, fd = joint_angular_ball(samples, translation, twist, 1)
        backward, bd = joint_angular_ball(forward, translation, twist, -1)
        inv, ld = joint_angular_ball(independent, translation, twist, -1)
        replay, lf = joint_angular_ball(inv, translation, twist, 1)
        f_ref, l_ref = independent_ball(samples, translation, twist, 1)
        i_ref, il_ref = independent_ball(independent, translation, twist, -1)
        record = {"reference_state_max_error": float(torch.maximum((forward - f_ref).abs().max(),
                                                                   (inv - i_ref).abs().max())),
                  "reference_logdet_max_error": float(torch.maximum((fd - l_ref).abs().max(),
                                                                    (ld - il_ref).abs().max())),
                  "sampled_input_roundtrip": float((backward - samples).abs().max()),
                  "independent_output_roundtrip": float((replay - independent).abs().max()),
                  "both_logdet_closures": float(torch.maximum((fd + bd).abs().max(), (ld + lf).abs().max()))}
        assert max(record.values()) < 2e-13
        results[str(dimensions)] = record
    return results


def normalized_density_check():
    nodes, weights = np.polynomial.legendre.leggauss(90)
    radial = torch.from_numpy((0.5 * (1 + nodes))**0.5)
    angular = 2 * math.pi * torch.arange(216, dtype=DTYPE) / 216
    ball = radial[:, None, None] * torch.stack((angular.cos(), angular.sin()), dim=-1)
    shift = torch.tensor([.47, -.29], dtype=DTYPE)
    _, logdet = joint_angular_ball(ball, shift, .83, -1)
    integral = float((logdet.exp().mean(dim=-1) * torch.from_numpy(weights) / 2).sum())
    assert abs(integral - 1) < 2e-10
    return {"normalized_density_integral": integral, "radial_nodes": len(nodes), "angular_nodes": len(angular)}


def cubic_law_witness():
    location = torch.tensor([.58, 0., 0.], dtype=DTYPE)
    twist = .91
    angle = twist * mass_from_unbounded(location).square()
    mode = rotation(location, angle)
    tangent = rotation(torch.tensor([0., 1., 0.], dtype=DTYPE), angle)

    def log_density_on_line(offset):
        observed = mode + offset * tangent
        phase = twist * mass_from_unbounded(observed).square()
        coordinates = rotation(observed, -phase) - location
        mass = mass_from_unbounded(coordinates)
        return (location.numel() + 1) * mass.log() - (2 - mass).log()

    observed = jacfwd(jacfwd(jacfwd(log_density_on_line)))(torch.zeros((), dtype=DTYPE))
    radius = location[0]
    beta_prime = -4 * twist * radius * mass_from_unbounded(location)**3 / (1 + 4 * radius.square()).sqrt()
    predicted = 6 * (location.numel() + 2) * beta_prime
    assert abs(float(predicted - observed)) < 2e-13 and abs(float(observed)) > 1
    offset = torch.tensor(0.1, dtype=DTYPE)
    return {"log_density_mode_tangential_third_derivative": float(observed),
            "independent_predicted_third_derivative": float(predicted),
            "opposite_equal_radius_log_density_gap": float(log_density_on_line(offset) -
                                                           log_density_on_line(-offset))}


def collapsed_phase_check():
    chart = PhaseFixture(4).double()
    controls = []
    rapidity = .37
    for distance in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-7):
        payload = math.sqrt(1 - distance**2)
        first = torch.tensor([[distance, 0, 0, payload]], dtype=DTYPE)
        second = torch.tensor([[-distance, 0, 0, payload]], dtype=DTYPE)
        actual = float((chart(first)[0][0, 2:] - chart(second)[0][0, 2:]).norm())
        tangent_fixture = torch.tensor([[0, distance, 0, payload]], dtype=DTYPE)
        phase_derivative = torch.func.jvp(lambda x: chart(x)[0][0, 2], (tangent_fixture,),
                                         (torch.tensor([[1., 0., 0., 0.]], dtype=DTYPE),))[1]
        klein_gap = 2 * math.tanh(rapidity)
        controls.append({"anchor_distance": distance, "guarded_payload_gap": actual,
                         "guarded_payload_gap_over_distance_squared": actual / distance**2,
                         "phase_conditioned_klein_payload_gap": klein_gap,
                         "phase_tangent_derivative": float(phase_derivative),
                         "phase_tangent_derivative_over_distance": float(phase_derivative / distance)})
    assert controls[-1]["guarded_payload_gap"] < 2e-14 and controls[-1]["phase_conditioned_klein_payload_gap"] > .5
    return controls


def tail_checks():
    chart = RadiusFixture(4).double()
    direction = torch.tensor([[0., 0., 0., 0.], [1., 0., 0., 0.]], dtype=DTYPE)
    records = []
    for radius in (1., 10., 1e4, 1e8, 1e100, 1e200):
        state = torch.tensor([[radius, 0., 0., 0.], [1., 0., 0., 0.]], dtype=DTYPE)
        analytic = chart.limit * .5 * ((1 / radius)**2 + 1)**-1 / (3 * math.sqrt(2))
        derivative = torch.func.jvp(lambda x: chart(x)[0][0, 2], (state,), (direction,))[1]
        assert abs(float(derivative) - analytic) < 1e-14
        records.append({"receiver_radius": radius, "guarded_receiver_derivative": float(derivative),
                        "undamped_counterfactual_derivative": chart.limit * .5 * radius / (3 * math.sqrt(2))})
    phase = PhaseFixture(4).double()
    scales = {}
    for radius in (1e-200, 1e-80, 1.0, 1e80, 1e200):
        state = radius * torch.tensor([[0.5, 0.5, 0, 2.], [0.5, -0.5, 2., 0.]], dtype=DTYPE)
        moved, logdet = phase(state)
        restored, opposite = phase.inverse(moved)
        difference = ((restored - state).abs() / (1 + state.abs())).max()
        assert torch.isfinite(moved).all() and difference < 2e-13
        scales[str(radius)] = {"relative_roundtrip": float(difference), "logdet_closure": float(abs(logdet + opposite)),
                               "receiver_move_max_abs": float((moved - state).abs().max())}
    return {"tail_receiver_sensitivity": records, "scaled_closure": scales}


def ambient_checks(generator):
    results = {}
    for features, shift in ((4, 0), (6, 1), (7, 0)):
        chart = JointAngularBallTransport(features, shift=shift, positional=True).double()
        with torch.no_grad():
            for parameter in chart.parameters():
                parameter.copy_(torch.randn(parameter.shape, dtype=DTYPE, generator=generator) * .8)
        fixture = torch.randn((4, features), dtype=DTYPE, generator=generator)
        fixture[1, :2] = 0
        fixture[2] = 0
        fixture = fixture.roll(shift, dims=-1)
        independent = torch.randn(fixture.shape, dtype=DTYPE, generator=generator)
        result = full_jacobian(chart, fixture, independent)
        bias = chart.readout.bias.detach()
        weights = dict(chart.named_parameters())
        perturbation = torch.randn(bias.shape, dtype=DTYPE, generator=generator)

        def loss(parameter):
            output, ld = functional_call(chart, weights | {"readout.bias": parameter}, (fixture,))
            return output.square().sum() + 0.3 * output[..., -1].sum() + ld

        derivative = torch.func.jvp(loss, (bias,), (perturbation,))[1]
        fd = (loss(bias + 1e-6 * perturbation) - loss(bias - 1e-6 * perturbation)) / 2e-6
        result["input_parameter_directional_difference"] = float(abs(derivative - fd).detach())
        assert result["input_parameter_directional_difference"] < 2e-7
        results[f"{features}_{shift}"] = result
    return results


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(80791)
    archive = {"ball": ball_checks(generator), "density_integral": normalized_density_check(),
               "non_elliptical_density": cubic_law_witness(), "collapsed_phase": collapsed_phase_check(),
               "ambient": ambient_checks(generator), "scale_and_tail": tail_checks()}
    OUTPUT.write_text(json.dumps(archive, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
