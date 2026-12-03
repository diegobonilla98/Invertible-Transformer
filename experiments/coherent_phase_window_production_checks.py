import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.func import functional_call, jacrev

from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_phase_window_production_checks.json"
ROOT_HALF = 1 / math.sqrt(2)


def physical(mean, detail):
    return ROOT_HALF * torch.stack((mean + detail, mean - detail), dim=-2).flatten(-3, -2)


def coordinates(state):
    z, w = state.unflatten(-2, (state.shape[-2] // 2, 2)).unbind(-2)
    return ROOT_HALF * (z + w), ROOT_HALF * (z - w)


def configured(**kwargs):
    layer = CoherentPhaseWindowTransport(heads=2, width=5, **kwargs).double()
    generator = torch.Generator(device="cpu").manual_seed(938571)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.copy_(.72 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        layer.local.bias.copy_(torch.tensor([.58, -.64, .37, -.32], dtype=DTYPE))
    return layer


def taper(energy, bounds):
    low, left, right, high = bounds
    lower = ((energy - low) / (left - low)).clamp(0, 1)
    upper = ((high - energy) / (high - right)).clamp(0, 1)
    return lower.square() * upper.square() * (3 - 2 * lower) * (3 - 2 * upper)


def reference_profile(x):
    magnitude = x.abs()
    center, tail = magnitude < .1, magnitude >= .9
    profile = torch.where(center, .9 - 5 * x.square(),
                          torch.where(tail, 5 * (1 - magnitude).square(), .95 - magnitude))
    derivative = torch.where(center, -10 * x, -x.sign() * torch.where(tail, 10 * (1 - magnitude), 1))
    return profile, derivative


def reference(layer, state, direction):
    u, v = coordinates(state)
    u, v = torch.complex(*u.unbind(dim=-1)), torch.complex(*v.unbind(dim=-1))
    energy = u.abs().square() / 2
    detail_energy = v.abs().square() / (2 * layer.detail_scale)
    window = taper(energy, layer.energy_bounds)
    phase = layer.phase_strength * window * detail_energy / (1 + detail_energy)
    chart = u * torch.exp(-1j * phase)
    signature = window * chart / torch.where(window > 0, u.abs(), 1)
    parameters = layer._parameters_at(torch.stack((signature.real, signature.imag), dim=-1)).tanh()
    mean_gain = layer.mean_limit * parameters[..., 0]
    detail_gain = layer.radial_limit * parameters[..., 1]
    center = layer.angular_limit * torch.complex(*parameters[..., 2:].unbind(dim=-1)) if layer.detail_angle else 0
    _, left, right, _ = layer.energy_bounds
    half = .5 * (right - left)
    normalized = (energy - left) / half - 1
    active = normalized.abs() < 1
    if direction == 1:
        origin = normalized.clamp(-1, 1)
        amount = reference_profile(origin)[0]
        image = torch.where(active, origin + mean_gain * amount, normalized)
        radial_detail = v * (1 + detail_gain / (1 + detail_energy)).sqrt()
        original_detail_energy = detail_energy
        image_detail_energy = detail_energy * (1 + detail_gain / (1 + detail_energy))
    else:
        low, high = -torch.ones_like(normalized), torch.ones_like(normalized)
        for _ in range(63):
            probe = .5 * (low + high)
            ahead = probe + mean_gain * reference_profile(probe)[0] > normalized
            high = torch.where(ahead, probe, high)
            low = torch.where(ahead, low, probe)
        origin = .5 * (low + high)
        image = torch.where(active, origin, normalized)
        radial_detail = v
        image_detail_energy = detail_energy
        coefficient = 1 + detail_gain - detail_energy
        sqrt = (coefficient.square() + 4 * detail_energy).sqrt()
        original_detail_energy = torch.where(coefficient >= 0, 2 * detail_energy / (sqrt + coefficient),
                                             .5 * (sqrt - coefficient))
    log_mean = direction * (1 + mean_gain * reference_profile(origin)[1]).log()
    log_mean = torch.where(active, log_mean, 0)
    mean_energy = energy + half * (image - normalized)
    mean_ratio = torch.where(active, mean_energy / energy.clamp_min(left), 1)
    angular_offset = direction * center * radial_detail.conj() / math.sqrt(layer.detail_scale)
    angular_offset = angular_offset / (1 + 2 * image_detail_energy)
    angular = radial_detail * torch.exp(2j * (1 + angular_offset).angle())
    radial_ratio = 1 + detail_gain / (1 + original_detail_energy)
    image_detail = angular if direction == 1 else angular / radial_ratio.sqrt()
    output_detail_energy = image_detail_energy if direction == 1 else original_detail_energy
    output_phase = layer.phase_strength * window * output_detail_energy / (1 + output_detail_energy)
    image_mean = chart * mean_ratio.sqrt() * torch.exp(1j * output_phase)
    detail_logdet = direction * (1 + detail_gain / (1 + original_detail_energy).square()).log()
    angle_logdet = (1 - angular_offset.abs().square()).log() - 2 * (1 + angular_offset).abs().log()
    return (physical(torch.stack((image_mean.real, image_mean.imag), dim=-1),
                     torch.stack((image_detail.real, image_detail.imag), dim=-1)),
            (log_mean + detail_logdet + angle_logdet).sum())


def full_audit():
    cases = {
        "interior": physical(torch.tensor([[.25, -.44], [1., .48], [-1.04, .31]], dtype=DTYPE),
                             torch.tensor([[.4, .61], [.71, -1.32], [-.46, 1.02]], dtype=DTYPE)),
        "seams": physical(torch.tensor([[math.sqrt(.01), 0], [math.sqrt(.04), 0], [math.sqrt(8), 0],
                                        [math.sqrt(12), 0]], dtype=DTYPE),
                          torch.tensor([[.21, .61], [.62, -1.32], [-.46, 1.12], [1.32, 1.43]], dtype=DTYPE)),
        "zero_fields": physical(torch.tensor([[0, 0], [.48, -.51], [-.7, .35]], dtype=DTYPE),
                                torch.tensor([[0, 0], [0, 0], [.8, -.2]], dtype=DTYPE)),
    }
    results = {}
    for angle, detail_scale in ((True, 1.), (True, .37), (False, 1.)):
        layer = configured(detail_angle=angle, detail_scale=detail_scale)
        rows = []
        for sample in cases.values():
            for direction in (1, -1):
                map_this, map_other = (layer, layer.inverse) if direction == 1 else (layer.inverse, layer)
                result, ld = map_this(sample)
                reconstructed, negative_ld = map_other(result)
                expected, expected_ld = reference(layer, sample, direction)
                shape = sample.shape
                jac = jacrev(lambda v: map_this(v.reshape(shape))[0].flatten())(sample.flatten())
                dual = jacrev(lambda v: map_other(v.reshape(shape))[0].flatten())(result.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                rows.append(torch.stack(((sample - reconstructed).abs().max(), (ld + negative_ld).abs(),
                                         (result - expected).abs().max(), (ld - expected_ld).abs(),
                                         (ld - exact_ld).abs(),
                                         (dual @ jac - torch.eye(sample.numel(), dtype=DTYPE)).abs().max())))
        errors = torch.stack(rows).amax(dim=0)
        assert errors.max() < 5e-14
        names = ("closure", "logdet_closure", "independent_reference_state", "independent_reference_logdet",
                 "full_ad_error", "jacobian_product")
        results[f"angle={angle},detail_scale={detail_scale}"] = {name: float(error)
                                                               for name, error in zip(names, errors.detach())}
    return results


class Directed(nn.Module):
    def __init__(self, layer, direction):
        super().__init__()
        self.layer, self.direction = layer, direction

    def forward(self, sample):
        return self.layer(sample) if self.direction == 1 else self.layer.inverse(sample)


def parameter_checks():
    points = physical(torch.tensor([[.68, -.42], [1., .51]], dtype=DTYPE),
                      torch.tensor([[.61, -.19], [-.72, -.58]], dtype=DTYPE))
    results = {}
    for angle in (True, False):
        layer = configured(detail_angle=angle)
        for direction in (1, -1):
            operation = Directed(layer, direction)
            unit = torch.eye(4, dtype=DTYPE)

            def evaluate(bias):
                result, ld = functional_call(operation, {"layer.local.bias": bias}, points)
                return torch.cat((result.flatten(), ld.reshape(1)))

            base = torch.zeros_like(layer.local.bias)
            derivative = jacrev(evaluate)(base)
            step = 1e-5
            centered = torch.stack([(evaluate(base + step * delta) - evaluate(base - step * delta)) / (2 * step)
                                    for delta in unit], dim=-1)
            max_error = (derivative - centered).abs().max()
            column_norm = derivative.norm(dim=0)
            assert max_error < 1e-9 and column_norm[:2].min() > .01
            assert column_norm[2:].min() > .01 if angle else column_norm[2:].max() == 0
            results[f"angle={angle},direction={direction}"] = {"maximum_error": float(max_error.detach()),
                                                               "column_norm": column_norm.detach().tolist()}
    return results


def mechanisms():
    mean = torch.tensor([[.45, .61], [.63, -.32], [-.34, .78]], dtype=DTYPE)
    detail = torch.tensor([[0., 0.], [0., 0.], [.34, .71]], dtype=DTYPE)
    state = physical(mean, detail)
    signed_model, axis_model = configured(), configured(value_kind="axis")
    signed = signed_model(state)[0]
    flipped = state.clone()
    flipped[:2] *= -1
    signed_delta = (signed_model(flipped)[0][2:] - signed[2:]).abs().max()
    axis_delta = (axis_model(flipped)[0][2:] - axis_model(state)[0][2:]).abs().max()
    coherent_mean, coherent_detail = coordinates(signed)
    coherent_change = (coherent_mean[:2] - mean[:2]).norm(dim=-1)
    assert coherent_detail[:2].eq(0).all() and coherent_change.min() > .01
    assert signed_delta > 1e-3 and axis_delta == 0
    tail = mean.clone()
    tail[1] = torch.tensor([1e6, 0], dtype=DTYPE)
    tail_state = physical(tail, detail)

    def tail_mean(vector):
        output = signed_model(vector.reshape_as(tail_state))[0]
        return coordinates(output)[0][1]

    derivative = jacrev(tail_mean)(tail_state.flatten())[:, :4]
    assert derivative.abs().max() == 0
    odd = configured(shift=1)
    odd_samples = torch.cat((state, state[:1]), dim=0)
    odd_out, odd_logdet = odd(odd_samples)
    odd_back, odd_back_ld = odd.inverse(odd_out)
    assert torch.equal(odd_samples[0], odd_out[0])
    assert (odd_back - odd_samples).abs().max() < 2e-15
    return {"coherent_mean_change": coherent_change.detach().tolist(),
            "signed_remote_delta": float(signed_delta.detach()), "axis_remote_delta": float(axis_delta.detach()),
            "large_recipient_mean_remote_derivative": float(derivative.abs().max().detach()),
            "odd_shift_ld_closure": float((odd_logdet + odd_back_ld).abs().detach())}


def optimizer_smoke():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(5207)
        model = CoherentPhaseWindowTransport()
    generator = torch.Generator(device="cpu").manual_seed(48349137)
    sample = torch.randn((4, 9, 2), dtype=torch.float32, generator=generator)
    initial, logdet = model(sample)
    assert torch.equal(initial, sample) and logdet.eq(0).all()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(3):
        state, state_ld = model(sample)
        objective = (state.square().sum(dim=(-2, -1)) / 2 - state_ld).mean()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
        losses.append(float(objective.detach()))
    assert losses[-1] < losses[0]
    parameter_gradients = {name: float(parameter.grad.norm()) for name, parameter in model.named_parameters()}
    assert min(parameter_gradients.values()) > 0
    with torch.no_grad():
        state, logdet = model(sample)
        replay, inverse_ld = model.inverse(state)
        independent, independent_ld = model.inverse(sample)
        independent_replay, replay_ld = model(independent)
        state_error = max((replay - sample).abs().max(), (independent_replay - sample).abs().max())
        closure = max((logdet + inverse_ld).abs().max(), (independent_ld + replay_ld).abs().max())
    assert state_error < 2e-6 and closure < 2e-6
    return {"fp32_minibatch_objective": losses, "gradient_norms_after_three_backward_passes": parameter_gradients,
            "both_state_closures": float(state_error), "both_logdet_closures": float(closure),
            "trainable_scalars": sum(parameter.numel() for parameter in model.parameters())}


def main():
    torch.set_num_threads(1)
    result = {"ambient": full_audit(), "parameters": parameter_checks(), "mechanisms": mechanisms(),
              "optimizer_smoke": optimizer_smoke()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
