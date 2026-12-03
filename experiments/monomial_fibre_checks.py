import json
import math
from pathlib import Path

import numpy as np
import torch

from src.candidates.monomial_fibre import MonomialFibreTransport, _remote_attention


OUTPUT = Path(__file__).parent / "results" / "monomial_fibre_checks.json"


def make_model(mode="joint", value_kind="signed", shift=0, reverse_roles=False):
    generator = torch.Generator().manual_seed(4118 + shift + 2 * reverse_roles)
    model = MonomialFibreTransport(mode=mode, value_kind=value_kind, shift=shift, reverse_roles=reverse_roles).double()
    with torch.no_grad():
        for value in model.parameters():
            value.copy_(torch.rand(value.shape, generator=generator, dtype=torch.float64) * 1.6 - 0.8)
    return model


def jacobian(model, samples):
    state, ld = model(samples)
    recovered, backward_ld = model.inverse(state)
    forward = torch.autograd.functional.jacobian(lambda x: model(x)[0], samples).reshape(samples.numel(), -1)
    reverse = torch.autograd.functional.jacobian(lambda y: model.inverse(y)[0], state).reshape(samples.numel(), -1)
    dense = torch.linalg.slogdet(forward)
    singulars = torch.linalg.svdvals(forward)
    return {"sign": float(dense.sign), "exact_logdet_error": float((dense.logabsdet - ld).detach().abs()),
            "forward_backward_logdet": float((ld + backward_ld).detach().abs()),
            "inverse_jacobian_error": float((reverse @ forward - torch.eye(samples.numel(), dtype=samples.dtype)).abs().max()),
            "state_error": float((recovered - samples).detach().abs().max()),
            "minimum_singular": float(singulars[-1]), "maximum_singular": float(singulars[0])}


def parameter_direction(model, x, direction):
    generator = torch.Generator().manual_seed(94731)
    params = tuple(model.parameters())
    deltas = tuple(torch.randn(parameter.shape, dtype=torch.float64, generator=generator) / math.sqrt(parameter.numel())
                   for parameter in params)
    action = model.forward if direction == 1 else model.inverse
    coordinate = torch.randn(x.shape, dtype=x.dtype, generator=generator)

    def objective():
        result, ld = action(x)
        return (coordinate * result).sum() + 0.23 * ld

    value = objective()
    gradients = torch.autograd.grad(value, params, allow_unused=True)
    analytic = sum((gradient * delta).sum() for gradient, delta in zip(gradients, deltas) if gradient is not None)
    step = 1e-5
    with torch.no_grad():
        for parameter, delta in zip(params, deltas):
            parameter.add_(delta, alpha=step)
        plus = objective()
        for parameter, delta in zip(params, deltas):
            parameter.add_(delta, alpha=-2 * step)
        minus = objective()
        for parameter, delta in zip(params, deltas):
            parameter.add_(delta, alpha=step)
    return float((analytic - (plus - minus) / (2 * step)).abs())


def dense_context_error(generator):
    q, k, v = (torch.randn((2, 3, 5, 4), dtype=torch.float64, generator=generator) for _ in range(3))
    qn, kn = (x / (0.25 + x.square().sum(dim=-1, keepdim=True)).sqrt() for x in (q, k))
    weights = (1 + 0.8 * (qn @ kn.mT)) * (~torch.eye(5, dtype=torch.bool))
    dense = (weights @ v) / weights.sum(dim=-1, keepdim=True)
    return float((_remote_attention(q, k, v) - dense).abs().max())


def stress(generator):
    results = {}
    with torch.no_grad():
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            model = make_model().to(dtype=dtype)
            maximum = 1000 if dtype == torch.float16 else 1e12
            batch = torch.randn((8, 8, 2), dtype=torch.float64, generator=generator).to(dtype)
            levels = {}
            for mag in (0.001, 0.05, 0.3, 1, 3, 30, maximum):
                samples = batch * mag
                y, ld = model(samples)
                recovered, inverse_ld = model.inverse(y)
                relative = ((recovered.double() - samples.double()).norm(dim=(-1, -2))
                            / samples.double().norm(dim=(-1, -2))).max()
                levels[str(mag)] = {"relative_error": float(relative), "logdet_closure": float((ld + inverse_ld).abs().max())}
            stack = [make_model(shift=layer % 2, reverse_roles=(layer // 2) % 2 == 1).to(dtype=dtype) for layer in range(16)]
            current = batch
            total = torch.zeros(len(batch), dtype=torch.float64)
            for layer in stack:
                current, ld = layer(current)
                total += ld
            previous = current
            for layer in reversed(stack):
                previous, ld = layer.inverse(previous)
                total += ld
            results[str(dtype)] = {"magnitudes": levels, "depth_16_absolute_error": float((previous - batch).abs().max()),
                                   "depth_16_logdet_closure": float(total.abs().max())}
    return results


def layout_checks(x):
    model = make_model()
    recipient = x.clone()
    reversal = x.clone()
    reversal[2:4] *= -1
    pairs = recipient.reshape(-1, 2, 2)
    y = model(recipient)[0]
    top = {}
    for kind in ("signed", "axis", "local"):
        variant = make_model(value_kind=kind)
        baseline = variant(recipient)[0]
        changed = variant(reversal)[0]
        selectors = torch.arange(len(x)) // 2 != 1
        top[kind] = float((changed[selectors] - baseline[selectors]).abs().max().detach())
    mapped_pairs = y.reshape(-1, 2, 2)
    before, after = (torch.view_as_complex(pair.contiguous()) for pair in (pairs, mapped_pairs))
    invariant_error = float((before[:, 0] ** 2 * before[:, 1].conj()
                             - after[:, 0] ** 2 * after[:, 1].conj()).abs().max().detach())
    delta = (before.abs().square() - after.abs().square()).abs().max(dim=0).values
    phase = (torch.angle(before) - torch.angle(after)).abs().max(dim=0).values
    return {"donor_reversal_recipient_change": top, "invariant_max_error": invariant_error,
            "maximum_energy_change_each_role": delta.detach().tolist(), "maximum_angle_change_each_role": phase.detach().tolist()}


def main():
    torch.set_num_threads(3)
    generator = torch.Generator().manual_seed(91301)
    independent = torch.randn(4, 7, 2, dtype=torch.float64, generator=generator)
    active = independent[0, :6]
    knots = torch.tensor([[math.sqrt(0.08), 0.0], [1.0, 0.2], [4.0, 0.0],
                          [1.0, 1.0], [0.0, 0.0], [3.0, 2.0]], dtype=torch.float64)
    extremes = torch.tensor([[1.0e-6, 0.0], [1.0e12, 0.0], [1.0, 0.5],
                             [0.5, 1.0], [math.sqrt(0.016), 0.0], [0.0, 0.0]], dtype=torch.float64)
    report = {"dense_leave_one_out_error": dense_context_error(generator), "guard_points": {},
              "state_stress": stress(generator), "interventions": layout_checks(active)}
    for name in ("joint", "radial", "angle"):
        model = make_model(mode=name)
        reversed_layout = make_model(mode=name, shift=1, reverse_roles=True)
        report["guard_points"][name] = {
            "generic": jacobian(model, active),
            "guard_boundary_and_zero": jacobian(model, knots),
            "fixed_product_extreme_donor": jacobian(model, extremes),
            "odd_shifted": jacobian(reversed_layout, independent[0]),
            "independent_output_closure": float((model(model.inverse(independent)[0])[0] - independent).detach().abs().max()),
            "parameter_forward_error": parameter_direction(model, active, 1),
            "parameter_inverse_error": parameter_direction(model, independent[1, :6], -1),
        }
    for results in report["guard_points"].values():
        for key in ("generic", "guard_boundary_and_zero", "fixed_product_extreme_donor", "odd_shifted"):
            record = results[key]
            assert record["sign"] == 1
            assert max(record[metric] for metric in ("exact_logdet_error", "forward_backward_logdet",
                                                     "inverse_jacobian_error", "state_error")) < 2e-10
        assert results["independent_output_closure"] < 2e-10
        assert max(results["parameter_forward_error"], results["parameter_inverse_error"]) < 2e-7
    interventions = report["interventions"]["donor_reversal_recipient_change"]
    assert interventions["signed"] > 1e-5 and interventions["axis"] == interventions["local"] == 0
    assert np.isfinite(report["state_stress"]["torch.float32"]["depth_16_absolute_error"])
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
