import json
import math
from pathlib import Path

import torch
from torch.func import jacrev

from src.candidates.coherent_independent_phase import CoherentIndependentPhaseWindowTransport, _symmetric_edge_change
from src.candidates.coherent_phase_ordered import CoherentOrderedPhaseWindowTransport
from src.candidates.coherent_relative_phase import _relative_edge_change


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_independent_phase_checks.json"


def chart(state):
    a, b = state.unflatten(-2, (state.shape[-2] // 2, 2)).unbind(-2)
    return (a + b) / math.sqrt(2), (a - b) / math.sqrt(2)


def assemble(mean, detail):
    return torch.stack((mean + detail, mean - detail), dim=-2).flatten(-3, -2) / math.sqrt(2)


def configured(model, seed):
    model = model.double()
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.5 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        recipe = [.45, .51, -.51, .49, .62, -.55]
        model.local.bias.copy_(torch.tensor(recipe[:len(model.local.bias)], dtype=DTYPE))
        model.addon_local.bias.copy_(torch.tensor([.55, -.61], dtype=DTYPE))
    return model


def independent_edge(left, right, center, direction, order, guard):
    a = torch.complex(*left.unbind(dim=-1))
    b = torch.complex(*right.unbind(dim=-1))
    c = torch.complex(*center.unbind(dim=-1))
    scale_left = torch.hypot(a.abs(), torch.ones_like(a.real))
    scale_right = torch.hypot(b.abs(), torch.ones_like(b.real))
    carrier = a.conj() * b / (scale_left * scale_right)
    damping = scale_left.reciprocal()
    if guard == "symmetric":
        damping = .5 * (damping + scale_right.reciprocal())
    offset = direction * c * (carrier * damping).pow(order)
    phase = (2 / order) * (1 + offset).angle()
    new_left = a * torch.exp(1j * phase * scale_right / (scale_left + scale_right))
    new_right = b * torch.exp(-1j * phase * scale_left / (scale_left + scale_right))
    ld = (1 - offset.abs().square()).log() - 2 * (1 + offset).abs().log()
    return torch.stack((new_left.real, new_left.imag), dim=-1), torch.stack((new_right.real, new_right.imag), dim=-1), ld


def reference_addon(model, detail, code, direction):
    def bounded(vector):
        return model.addon_limit * vector / (1 + vector.square().sum(dim=-1, keepdim=True)).sqrt()

    if model.branch == "marginal":
        order = 2 if model.addon_order is None else model.addon_order
        vector = torch.complex(*detail.unbind(dim=-1))
        controls = torch.complex(*bounded(code).unbind(dim=-1))
        damping = (1 + vector.abs().square()).pow((order + 1) / 2)
        offset = direction * controls * vector.conj().pow(order) / damping
        change = vector * torch.exp((2j / order) * (1 + offset).angle())
        ld = (1 - offset.abs().square()).log() - 2 * (1 + offset).abs().log()
        return torch.stack((change.real, change.imag), dim=-1), ld.sum()
    order = 1 if model.addon_order is None else model.addon_order
    offsets = model.edge_offsets if direction == 1 else model.edge_offsets[::-1]
    vectors = list(detail.unbind(dim=-2))
    logdet = detail.new_zeros(())
    for offset in offsets:
        for left in range(offset, len(vectors) - 1, 2):
            c = bounded(code[left:left + 2].mean(dim=0))
            vectors[left], vectors[left + 1], ld = independent_edge(
                vectors[left], vectors[left + 1], c, direction, order, model.edge_guard)
            logdet = logdet + ld
    return torch.stack(vectors), logdet


def reference_flow(model, base, state, direction):
    if direction == 1:
        state, base_ld = base(state)
    ordered = state.roll(-model.shift, dims=-2) if model.shift else state
    paired = len(ordered) - len(ordered) % 2
    addon_ld = state.new_zeros(())
    if paired:
        mean, detail = chart(ordered[:paired])
        normalized = detail / math.sqrt(model.detail_scale)
        energy = normalized.square().sum(dim=-1) / 2
        signature = model._mean_fields(mean, energy / (1 + energy))[2]
        selected = model._readouts(signature)[1]
        output, addon_ld = reference_addon(model, normalized, selected, direction)
        ordered = torch.cat((assemble(mean, output * math.sqrt(model.detail_scale)), ordered[paired:]), dim=-2)
    state = ordered.roll(model.shift, dims=-2) if model.shift else ordered
    if direction == -1:
        state, base_ld = base.inverse(state)
    return state, addon_ld + base_ld


def complete_checks():
    generator = torch.Generator(device="cpu").manual_seed(519781)
    report = {}
    settings = (
        ("relative", "original", None, (0, 1)),
        ("relative", "symmetric", 2, (1, 0)),
        ("marginal", "original", None, (0, 1)),
        ("marginal", "original", 1, (0,)),
    )
    for seed, (branch, guard, order, offsets) in enumerate(settings, start=9201):
        common = {"width": 19, "detail_scale": .01, "order": "prefix_neighbor", "independent_axes": True, "shift": 1}
        model = configured(CoherentIndependentPhaseWindowTransport(
            branch=branch, edge_guard=guard, addon_order=order, edge_offsets=offsets, **common), seed)
        base = CoherentOrderedPhaseWindowTransport(**common).double()
        base.load_state_dict({k: v for k, v in model.state_dict().items() if not k.startswith("addon_")})
        bypass = CoherentIndependentPhaseWindowTransport(branch="none", **common).double()
        bypass.load_state_dict(model.state_dict())
        fresh = CoherentIndependentPhaseWindowTransport(branch=branch, **common).double()
        assert sum(parameter.numel() for parameter in model.parameters()) * 2 == 2176
        rows = []
        for length in (1, 2, 3, 5, 8, 11, 16, 17):
            example = .35 * torch.randn((length, 2), dtype=DTYPE, generator=generator)
            if length > 4:
                example[2] = example[1]
            identity, identity_ld = fresh(example)
            assert torch.equal(identity, example) and identity_ld == 0
            for direction in (1, -1):
                initial = example if direction == 1 else -.71 * example.flip(0)
                apply, reverse = (model, model.inverse) if direction == 1 else (model.inverse, model)
                mapped, ld = apply(initial)
                recovered, rld = reverse(mapped)
                expected, expected_ld = reference_flow(model, base, initial, direction)
                baseline_func = base if direction == 1 else base.inverse
                bypass_func = bypass if direction == 1 else bypass.inverse
                baseline, baseline_ld = baseline_func(initial)
                bypassed, bypass_ld = bypass_func(initial)
                assert torch.equal(baseline, bypassed) and baseline_ld == bypass_ld
                jac = jacrev(lambda v: apply(v.reshape_as(initial))[0].flatten())(initial.flatten())
                dual = jacrev(lambda v: reverse(v.reshape_as(initial))[0].flatten())(mapped.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                rows.append(torch.stack(((initial - recovered).abs().max(), (ld + rld).abs(),
                                         (mapped - expected).abs().max(), (ld - expected_ld).abs(), (ld - exact_ld).abs(),
                                         (dual @ jac - torch.eye(initial.numel(), dtype=DTYPE)).abs().max())))
        errors = torch.stack(rows).amax(dim=0).detach()
        assert errors.max() < 5e-13
        labels = ("reconstruction", "logdet_closure", "separate_stage_reference", "reference_logdet", "full_ad_logdet",
                  "inverse_jacobian_defect")
        report[f"{branch},{guard},{order}"] = {name: float(error) for name, error in zip(labels, errors)}
    return report


def unequal_radii():
    center = torch.tensor([.73, -.39], dtype=DTYPE)
    result = {}
    for name, action in (("original", _relative_edge_change), ("symmetric", _symmetric_edge_change)):
        for order in (1, 2):
            rows = {}
            for orientation in ("large_left", "large_right"):
                samples = {}
                for scale in (1., 1e2, 1e4, 1e6):
                    left_radius = scale if orientation == "large_left" else 1.
                    right_radius = scale if orientation == "large_right" else 1.
                    left = torch.tensor([left_radius, 0], dtype=DTYPE)
                    right = right_radius * torch.tensor([.8, .6], dtype=DTYPE)

                    def fields(first, second, c):
                        da, db, ld = action(first, second, c, 1, order)
                        return torch.cat((first + da, second + db)), ld

                    mapped, ld = fields(left, right, center)
                    independent = independent_edge(left, right, center, 1, order, name)
                    reference = (mapped - torch.cat(independent[:2])).abs() / (1 + mapped.abs())
                    jac = jacrev(lambda v: fields(v[:2], v[2:], center)[0])(torch.cat((left, right)))
                    _, exact_ld = torch.linalg.slogdet(jac)
                    center_gradient = jacrev(lambda c: fields(left, right, c)[0])(center).norm()
                    center_score = jacrev(lambda c: fields(left, right, c)[1])(center).norm()
                    assert reference.max() < 1e-14 and abs(ld - exact_ld) < 1e-12
                    assert jac.norm() < 5
                    samples[str(scale)] = {"state_center_derivative_norm": float(center_gradient),
                                           "logdet_center_derivative_norm": float(center_score),
                                           "full_state_jacobian_norm": float(jac.norm())}
                rows[orientation] = samples
            result[f"{name},{order}"] = rows
    for harmonic in (1, 2):
        original = result[f"original,{harmonic}"]
        symmetric = result[f"symmetric,{harmonic}"]
        for measurement in ("state_center_derivative_norm", "logdet_center_derivative_norm"):
            assert original["large_left"]["1000000.0"][measurement] * 1e4 < original["large_right"]["1000000.0"][measurement]
            assert abs(symmetric["large_left"]["1000000.0"][measurement] /
                       symmetric["large_right"]["1000000.0"][measurement] - 1) < 1e-5
    return result


def readout_independence():
    results = {}
    generator = torch.Generator(device="cpu").manual_seed(411901)
    states = .22 * torch.randn((4, 16, 2), dtype=DTYPE, generator=generator)
    signatures = .35 * torch.randn((4, 8, 2), dtype=DTYPE, generator=generator)
    for mode in ("relative", "marginal"):
        model = configured(CoherentIndependentPhaseWindowTransport(branch=mode, order="prefix_neighbor"), 62014)
        base, addon = model._readouts(signatures)
        with torch.no_grad():
            model.local.bias[2] += .2
        native_changed, addon_fixed = model._readouts(signatures)
        assert torch.equal(addon, addon_fixed) and not torch.equal(base, native_changed)
        with torch.no_grad():
            model.addon_local.bias[0] += .2
        native_fixed, addon_changed = model._readouts(signatures)
        assert torch.equal(native_fixed, native_changed) and not torch.equal(addon_fixed, addon_changed)
        encoded, ld = model.inverse(states)
        (encoded.square().sum(dim=(-2, -1)) / 2 - ld).mean().backward()
        names = ("query_key", "value", "local", "remote", "addon_local", "addon_remote")
        weights = {name: getattr(model, name).weight.grad for name in names}
        assert all(weight is not None and weight.isfinite().all() and weight.norm() > 0 for weight in weights.values())
        results[mode] = {name: float(weight.norm()) for name, weight in weights.items()}
    return results


def float32_shifted():
    generator = torch.Generator(device="cpu").manual_seed(79811)
    state = .11 * torch.randn((4, 17, 2), generator=generator)
    independent = -.61 * torch.randn(state.shape, generator=generator)
    result = {}
    with torch.no_grad():
        for branch in ("relative", "marginal"):
            first, second = [configured(CoherentIndependentPhaseWindowTransport(
                branch=branch, detail_scale=.01, shift=shift, order="prefix_neighbor"), 619832 + shift).float()
                for shift in (0, 1)]
            pre, ld1 = first(state)
            moved, ld2 = second(pre)
            post, ild2 = second.inverse(moved)
            recovered, ild1 = first.inverse(post)
            pre_latent, ed2 = second.inverse(independent)
            latent, ed1 = first.inverse(pre_latent)
            reform, fd1 = first(latent)
            replay, fd2 = second(reform)
            state_error = max((state - recovered).abs().max(), (independent - replay).abs().max())
            ld_error = max((ld1 + ld2 + ild1 + ild2).abs().max(), (ed1 + ed2 + fd1 + fd2).abs().max())
            assert state_error < 2e-6 and ld_error < 2e-5
            result[branch] = {"both_state_closure": float(state_error), "both_logdet_closure": float(ld_error)}
    return result


def main():
    torch.set_num_threads(1)
    result = {"full_flow": complete_checks(), "unequal_radius_rates": unequal_radii(),
              "readout_independence_and_likelihood_gradients": readout_independence(), "wide_shifted_fp32": float32_shifted()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
