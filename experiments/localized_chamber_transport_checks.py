import json
import math
from pathlib import Path

import torch

from src.candidates.localized_chamber_transport import LocalizedChamberTransport


SEED = 64041
OUTPUT = Path(__file__).parent / "results" / "localized_chamber_transport_checks.json"


def chart(latent, signs, model=None):
    if model is not None and model.chart == "shifted_asinh":
        magnitude = model.chart_center + latent[..., 0].asinh()
    elif model is not None and model.chart == "shifted_linear":
        magnitude = model.chart_center + latent[..., 0]
    else:
        magnitude = torch.logaddexp(latent[..., 0], latent.new_zeros(()))
    return torch.cat(((magnitude * torch.as_tensor(signs))[..., None], latent[..., 1:]), dim=-1)


def differential(transform, inputs):
    matrix = torch.autograd.functional.jacobian(lambda x: transform(x)[0], inputs, vectorize=True)
    return matrix.reshape(inputs.numel(), inputs.numel())


def verify(model, inputs, independent):
    with torch.no_grad():
        mapped, ld = model(inputs)
        recovered, ild = model.inverse(mapped)
        independent_origin, independent_ild = model.inverse(independent)
        independent_target, independent_ld = model(independent_origin)
    forward = differential(model, inputs)
    inverse = differential(model.inverse, mapped)
    other_inverse = differential(model.inverse, independent)
    identity = torch.eye(inputs.numel(), dtype=inputs.dtype)
    sign, raw_ld = torch.linalg.slogdet(forward)
    inverse_sign, raw_ild = torch.linalg.slogdet(inverse)
    other_sign, raw_other = torch.linalg.slogdet(other_inverse)
    result = {
        "forward_inverse": float(((recovered - inputs).abs() / (1 + inputs.abs())).max()),
        "independent_inverse_forward": float(((independent_target - independent).abs() / (1 + independent.abs())).max()),
        "forward_logdet": float((raw_ld - ld).abs()),
        "inverse_logdet": float((raw_ild - ild).abs()),
        "independent_inverse_logdet": float((raw_other - independent_ild).abs()),
        "logdet_closure": max(float((ld + ild).abs()), float((independent_ld + independent_ild).abs())),
        "jacobian_product": float((inverse @ forward - identity).abs().max()),
    }
    assert sign == inverse_sign == other_sign == 1
    assert max(result.values()) < 2e-12
    result["sampled_condition"] = float(torch.linalg.cond(forward))
    return result


def switch_blocks(chart_type):
    model = LocalizedChamberTransport(4, chart=chart_type).double()
    result = []
    for signs, donor, sign in (([1, 1, -1, -1, -1], 0, -1), ([-1, 1, 1, -1, -1], 2, 1)):
        state = chart(torch.zeros(5, 4, dtype=torch.float64), signs, model)
        full = differential(model, state).reshape(5, 4, 5, 4)
        block = full[1, :, donor, :]
        expected = sign * torch.eye(4, dtype=state.dtype)
        absent = full[1, :, 2 - donor, :]
        assert torch.equal(block, expected) and not torch.count_nonzero(absent)
        gate = model.gate(state)
        assert not bool(((gate[:-1] > 0) & (gate[1:] > 0)).any())
        result.append({
            "chart": chart_type, "labels": signs, "receiver": 1, "donor": donor, "gates": gate.tolist(),
            "minimum_block_singular_value": float(torch.linalg.svdvals(block)[-1]),
            "signed_identity_error": float((block - expected).abs().max()),
        })
    return result


def local_gluing():
    model = LocalizedChamberTransport(3, chart="softplus").double()
    latent = torch.zeros(7, 3, dtype=torch.float64)
    latent[0, 1] = 0.17
    latent[1, 2] = 0.25
    latent[3:5, 1] = torch.tensor([0.11, 0.44], dtype=latent.dtype)
    base = chart(latent, [1, 1, 1, 1, 1, -1, -1])
    different = base.clone()
    different[2, 0] = 0
    reference, _ = model(different)
    reference_jac = differential(model, different)
    unaffected = reference[3:5].detach()
    comparisons = []
    for x2 in (-2, -1, -0.5, 0, 0.5, 0.8, 0.95, 1, 2, 100):
        state = base.clone()
        state[2, 0] = x2 * model.chart_floor
        mapped, _ = model(state)
        jac = differential(model, state)
        gap = float((mapped[3:5] - unaffected).abs().max().detach())
        derivative_gap = float((jac[9:15] - reference_jac[9:15]).abs().max())
        assert gap == derivative_gap == 0
        if abs(x2) <= 0.5:
            assert torch.equal(jac, reference_jac)
            assert torch.equal(mapped[:2], reference[:2])
            assert mapped[0, 2] != state[0, 2]
        comparisons.append({
            "sign_wall_coordinate": float(state[2, 0]),
            "gates": model.gate(state).tolist(), "unaffected_gap": gap,
            "unaffected_full_derivative_gap": derivative_gap,
        })
    assert model.gate(different)[0] == 1 and model.gate(base)[0] == 0
    return comparisons


def switching_boundaries():
    model = LocalizedChamberTransport(2, chart="softplus").double()
    latent = torch.zeros(3, 2, dtype=torch.float64)
    latent[0, 1] = 0.23
    latent[1, 1] = -0.31
    base = chart(latent, [1, 1, 1])
    differences = (-1 / 32, 0.0, 1 / 32)
    rows = []
    for wanted_gap in differences:
        target_sign = 0.75 + 2 * wanted_gap
        low, high = 0.0, 1.0
        for _ in range(60):
            estimate = (low + high) / 2
            if estimate * estimate * (3 - 2 * estimate) < target_sign:
                low = estimate
            else:
                high = estimate
        center = model.chart_floor * (0.5 + 0.25 * (low + high))
        at = base.clone()
        at[2, 0] = center
        mapped, _ = model(at)
        derivative = differential(model, at)
        identity = torch.eye(at.numel(), dtype=at.dtype)
        assert (mapped - at).abs().max() < 1e-14 and (derivative - identity).abs().max() < 1e-11
        convergence = []
        for distance in (1e-6, 1e-8, 1e-10):
            minus, plus = at.clone(), at.clone()
            minus[2, 0] -= distance
            plus[2, 0] += distance
            left = differential(model, minus)
            right = differential(model, plus)
            convergence.append(float((left - right).abs().max()))
        assert convergence[-1] < 2e-2
        assert convergence[0] == 0 or convergence[-1] < convergence[0] / 50
        rows.append({"margin": wanted_gap, "crossing_derivative_gaps": convergence})
    return rows


def adversarial_failures():
    model = LocalizedChamberTransport(2, chart="softplus").double()
    latent = torch.zeros(3, 2, dtype=torch.float64)
    latent[1, 1] = 0.3
    fixed_center = chart(latent, [1, 1, 1])
    minus, plus = fixed_center.clone(), fixed_center.clone()
    minus[2, 0], plus[2, 0] = -1e-10, 1e-10
    safe_gap = float((model(minus)[0][:2] - model(plus)[0][:2]).abs().max().detach())
    unsafe_outputs = []
    for candidate in (minus, plus):
        if candidate[2, 0] < 0:
            exchanged = torch.stack((latent[1], -latent[0]))
            unsafe_outputs.append(chart(exchanged, [1, 1]))
        else:
            unsafe_outputs.append(candidate[:2])
    unsafe_hard_label_gap = float((unsafe_outputs[0] - unsafe_outputs[1]).abs().max())
    assert safe_gap == 0 and unsafe_hard_label_gap == 0.3
    before = torch.tensor([1.0, 0.0, 0.5], dtype=torch.float64)
    after = torch.stack((before[1], -before[0], before[2]))
    score_before = before[:-1].square() + before[1:].square()
    score_after = after[:-1].square() + after[1:].square()
    assert score_before.argmax() != score_after.argmax()
    return {
        "raw_sign_own_energy_only_jump": unsafe_hard_label_gap,
        "tapered_label_jump": safe_gap,
        "rival_energy_score_before": score_before.tolist(),
        "rival_energy_score_after_quarter_turn": score_after.tolist(),
    }


@torch.no_grad()
def activation():
    model = LocalizedChamberTransport(2).double()
    rows = []
    count = 2048
    theoretical = 0.5 * (1 - math.exp(-model.inner / 2) * (1 + model.inner / 2))
    for tokens in (16, 64, 256, 1024):
        latent = torch.randn(count, tokens, 2, dtype=torch.float64)
        signs = 2 * torch.randint(0, 2, (count, tokens)) - 1
        state = chart(latent, signs, model)
        gates = model.gate(state)
        energy = latent.square().sum(dim=-1)
        full = (gates == 1) & (energy[:, :-1] + energy[:, 1:] <= model.inner)
        high = full[:, 1::2]
        fraction = float(high.to(torch.float64).mean())
        assert not bool(((gates[:, 1:] > 0) & (gates[:, :-1] > 0)).any())
        assert abs(fraction - theoretical) < 0.012
        rows.append({
            "tokens": tokens, "examples": count, "high_priority_full_edge_fraction": fraction,
            "theoretical_fraction": theoretical, "at_least_one_full_edge_fraction": float(full.any(dim=-1).double().mean()),
            "high_priority_at_least_one_theoretical": 1 - (1 - theoretical)**high.shape[-1],
        })
    return rows


def chart_comparison():
    latent = torch.tensor([[0.21, 0.13, -0.07], [0.11, 0.28, 0.17], [0, 0, 0]], dtype=torch.float64)
    rows = []
    for chart_type in ("softplus", "shifted_asinh"):
        model = LocalizedChamberTransport(3, chart=chart_type).double()
        state = chart(latent, [1, 1, 1], model)
        state[2, 0] = 0.8 * model.chart_floor
        jacobian = differential(model, state)
        assert 0 < model.gate(state)[0] < 1 and jacobian[:6, 6].abs().max() > 0.1
        volume_probe = chart(torch.tensor([[1.5, 0, 0], [0, 0, 0]], dtype=torch.float64), [1, 1], model)
        determinant = float(model(volume_probe)[1].detach())
        assert abs(determinant) > 0.01
        rows.append({
            "chart": chart_type, "label_plateau": model.chart_floor, "maximum_competitor_partial": float(
                jacobian[:6, 6].abs().max()
            ),
            "volume_probe_logdet": determinant, **verify(model, state, state + 0.0001),
        })
    assert rows[1]["sampled_condition"] < rows[0]["sampled_condition"] / 50
    return rows


def near_isometry():
    inner, log_ratio = 1.5, 32
    outer = inner * math.exp(log_ratio)
    plateau = 4096 * math.sqrt(outer)
    model = LocalizedChamberTransport(
        3, inner=inner, outer=outer, deviation=0, chart="shifted_linear", plateau=plateau, log_energy=True,
    ).double()
    route_slope = 612 / plateau
    shear_cap = (math.pi / 2) * (3 / log_ratio + math.sqrt(outer) * route_slope)
    bilateral_cap = math.exp(math.asinh(shear_cap / 2))
    assert bilateral_cap < math.exp(0.25)
    scale_records = []
    for level in (0, 0.1, 0.25, 0.5, 0.75, 0.9):
        radius = math.sqrt(inner * math.exp(level * log_ratio))
        latent = torch.zeros(3, 3, dtype=torch.float64)
        latent[1, 1] = radius
        state = chart(latent, [1, 1, 1], model)
        state[2, 0] = 0.8 * plateau
        with torch.no_grad():
            target, logdet = model(state)
            recovered, inverse_logdet = model.inverse(target)
        forward = differential(model, state)
        inverse = differential(model.inverse, target)
        directional = max(float(torch.linalg.matrix_norm(item, 2)) for item in (forward, inverse))
        assert directional < bilateral_cap
        assert logdet == inverse_logdet == 0
        torch.testing.assert_close(recovered, state, rtol=2e-15, atol=1e-9)
        scale_records.append({"log_energy_fraction": level, "latent_radius": radius, "sampled_bilateral_norm": directional})
    return {"energy_ratio": outer / inner, "label_plateau": plateau, "certified_bilateral_norm": bilateral_cap,
            "requested_log_budget": 0.25, "fixtures": scale_records}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    model = LocalizedChamberTransport(3, chart="softplus").double()
    with torch.no_grad():
        model.raw.normal_(0, 0.5)
    x = chart(torch.randn(7, 3, dtype=torch.float64) * 0.4, [-1, -1, 1, 1, 1, 1, -1])
    wall = x.clone()
    wall[2, 0] = 0
    low = x.clone()
    low[2, 0] = 0.87 * model.chart_floor
    gate_transition = chart(torch.randn(5, 3, dtype=torch.float64) * 0.2, [1, 1, 1, -1, -1])
    gate_transition[2, 0] = 0.8 * model.chart_floor
    assert 0 < model.gate(gate_transition)[0] < 1
    gate_jacobian = differential(model, gate_transition)
    assert gate_jacobian[:6, 6].abs().max() > 0.1
    huge = low.clone()
    huge[5, 2] = 1e200
    center = chart(torch.zeros(4, 3, dtype=torch.float64), [1, 1, 1, 1])
    border = center.clone()
    border[1, 0] = model.chart_floor
    border[2, 1] = 1e-8
    fixtures = {
        "active_odd": verify(model, x, wall),
        "sign_wall": verify(model, wall, low),
        "soft_label_transition": verify(model, low, x),
        "nonzero_competitor_derivative": verify(model, gate_transition, gate_transition + 0.0001),
        "extreme_unrelated": verify(model, huge, low),
        "energy_boundary": verify(model, border, center),
        "singleton": verify(model, x[:1], low[:1]),
    }
    payload = {
        "seed": SEED, "device": "cpu", "torch": str(torch.__version__), "fixtures": fixtures,
        "maximum_competitor_partial": float(gate_jacobian[:6, 6].abs().max()),
        "full_rank_switch": switch_blocks("softplus") + switch_blocks("shifted_asinh"), "local_gluing": local_gluing(),
        "switching_boundaries": switching_boundaries(), "adversarial_failures": adversarial_failures(),
        "activation": activation(), "chart_comparison": chart_comparison(), "near_isometry": near_isometry(),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
