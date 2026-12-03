import hashlib
import json
import math
from pathlib import Path

import torch

from experiments.stage_e_monomial_noaa import MODELS, build
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.monomial_fibre import MonomialFibreTransport, _remote_attention


ROOT = Path(__file__).resolve().parents[1]
ARMS = (("joint", "signed"), ("radial", "signed"), ("angle", "signed"), ("joint", "axis"))
SEED = 702671


def _activate(arm, dtype):
    torch.manual_seed(SEED)
    mode, value_kind = arm
    layer = MonomialFibreTransport(mode=mode, value_kind=value_kind, spline_builder=fused_quadratic_spline).to(dtype=dtype)
    with torch.no_grad():
        for item in layer.parameters():
            item.normal_(0, 0.65)
    return layer


def _ordinary_state(dtype):
    state = torch.tensor([[0.7, 0.12], [0.46, 0.20], [0.68, -0.30],
                          [0.66, 0.28], [0.8, 0.2], [0.31, -0.23]], dtype=dtype)
    return state


def _with_energy_product(state, energy, product):
    state = state.clone()
    radius = math.sqrt(2 * energy)
    state[0] = state.new_tensor([radius, 0])
    state[1] = state.new_tensor([product / (2 * energy), 0])
    return state


@torch.no_grad()
def _full_jacobian(layer, state):
    actual, logdet = layer(state)
    recovered, inverse_ld = layer.inverse(actual)
    independent = state.roll(1, dims=-2).contiguous()
    from_independent, reverse_ld = layer.inverse(independent)
    back_to_independent, independent_ld = layer(from_independent)
    jf = torch.autograd.functional.jacobian(lambda x: layer(x)[0], state, vectorize=True)
    ji = torch.autograd.functional.jacobian(lambda x: layer.inverse(x)[0], actual.detach(), vectorize=True)
    sz = state.numel()
    detf = torch.linalg.slogdet(jf.reshape(sz, sz))
    deti = torch.linalg.slogdet(ji.reshape(sz, sz))
    assert deti.sign == detf.sign == 1
    discrepancies = {
        "state_roundtrip": float((recovered - state).abs().max() / max(1, state.abs().max())),
        "independent_state_roundtrip": float((back_to_independent - independent).abs().max() / max(1, independent.abs().max())),
        "logdet_closure": float((logdet + inverse_ld).abs().max()),
        "independent_logdet_closure": float((reverse_ld + independent_ld).abs().max()),
        "forward_logdet": float((detf.logabsdet - logdet).abs()),
        "inverse_logdet": float((deti.logabsdet - inverse_ld).abs()),
        "jacobian_product": float((ji.reshape(sz, sz) @ jf.reshape(sz, sz) - torch.eye(sz, dtype=state.dtype)).abs().max()),
    }
    return discrepancies


def _fixtures(layer, dtype):
    state = _ordinary_state(dtype)
    fixtures = {"generic_odd": state[:-1], "generic_even": state, "one_token": state[:1], "one_pair": state[:2]}
    z_zero, w_zero = state.clone(), state.clone()
    z_zero[0], w_zero[1] = 0, 0
    fixtures["z_zero"], fixtures["w_zero"] = z_zero, w_zero
    for level in (*layer.energy_bounds, 0.5 * (layer.energy_bounds[1] + layer.energy_bounds[2])):
        for scale in (1 - 1e-7, 1, 1 + 1e-7):
            fixtures[f"energy_{level:g}_scale_{scale:.7f}"] = _with_energy_product(state, level * scale, 0.7)
    for level in layer.product_bounds:
        for scale in (1 - 1e-7, 1, 1 + 1e-7):
            fixtures[f"product_{level:g}_scale_{scale:.7f}"] = _with_energy_product(state, 0.7, level * scale)
    bound = layer.product_bounds[-1] / layer.energy_bounds[0]
    for scale in (1 - 1e-7, 1, 1 + 1e-7):
        fixtures[f"partner_component_boundary_scale_{scale:.7f}"] = _with_energy_product(state, 0.7, 1.4 * bound * scale)
    return fixtures


@torch.no_grad()
def _arm_results(arm):
    layer = _activate(arm, torch.float64)
    fixtures = _fixtures(layer, torch.float64)
    results = {name: _full_jacobian(layer, sample) for name, sample in fixtures.items()}
    maximums = {name: max(row[name] for row in results.values()) for name in next(iter(results.values()))}
    assert max(maximums.values()) < 2e-8, (arm, maximums)
    stress_results = {}
    for dtype, value in ((torch.float32, 1e32), (torch.float64, 1e250)):
        stressed = _activate(arm, dtype)
        input_ = _ordinary_state(dtype)
        input_[:2] = torch.tensor([[value, -value], [-value, value]], dtype=dtype)
        output, ld = stressed(input_)
        closure, ild = stressed.inverse(output)
        assert torch.isfinite(output).all() and torch.isfinite(ld) and torch.equal(output[:2], input_[:2])
        assert torch.equal(closure[:2], input_[:2])
        stress_results[str(dtype)] = {"extreme_input_abs": value, "remainder_closure": float((closure[2:] - input_[2:]).abs().max()),
                                      "logdet_closure": float((ld + ild).abs())}
    return {"num_parameters": sum(x.numel() for x in layer.parameters()), "maximums": maximums,
            "finite_extreme_stress": stress_results, "fixtures": results}


@torch.no_grad()
def _receiver_reversal(arm):
    layer = _activate(arm, torch.float64)
    input_ = _ordinary_state(torch.float64)
    pairs = input_.unflatten(-2, (3, 2))
    changed = pairs.clone()
    changed[0] *= -1
    source, target, ld = layer._apply_pair(*pairs.unbind(-2), 1)
    source_changed, target_changed, ld_changed = layer._apply_pair(*changed.unbind(-2), 1)
    return {"remote_receiver_1_first_state": float((source[1] - source_changed[1]).abs().max()),
            "remote_receiver_1_second_state": float((target[1] - target_changed[1]).abs().max()),
            "remote_receiver_1_logdet": float((ld[1] - ld_changed[1]).abs())}


def _dense_attention_reference():
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    q, k, v = (torch.randn((2, 4, 17, 7), dtype=torch.float64, generator=generator) for _ in range(3))
    qn, kn = (x / (0.25 + x.square().sum(-1, keepdim=True)).sqrt() for x in (q, k))
    weights = (1 + 0.8 * (qn @ kn.mT)).masked_fill(torch.eye(17, dtype=torch.bool), 0)
    expected = (weights @ v) / weights.sum(dim=-1, keepdim=True)
    error = float((_remote_attention(q, k, v) - expected).abs().max())
    assert error < 1e-14
    return {"state_max_abs": error, "singleton_state_max_abs": float(_remote_attention(q[..., :1, :], k[..., :1, :], v[..., :1, :]).abs().max())}


@torch.no_grad()
def _full_architecture(name):
    torch.manual_seed(SEED)
    model = build(name).double()
    for parameter in model.parameters():
        parameter.normal_(0, 0.13)
    fixture = torch.cat((_ordinary_state(torch.float64), torch.tensor([[0.5, 0.48]], dtype=torch.float64)))
    result = _full_jacobian(model, fixture)
    assert max(result.values()) < 2e-8, (name, result)
    schedule = [(layer.shift, layer.reverse_roles) for layer in model.modules() if isinstance(layer, MonomialFibreTransport)]
    return {"jacobian": result, "shift_reverse_roles": schedule, "parameters": sum(x.numel() for x in model.parameters())}


def main():
    torch.set_num_threads(1)
    source = (ROOT / "src/candidates/monomial_fibre.py").read_bytes().replace(b"\r\n", b"\n")
    report = {
        "source_sha256_canonical_lf": hashlib.sha256(source).hexdigest(),
        "pytorch": torch.__version__,
        "isolated": {f"{arm[0]}_{arm[1]}": _arm_results(arm) for arm in ARMS},
        "receiver_reversal": {f"{arm[0]}_{arm[1]}": _receiver_reversal(arm) for arm in (ARMS[0], ARMS[-1])},
        "dense_attention": _dense_attention_reference(),
        "full_architecture_jacobian": {name: _full_architecture(name) for name in MODELS if name.startswith("monomial_")},
        "full_architecture_parameter_counts": {name: sum(p.numel() for p in build(name).parameters()) for name in MODELS},
    }
    assert max(report["receiver_reversal"]["joint_axis"].values()) == 0
    assert min(report["receiver_reversal"]["joint_signed"].values()) > 1e-8
    counts = [count for name, count in report["full_architecture_parameter_counts"].items() if name.startswith("monomial_")]
    assert min(counts) == max(counts)
    (ROOT / "experiments/results/monomial_production_audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print({"maxima": {name: row["maximums"] for name, row in report["isolated"].items()},
           "reversal": report["receiver_reversal"], "dense_attention": report["dense_attention"],
           "arm_parameters": report["full_architecture_parameter_counts"]}, flush=True)


if __name__ == "__main__":
    main()
