import copy
import json
from pathlib import Path

import torch

from src.candidates.radial_pair import RadialPairAttention
from src.evaluators.mathematics import jacobian, relative_error


SEED = 20261202
OUTPUT = Path(__file__).parent / "results" / "radial_pair_checks.json"


def _totals(model, x):
    states = x.unflatten(-1, (model.heads, model.groups, model.group_size))
    totals = []
    tokens = x.shape[-2]
    for head in range(model.heads):
        pairs = tokens // 2
        indices = torch.arange(pairs, device=x.device)
        if model.topology == "adjacent":
            left, right = 2 * indices, 2 * indices + 1
        else:
            left, right = indices + (tokens + 1) // 2, indices
        left = (left + model.shift + head) % tokens
        right = (right + model.shift + head) % tokens
        a = states[..., left, head, :, :].square().sum(dim=-1)
        b = states[..., right, head, :, :].square().sum(dim=-1).roll(model.partner_feature_shift, dims=-1)
        totals.append(a + b)
    return torch.stack(totals, dim=-3)


def _check(model, x):
    model = model.double()
    independent = torch.randn_like(x)
    y, logdet = model(x)
    back, inverse_logdet = model.inverse(y)
    arbitrary_origin, _ = model.inverse(independent)
    arbitrary_output, _ = model(arbitrary_origin)
    jf = jacobian(model, x)
    jb = jacobian(model.inverse, y)
    ident = torch.eye(x.numel(), dtype=x.dtype)
    sign, direct = torch.linalg.slogdet(jf)
    backward_sign, backward_direct = torch.linalg.slogdet(jb)
    paired = _totals(model, x)
    tracked = x.detach().requires_grad_()
    mapped, tracked_logdet = model(tracked)
    target = mapped.mul(torch.randn_like(mapped)).mean() + tracked_logdet.mean()
    gradients = torch.autograd.grad(target, (tracked, *model.parameters()), allow_unused=True)
    assert sign == backward_sign == 1
    result = {
        "forward_relative_error": relative_error(back, x),
        "inverse_relative_error": relative_error(arbitrary_output, independent),
        "forward_logdet_error": float((logdet.detach() - direct).abs()),
        "inverse_logdet_error": float((inverse_logdet.detach() - backward_direct).abs()),
        "logdet_closure": float((logdet.detach() + inverse_logdet.detach()).abs()),
        "jacobian_product_error": relative_error(jb @ jf, ident),
        "pair_total_relative_error": relative_error(_totals(model, y), paired),
        "max_parameter_gradient": max((float(grad.abs().max()) for grad in gradients[1:] if grad is not None), default=0.0),
        "all_gradients_finite": all(grad is None or bool(grad.isfinite().all()) for grad in gradients),
    }
    assert max(value for name, value in result.items() if name.endswith("error") or name == "logdet_closure") < 1e-10
    assert result["all_gradients_finite"]
    return result


def _conditioning():
    base = RadialPairAttention(2, width=1, kernel="linear", positional=False, limit=0.8).double()
    with torch.no_grad():
        base.project.weight.zero_()
        base.project.bias.zero_()
        base.project.weight[-1, 0] = 1
        base.output.weight.zero_()
        base.output.bias.zero_()
        base.output.weight[0, -1] = 1
    probes = []
    for magnitude in (1, 8, 64, 512, 4096):
        x = torch.tensor([[magnitude, 0], [magnitude, 0], [0.5, 0], [0.2, 0.3]], dtype=torch.float64)
        row = {"magnitude": magnitude}
        for damping in (False, True):
            model = copy.deepcopy(base)
            model.damp_context = damping
            jf = jacobian(model, x)
            row["damped" if damping else "undamped"] = {
                "remote_partial": float(jf[0, 4]),
                "jacobian_condition": float(torch.linalg.cond(jf)),
            }
        probes.append(row)
    assert probes[-1]["undamped"]["remote_partial"] > 50
    assert probes[-1]["undamped"]["jacobian_condition"] > 1e4
    assert all(probe["damped"]["jacobian_condition"] < 2 for probe in probes)
    return probes


def _precision():
    model = RadialPairAttention(6, group_size=2, kernel="linear", topology="bipartite", partner_feature_shift=1)
    results = {}
    with torch.no_grad():
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.randn(4, 17, 6, dtype=dtype)
            y, determinant = model(x)
            recovered, inverse_det = model.inverse(y)
            results[str(dtype)] = {
                "roundtrip_relative_error": relative_error(recovered.float(), x.float()),
                "max_logdet_closure": float((determinant + inverse_det).abs().max()),
            }
            assert results[str(dtype)]["roundtrip_relative_error"] < 0.02
    return results


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    even = torch.randn(6, 4, dtype=torch.float64)
    odd = torch.randn(5, 6, dtype=torch.float64)
    odd[0, :2] = 0
    tests = {
        "even_adjacent_two_heads": _check(RadialPairAttention(4, heads=2), even),
        "odd_bipartite_shift": _check(RadialPairAttention(
            6, group_size=2, topology="bipartite", partner_feature_shift=1, shift=2, kernel="linear"
        ), odd),
        "zero": _check(RadialPairAttention(4), torch.zeros_like(even)),
        "singleton": _check(RadialPairAttention(6), odd[:1]),
        "scalar_groups": _check(RadialPairAttention(4, heads=4, kernel="linear"), even[:3]),
    }
    conditioning = _conditioning()
    precision = _precision()
    result = {"seed": SEED, "exact_checks": tests, "conditioning": conditioning, "precision": precision}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, conditioning, precision)


if __name__ == "__main__":
    main()
