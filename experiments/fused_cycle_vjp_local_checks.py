import json
from pathlib import Path
from types import FunctionType, SimpleNamespace

import torch

from src.candidates.adaptive_overlap_cycle_phase import AdaptiveOverlapCyclePhase, solve_weighted_cycle
from src.candidates.fused_adaptive_overlap_cycle import _reduce_vjp_core


OUTPUT = Path(__file__).parent / "results" / "fused_cycle_vjp_local_checks.json"
SEED = 64281


def reduce_local(values, use_left, use_right):
    ap, an, bp, bn, cp, cn, fp, fn, ml, mi, mr, left_rhs, rhs, right_rhs = values
    a = torch.logaddexp(ap, an)
    b = torch.logaddexp(bp, bn)
    c = torch.logaddexp(cp, cn)
    f = torch.logaddexp(fp, fn)
    dl = torch.logaddexp(ml, torch.logaddexp(a, f))
    dr = torch.logaddexp(mr, torch.logaddexp(b, c))
    left = a + ml - dl
    right = b + mr - dr
    added_left = torch.logaddexp(left, 1.3862943611198906188 + ap + an - dl)
    added_right = torch.logaddexp(right, 1.3862943611198906188 + bp + bn - dr)
    mass = torch.logaddexp(mi, torch.where(use_left, added_left, -torch.inf))
    mass = torch.logaddexp(mass, torch.where(use_right, added_right, -torch.inf))
    ca, cb, cc = tuple((0.5 * (x - y)).tanh() for x, y in ((ap, an), (bp, bn), (cp, cn)))
    update = ((mi - mass).exp() * rhs
              - torch.where(use_left, left - mass, -torch.inf).exp() * ca * left_rhs
              - torch.where(use_right, right - mass, -torch.inf).exp() * cb * right_rhs)
    new_positive = torch.where(use_right, torch.logaddexp(bp + cn, bn + cp) - dr, bp)
    new_negative = torch.where(use_right, torch.logaddexp(bp + cp, bn + cn) - dr, bn)
    tape = tuple(torch.where(use_right, result, 0) for result in ((mr - dr).exp() * right_rhs,
                                                               (b - dr).exp() * cb, (c - dr).exp() * cc))
    return new_positive, new_negative, mass, update, *tape


def local_derivatives():
    environment = {"_log_sum": torch.logaddexp, "tl": SimpleNamespace(where=torch.where),
                   "libdevice": SimpleNamespace(exp=torch.exp, tanh=torch.tanh)}
    kernel_body = FunctionType(_reduce_vjp_core.fn.__code__, globals() | environment)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    records = []
    for dtype in (torch.float32, torch.float64):
        for log_span in (1, 150, 1500):
            data = -log_span * torch.rand(11, 512, generator=rng, dtype=dtype)
            rhs = torch.randn(3, 512, generator=rng, dtype=dtype)
            variables = tuple(value.requires_grad_() for value in (*data.unbind(), *rhs.unbind()))
            role = torch.arange(512)
            masks = (role % 2 == 0, (role // 2) % 2 == 0)
            output = reduce_local(variables, *masks)
            probes = torch.randn(7, 512, generator=rng, dtype=dtype)
            expected = torch.autograd.grad(output, variables, tuple(probes.unbind()))
            probes[4:] *= masks[1]
            with torch.no_grad():
                result = kernel_body(*variables, *masks, *probes.unbind())
                reordered = (*result[2:4], *result[:2], *result[4:])
                errors = [float(((a - b).abs() / (1 + a.abs())).max()) for a, b in zip(expected, reordered, strict=True)]
            assert max(errors) < (3e-4 if dtype == torch.float32 else 2e-12), (dtype, log_span, errors)
            records.append({"dtype": str(dtype), "log_span": log_span, "maximum_normalized_gradient_difference": max(errors)})
    return records


class CpuImplicitSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positive, negative, mass, ratios):
        solution = solve_weighted_cycle(positive, negative, mass, ratios)
        ctx.save_for_backward(positive, negative, mass, ratios, solution)
        return solution

    @staticmethod
    def backward(ctx, cotangent):
        p, n, m, ratio, primal, gradient = [value.double() for value in (*ctx.saved_tensors, cotangent)]
        logs = gradient.abs().log() - m
        top = logs.amax(dim=-1, keepdim=True)
        scale = torch.where(top.isfinite(), top, 0)
        dual = solve_weighted_cycle(p, n, m, gradient.sign() * (logs - scale).exp())
        next_dual, next_primal = dual.roll(-1, dims=-1), primal.roll(-1, dims=-1)
        p_bar = -(p + scale).exp() * (dual + next_dual) * (primal + next_primal)
        n_bar = -(n + scale).exp() * (dual - next_dual) * (primal - next_primal)
        ratio_bar = (m + scale).exp() * dual
        return tuple(v.float() for v in (p_bar, n_bar, ratio_bar * (ratio - primal), ratio_bar))


class CpuImplicitPhase(AdaptiveOverlapCyclePhase):
    def _phase_lift(self, weight, positive, negative, mass, ratio):
        primal = CpuImplicitSolve.apply(positive, negative, mass, ratio)
        successor = primal.roll(-1, dims=-1)
        return weight.exp() * torch.stack((primal + successor, primal - successor), dim=-1)


def implicit_counterexample():
    torch.manual_seed(0)
    models = [cls(width=8, geometry="adjacent") for cls in (AdaptiveOverlapCyclePhase, CpuImplicitPhase)]
    with torch.no_grad():
        models[0].readout.weight.normal_(0, 0.5)
        models[0].readout.bias.fill_(0.4)
    models[1].load_state_dict(models[0].state_dict())
    tokens = 259
    scale = 1e35
    states = torch.randn(5, tokens, 2)
    states[1, ::2] *= scale
    states[2, 1::2] *= scale
    states[3, 100:160] *= scale
    states[4] *= scale
    states.requires_grad_()
    cotangent = (torch.randn_like(states) / tokens, torch.ones(len(states)) / tokens)
    gradients = []
    for model in models:
        outputs = model(states)
        gradients.append(torch.autograd.grad(outputs, (states, *model.parameters()), cotangent))
    errors = [float(((a - b).abs() / (1 + a.abs())).max()) for a, b in zip(*gradients, strict=True)]
    assert errors[0] > 1 and all(bool(value.isfinite().all()) for group in gradients for value in group)
    return {"seed": 0, "dtype": str(states.dtype), "tokens": tokens, "extreme_radius_scale": scale,
            "maximum_normalized_input_vjp_error": errors[0], "maximum_normalized_parameter_vjp_error": max(errors[1:])}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing local audit evidence at {OUTPUT}")
    torch.set_num_threads(2)
    report = {"device": "cpu", "torch": torch.__version__, "local_schur_reverse": local_derivatives(),
              "implicit_cancellation_example": implicit_counterexample()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
