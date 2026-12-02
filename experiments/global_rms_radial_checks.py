import json
import math
from pathlib import Path
from time import perf_counter

import torch
from scipy.optimize import brentq

from src.candidates.global_rms_radial import GlobalRMSRadialTransport
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "global_rms_radial_checks.json"


def build(scope, conditional=True, features=2, positional=False, **configuration):
    model = GlobalRMSRadialTransport(features, heads=2, width=3, readout_scale=2 if conditional else 0,
                                    scope=scope, positional=positional, **configuration).double()
    with torch.no_grad():
        model.base_table.uniform_(-0.9, 0.9)
        if conditional:
            model.project.weight.uniform_(-1, 1)
            model.project.bias.uniform_(-0.4, 0.4)
            model.readout.weight.uniform_(-1, 1)
    return model


def state_for_radii(radii):
    radial = torch.tensor(radii, dtype=torch.float64)
    angles = 6 * torch.rand_like(radial)
    return (math.sqrt(2) * radial[:, None]) * torch.stack((angles.cos(), angles.sin()), dim=-1)


def reference(model, state, direction):
    per_sample = model.scope == "sample"
    radii = state.square().mean(dim=(-2, -1) if per_sample else (-1,), keepdim=True).sqrt()
    reported_radii = radii.flatten()
    if model.readout_scale > 0:
        if per_sample:
            gate = ((radii > model.lower) & (radii < model.upper)).double()
        else:
            fraction = ((radii - model.guard_lower) / (model.lower - model.guard_lower)).clamp(0, 1)
            gate = 3 * fraction**2 - 2 * fraction**3
        divisor = torch.where(radii > 0, radii, 1)
        descriptor = (state / divisor * gate).tanh()
        if model.positional:
            indices = 2 * math.pi * (torch.arange(len(state), dtype=state.dtype) + 0.5) / len(state)
            descriptor = torch.cat((descriptor, torch.stack((indices.sin(), indices.cos(), (2 * indices).sin(),
                                                            (2 * indices).cos()), dim=-1)), dim=-1)
        project = model.project.weight.tanh() / model.project.in_features**0.5
        fields = (descriptor @ project.T + model.project.bias.tanh()).tanh().reshape(
            len(state), 3, model.heads, model.width)
        query, key, value = fields.permute(1, 2, 0, 3).unbind()
        norm_query = query / (0.25 + torch.linalg.vector_norm(query, dim=-1, keepdim=True)**2).sqrt()
        norm_key = key / (0.25 + torch.linalg.vector_norm(key, dim=-1, keepdim=True)**2).sqrt()
        dense = 1 + 0.8 * (norm_query @ norm_key.transpose(-1, -2))
        context = (query + (dense / dense.sum(dim=-1, keepdim=True)) @ value).transpose(-3, -2).flatten(-2)
        if per_sample:
            context = context.mean(dim=0, keepdim=True)
        weight = model.readout_scale * model.readout.weight.tanh() / model.readout.in_features**0.5
        tables = model.base_table + context @ weight.T
    else:
        tables = model.base_table.expand(len(reported_radii), -1)
    output = state.clone()
    logdet = state.new_zeros(())
    for location, (radius, table) in enumerate(zip(reported_radii.tolist(), tables)):
        if not model.lower < radius < model.upper:
            continue
        step = (model.upper - model.lower) / model.bins
        responses = table.tanh()
        slopes = [1] + (1 + 0.5 * model.max_deviation * (responses - responses.mean())).tolist() + [1]

        def direct(t):
            selected = min(model.bins - 1, max(0, int((t - model.lower) / step)))
            local = (t - model.lower) - step * selected
            previous = sum(step * 0.5 * (left + right) for left, right in zip(slopes[:selected], slopes[1:selected + 1]))
            curvature = (slopes[selected + 1] - slopes[selected]) / step
            return (model.lower + previous + slopes[selected] * local + curvature * local**2 / 2,
                    slopes[selected] + curvature * local)

        if direction == 1:
            updated, slope = direct(radius)
        else:
            updated = brentq(lambda trial: direct(trial)[0] - radius, model.lower, model.upper, xtol=1e-14)
            slope = 1 / direct(updated)[1]
        if per_sample:
            output *= updated / radius
            group_size = state.numel()
        else:
            output[location] *= updated / radius
            group_size = model.features
        logdet += math.log(slope) + (group_size - 1) * math.log(updated / radius)
    return output, logdet


def errors(estimate, truth):
    return float((estimate - truth).abs().max().detach())


def sample_case(model, x, independent_y, gradients=False):
    transformed, forward_log = model(x)
    recovered, inverse_log = model.inverse(transformed)
    independent_x, independent_log_i = model.inverse(independent_y)
    loop_y, independent_log_f = model(independent_x)
    jf = jacobian(model, x)
    ji = jacobian(model.inverse, transformed)
    j_independent = jacobian(model.inverse, independent_y)
    forward_ad = torch.linalg.slogdet(jf)
    backward_ad = torch.linalg.slogdet(ji)
    independent_ad = torch.linalg.slogdet(j_independent)
    assert forward_ad.sign == backward_ad.sign == independent_ad.sign == 1
    fit_f, fit_log_f = reference(model, x, 1)
    fit_i, fit_log_i = reference(model, independent_y, -1)
    results = {"forward_then_inverse": errors(recovered, x), "inverse_then_forward": errors(loop_y, independent_y),
               "logdet_closure": max(errors(forward_log, -inverse_log), errors(independent_log_i, -independent_log_f)),
               "logdet_autograd": max(errors(forward_ad.logabsdet, forward_log), errors(backward_ad.logabsdet, inverse_log),
                                      errors(independent_ad.logabsdet, independent_log_i)),
               "jacobian_composition": errors(ji @ jf, torch.eye(x.numel(), dtype=x.dtype)),
               "dense_kernel_scalar_oracle_state": max(errors(fit_f, transformed), errors(fit_i, independent_x)),
               "dense_kernel_scalar_oracle_logdet": max(errors(fit_log_f, forward_log), errors(fit_log_i, independent_log_i))}
    assert max(results.values()) < 2e-11, results
    singular = torch.linalg.svdvals(jf)
    results.update(sigma_min=float(singular[-1]), sigma_max=float(singular[0]))
    if gradients:
        results["forward_gradients"] = directional_check(model, x, 1)
        results["inverse_gradients"] = directional_check(model, independent_y, -1)
        assert max(*results["forward_gradients"].values(), *results["inverse_gradients"].values()) < 5e-7
    batched_x = x.expand(2, 3, *x.shape)
    batched, batched_log = model(batched_x)
    assert errors(batched, transformed) < 1e-12 and errors(batched_log, forward_log) < 1e-12
    return results


def case_checks():
    x = state_for_radii((0.05, 0.09, 0.63, 1.36, 1.87, 4.33))
    y = state_for_radii((0.09, 0.30, 0.91, 1.7, 2.6, 3.8))
    results = {}
    for scope in ("sample", "token"):
        for conditional in (False, True):
            model = build(scope, conditional, positional=conditional)
            results[scope + ("_context" if conditional else "_unconditional")] = sample_case(model, x, y, True)
        identity = GlobalRMSRadialTransport(features=2, scope=scope).double()
        mapped, ld = identity(x)
        assert torch.equal(mapped, x) and ld == 0
        gradient = torch.autograd.grad(mapped.sum() + ld, identity.readout.weight)[0]
        assert gradient.abs().max() > 0 and torch.isfinite(gradient).all()
        results[scope + "_identity_readout_gradient"] = float(gradient.abs().max())
        single = build(scope, features=1)
        results[scope + "_one_scalar"] = sample_case(single, x.new_tensor([[0.7]]), x.new_tensor([[-2.2]]), True)
    return results


def context_checks():
    state = state_for_radii((0.77, 1.06, 1.58, 1.93, 2.03, 1.13))
    flipped = state.clone()
    flipped[-1] = -state[-1].flip(-1)
    scaled = state.clone()
    scaled[-1] = state[-1] * 1.4
    collar = state.clone()
    collar[-1] = 0.085 * state[-1] / state[-1].square().mean().sqrt()
    collar_moved = collar.clone()
    collar_moved[-1] *= 1.25
    results = {}
    for scope in ("sample", "token"):
        conditioned = build(scope)
        unconditional = build(scope, False)
        remote = errors(conditioned(state)[0][0], conditioned(flipped)[0][0])
        assert remote > 1e-6 and errors(unconditional(state)[0][0], unconditional(flipped)[0][0]) < 1e-12
        output, output_ld = conditioned(state)
        perm = torch.tensor([2, 4, 1, 5, 0, 3])
        permuted, permuted_ld = conditioned(state[perm])
        assert errors(permuted, output[perm]) < 1e-12 and errors(permuted_ld, output_ld) < 1e-12
        duplicated = state.repeat((3, 1))
        duplicate_output = conditioned(duplicated)[0]
        assert errors(duplicate_output, output.repeat((3, 1))) < 1e-12
        remote_jacobian = jacobian(conditioned, state)[:2, -2:]
        remote_rank = torch.linalg.matrix_rank(remote_jacobian, atol=1e-11)
        assert remote_rank == 1
        results[scope] = {"far_direction_intervention": remote, "remote_jacobian_rank": int(remote_rank),
                          "repeat_output_error": errors(duplicate_output, output.repeat((3, 1)))}
        if scope == "token":
            collar_jf = jacobian(conditioned, collar)
            polar_term = (collar_jf[:2, -2:] @ collar[-1] / collar[-1].norm()).norm()
            effects = errors(conditioned(collar)[0][0], conditioned(collar_moved)[0][0])
            assert effects > 1e-6 and polar_term > 1e-6
            assert errors(conditioned(state)[0][0], conditioned(scaled)[0][0]) < 1e-12
            assert torch.equal(conditioned(collar)[0][-1], collar[-1])
            results[scope].update(collar_donor_intervention=effects, collar_donor_radial_jacobian=float(polar_term))
    return results


def boundary_conditioning():
    results = {}
    for scope in ("sample", "token"):
        model = build(scope, positional=True)
        rows = []
        for radius in (0, model.guard_lower, model.lower, model.upper, 1e200):
            state = torch.full((5, 2), radius, dtype=torch.float64)
            assert torch.equal(model(state)[0], state) and model(state)[1] == 0
            assert torch.equal(jacobian(model, state), torch.eye(state.numel(), dtype=state.dtype))
        for tokens in (1, 3, 7, 19, 47):
            state = state_for_radii((0.07, 0.108, 0.35, 1.45, 2.0, 4.3) * math.ceil(tokens / 6))[:tokens]
            jf = jacobian(model, state)
            singular = torch.linalg.svdvals(jf)
            rows.append({"tokens": tokens, "min_singular": float(singular[-1]), "max_singular": float(singular[0]),
                         "condition_number": float(singular[0] / singular[-1])})
        results[scope] = {"all_boundary_jacobians_identity": True, "length_probes": rows}
    return results


def precision_checks():
    results = {}
    for scope in ("sample", "token"):
        network = build(scope)
        rng = torch.Generator().manual_seed(15185)
        state = torch.randn((8, 128, 2), generator=rng).mul(torch.linspace(0.13, 3, 8).view(-1, 1, 1))
        entry = {}
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            model = network.to(dtype)
            data = state.to(dtype)
            transformed, ld = model(data)
            recovered, ild = model.inverse(transformed)
            closure = errors(ld, -ild)
            reconstruction = errors(recovered.float(), data.float()) if dtype != torch.float64 else errors(recovered, data)
            assert torch.isfinite(ld).all() and torch.isfinite(ild).all() and reconstruction < 0.1
            entry[str(dtype)] = {"roundtrip_abs_max": reconstruction, "logdet_closure_abs_max": closure}
        results[scope] = entry
    return results


def latency_checks():
    results = {}
    for scope in ("sample", "token"):
        model = build(scope).float()
        rows = []
        for tokens in (128, 512, 2048):
            x = torch.randn(16, tokens, 2)
            with torch.no_grad():
                for _ in range(3):
                    model(x)
                start = perf_counter()
                for _ in range(20):
                    y, _ = model(x)
                forward = (perf_counter() - start) * 50
                start = perf_counter()
                for _ in range(20):
                    model.inverse(y)
                inverse = (perf_counter() - start) * 50
            rows.append({"tokens": tokens, "forward_ms": forward, "inverse_ms": inverse})
        results[scope] = rows
    return results


def main():
    torch.manual_seed(9581)
    torch.set_num_threads(2)
    result = {"seed": 9581, "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
              "case_checks": case_checks(), "context_checks": context_checks(),
              "boundary_conditioning": boundary_conditioning(), "precision": precision_checks(),
              "latency_cpu_batch16": latency_checks()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
