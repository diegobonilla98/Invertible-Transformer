import gc
import json
import time
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_overlap_cycle_cuda import MODELS, SHAPES, build
from src.architectures.captured_phase_graph import CapturedPhaseGraph


OUTPUT = Path(__file__).parent / "results" / "benchmark_overlap_cycle_capture_cuda_v1.json"
CASES = [((16, 32, 2), names) for names in (("cycle_single", 1), ("coupling_single", 1))]
CASES.extend((shape, spec) for shape in (SHAPES[0], SHAPES[1], SHAPES[3], SHAPES[5]) for spec in MODELS[2:])
TOLERANCE = {"state": 1e-6, "logdet": 1e-5, "vjp_scaled": 1e-5}


def abs_difference(first, second):
    return float((first.detach() - second.detach()).abs().max())


def paired_values(expected, actual):
    return {"state_max": abs_difference(expected[0], actual[0]), "logdet_max": abs_difference(expected[1], actual[1])}


def normalized_difference(first, second):
    scale = max(float(first.detach().abs().max()), float(second.detach().abs().max()), 1)
    return abs_difference(first, second) / scale


def gradients(eager, replayed, first_input, second_input, state_probe, det_probe, parameters, include_state=True):
    expected_value, expected_ld = eager(first_input)
    observed_value, observed_ld = replayed(second_input)
    expected = (expected_value, expected_ld)
    actual = (observed_value, observed_ld)
    if include_state:
        expected_grad = torch.autograd.grad(expected, (first_input, *parameters), (state_probe, det_probe))
        actual_grad = torch.autograd.grad(actual, (second_input, *parameters), (state_probe, det_probe))
    else:
        expected_grad = torch.autograd.grad(expected_ld, (first_input, *parameters), det_probe)
        actual_grad = torch.autograd.grad(observed_ld, (second_input, *parameters), det_probe)
    return {"state_gradient_max": abs_difference(expected_grad[0], actual_grad[0]),
            "parameter_gradient_max": max(abs_difference(a, b) for a, b in zip(expected_grad[1:], actual_grad[1:])),
            "maximum_per_tensor_scaled_gradient_error": max(normalized_difference(a, b) for a, b in zip(expected_grad, actual_grad))}


def numerical(model, graph, x, y, random):
    parameters = tuple(model.parameters())
    statistics = {}
    with torch.no_grad():
        eager_y, eager_ld = model(x)
        replay_y, replay_ld = graph(x)
        eager_x, eager_inverse_ld = model.inverse(y)
        replay_x, replay_inverse_ld = graph.inverse(y)
        recon_x, recon_inverse_ld = graph.inverse(replay_y)
        recon_y, recon_forward_ld = graph(replay_x)
        statistics["forward"] = paired_values((eager_y, eager_ld), (replay_y, replay_ld))
        statistics["inverse"] = paired_values((eager_x, eager_inverse_ld), (replay_x, replay_inverse_ld))
        statistics["roundtrip"] = {"x_max": abs_difference(x, recon_x), "independent_y_max": abs_difference(y, recon_y),
                                   "forward_logdet_closure_max": float((replay_ld + recon_inverse_ld).abs().max()),
                                   "inverse_logdet_closure_max": float((replay_inverse_ld + recon_forward_ld).abs().max())}
        before, before_ld = graph(x)
        after = (before.clone(), before_ld.clone())
        graph(y)
        statistics["prior_output_retention"] = paired_values(after, (before, before_ld))
        odd_batch = y[:max(1, y.shape[0] - 1), :-1, :].contiguous()
        statistics["unsupported_shape_eager_fallback"] = paired_values(model.inverse(odd_batch), graph.inverse(odd_batch))
    for label, eager, replayed, value in (("forward_vjp", model, graph, x), ("inverse_vjp", model.inverse, graph.inverse, y)):
        state_probe = torch.randn(value.shape, generator=random, device=value.device)
        det_probe = torch.randn(value.shape[:-2], generator=random, device=value.device)
        first = value.detach().clone().requires_grad_()
        second = value.detach().clone().requires_grad_()
        statistics[label] = gradients(eager, replayed, first, second, state_probe, det_probe, parameters)
    for kind in ("forward", "inverse", "prior_output_retention", "unsupported_shape_eager_fallback"):
        assert statistics[kind]["state_max"] < TOLERANCE["state"] and statistics[kind]["logdet_max"] < TOLERANCE["logdet"]
    for kind in ("forward_vjp", "inverse_vjp"):
        assert statistics[kind]["maximum_per_tensor_scaled_gradient_error"] < TOLERANCE["vjp_scaled"], (kind, statistics[kind])
    return statistics


def allocation(device):
    return torch.cuda.memory_allocated(device) / 1024**2, torch.cuda.memory_reserved(device) / 1024**2


def compare(name, depth, shape):
    device = torch.device("cuda")
    torch.manual_seed(90443)
    random = torch.Generator(device=device).manual_seed(91129)
    model = build(name, shape[-1], depth).to(device)
    x, y = [torch.randn(shape, generator=random, device=device) for _ in range(2)]
    eager = benchmark_one(name, model, *shape, depth, device, profile_sdpa=False)
    before_allocated, before_reserved = allocation(device)
    start = time.perf_counter()
    graph = CapturedPhaseGraph(model).prepare(x, capture_backward=True)
    setup = time.perf_counter() - start
    after_allocated, after_reserved = allocation(device)
    verified = numerical(model, graph, x, y, random)
    replay = benchmark_one(name, graph, *shape, depth, device, profile_sdpa=False)
    ratio = {key: eager["measurements"][key]["wall_ms_median"] / replay["measurements"][key]["wall_ms_median"]
             for key in ("forward", "inverse", "forward_backward")
             if eager["measurements"][key]["status"] == replay["measurements"][key]["status"] == "ok"}
    graph.release()
    torch.cuda.synchronize(device)
    return {"name": name, "depth": depth, "shape": list(shape), "eager": eager, "replay": replay, "speedup_wall": ratio,
            "capture_seconds": setup, "resident_graph_allocator_delta_mib": after_allocated - before_allocated,
            "resident_graph_reserved_delta_mib": after_reserved - before_reserved, "numerical": verified}


def audit_delayed_and_logdet():
    model = build("cycle_single", 2, 1).cuda()
    random = torch.Generator(device="cuda").manual_seed(38143)
    x, y = [torch.randn(3, 32, 2, generator=random, device="cuda").requires_grad_() for _ in range(2)]
    detector = CapturedPhaseGraph(model).prepare(x, capture_backward=True, backward_outputs="logdet")
    parameters = tuple(model.parameters())
    dprobe = torch.randn(x.shape[:-2], generator=random, device=x.device)
    likelihood_test = gradients(model.inverse, detector.inverse, x, x.detach().clone().requires_grad_(),
                                torch.zeros_like(x), dprobe, parameters, include_state=False)
    assert likelihood_test["maximum_per_tensor_scaled_gradient_error"] < TOLERANCE["vjp_scaled"]
    detector.release()

    graph = CapturedPhaseGraph(model).prepare(x, capture_backward=True)
    values, logdet = graph(x)
    values_y, logdet_y = graph(y)
    expected_x, expected_ld_x = model(x)
    expected_y, expected_ld_y = model(y)
    measured = (values.square().sum() + logdet.square().sum() + values_y.tanh().sum() + logdet_y.tanh().sum()) / x.numel()
    expected = (expected_x.square().sum() + expected_ld_x.square().sum() + expected_y.tanh().sum() + expected_ld_y.tanh().sum()) / x.numel()
    grads1 = torch.autograd.grad(measured, (x, y, *parameters))
    grads2 = torch.autograd.grad(expected, (x, y, *parameters))
    delayed_difference = max(abs_difference(a, b) for a, b in zip(grads1, grads2))

    def higher_autodiff(function, value):
        state, ld = function(value)
        loss = (state.square().sum() + ld.square().sum()) / value.numel()
        first, = torch.autograd.grad(loss, (value,), create_graph=True)
        second, = torch.autograd.grad(first.square().sum(), (value,))
        return second

    higher_difference = abs_difference(higher_autodiff(model, x), higher_autodiff(graph, x))
    assert delayed_difference < TOLERANCE["vjp_scaled"] and higher_difference < TOLERANCE["vjp_scaled"]
    graph.release()
    return {"multiple_pending_forward_vjp_max": delayed_difference, "higher_derivative_eager_recompute_max": higher_difference,
            "captured_logdet_only_vjp": likelihood_test}


def main():
    torch.set_num_threads(2)
    environment = benchmark_environment("cuda", 2)
    extra_checks = audit_delayed_and_logdet()
    rows = []
    scope = ("Static-shape GPU-resident forward and independent inverse compared with eager; value outputs are owned by the caller. "
             "Training latency runs one differentiable call with both output cotangents and excludes the optimizer. "
             "The VJP graph recomputes from the saved input.")
    for shape, (name, depth) in CASES:
        try:
            row = compare(name, depth, shape)
        except torch.OutOfMemoryError as failure:
            row = {"name": name, "depth": depth, "shape": list(shape), "status": "out_of_memory", "error": str(failure)}
        rows.append(row)
        print(name, shape, row.get("speedup_wall", row.get("status")), flush=True)
        result = {"environment": environment, "scope": scope, "fixed_shape_behavior": extra_checks, "records": rows}
        OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        gc.collect()
        torch.cuda.empty_cache()
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
