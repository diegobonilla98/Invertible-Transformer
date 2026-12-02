import copy
import gc
import json
import statistics
import time
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment
from experiments.benchmark_overlap_cycle_cuda import MODELS, build
from experiments.captured_flow_update import CapturedFlowUpdate, apply_training_update
from src.baselines.coupling import AttentionCoupling


OUTPUT = Path(__file__).parent / "results" / "benchmark_overlap_cycle_updates_cuda_v1.json"
SHAPES = ((16, 32, 2), (8, 512, 2), (4, 4096, 2))
COMPARE_STEPS = 5
WARMUP = 2
REPEATS = 4
CALLS = 3


def abs_difference(first, second):
    return float((first.detach() - second.detach()).abs().max())


def parameter_errors(first, second):
    absolute, effective = [], []
    for (name, a), b in zip(first.named_parameters(), second.parameters()):
        diff = (a - b).detach()
        absolute.append(float(diff.abs().max()))
        if name.endswith(".mixer.project.bias"):
            part = first.get_submodule(name.removesuffix(".project.bias"))
            if isinstance(part, AttentionCoupling) and part.kernel == "softmax":
                query, _, value = diff.chunk(3)
                diff = torch.cat((query, value))
        effective.append(float(diff.abs().max()))
    return max(absolute), max(effective)


def timing(function, batches):
    for batch in batches[:WARMUP]:
        function(batch)
    torch.cuda.synchronize()
    elapsed, run = [], []
    for _ in range(REPEATS):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start = time.perf_counter()
        begin.record()
        for batch in batches:
            function(batch)
        end.record()
        torch.cuda.synchronize()
        elapsed.append(1000 * (time.perf_counter() - start) / len(batches))
        run.append(begin.elapsed_time(end) / len(batches))
    return {"wall_ms_median": statistics.median(elapsed), "device_ms_median": statistics.median(run),
            "wall_ms_samples": elapsed, "device_ms_samples": run}


def compare(name, depth, shape, reverse_timing):
    device = torch.device("cuda")
    torch.manual_seed(91772)
    original = build(name, shape[-1], depth).to(device)
    cloned = copy.deepcopy(original)
    rng = torch.Generator(device=device).manual_seed(92041)
    inputs = torch.randn((COMPARE_STEPS + CALLS + 2, *shape), generator=rng, device=device)
    dimension = shape[-2] * shape[-1]
    optimizer = torch.optim.AdamW(original.parameters(), lr=1e-3, weight_decay=1e-4, capturable=True)

    def eager_step(state):
        optimizer.zero_grad(set_to_none=True)
        return apply_training_update(original, optimizer, state, dimension)

    allocated_before = torch.cuda.memory_allocated(device)
    captured = CapturedFlowUpdate(cloned, inputs[0], lr=1e-3, weight_decay=1e-4, dimension=dimension)
    allocated_delta = (torch.cuda.memory_allocated(device) - allocated_before) / 1024**2
    states, errors, loss_errors = [], [], []
    for batch in inputs[1:COMPARE_STEPS + 1]:
        expected = eager_step(batch)
        actual = captured(batch)
        torch.cuda.synchronize(device)
        loss_errors.append(abs_difference(expected, actual))
        absolute, effective = parameter_errors(original, cloned)
        errors.append(absolute)
        states.append(effective)
    timeline = sorted({int(item["step"].item()) for item in captured.optimizer.state.values()})
    assert timeline == [COMPARE_STEPS]
    with torch.no_grad():
        eager_y, eager_ld = original(inputs[-1])
        cloned_y, cloned_ld = cloned(inputs[-1])
        state_error = abs_difference(eager_y, cloned_y)
        det_error = abs_difference(eager_ld, cloned_ld)
    assert max(loss_errors) < 3e-5
    assert max(states) < 0.002 and state_error < 0.002
    timing_calls = (("eager", eager_step), ("graph_update", captured))
    if reverse_timing:
        timing_calls = timing_calls[::-1]
    times = {key: timing(function, inputs[COMPARE_STEPS + 1:COMPARE_STEPS + 1 + CALLS]) for key, function in timing_calls}
    speedup = times["eager"]["wall_ms_median"] / times["graph_update"]["wall_ms_median"]
    return {"name": name, "depth": depth, "shape": list(shape), "loss_absolute_error": loss_errors,
            "parameter_max_absolute_error": errors, "effective_parameter_max_absolute_error": states,
            "heldout_state_absolute_error": state_error, "heldout_logdet_absolute_error": det_error,
            "captured_optimizer_steps": timeline, "capture_setup_seconds": captured.setup_seconds,
            "capture_resident_delta_mib": allocated_delta, "timing": times, "wall_speedup": speedup}


def main():
    torch.set_num_threads(2)
    environment = benchmark_environment("cuda", 2)
    rows = []
    description = ("Complete fixed-shape flow update with standard normal base, exact per-state logdet, gradient clipping and AdamW. "
                   "Both eager and capture paths use the same capturable optimizer, update order and initial state. "
                   "Replay time includes copying the input to the keyed graph buffer.")
    for index, shape in enumerate(SHAPES):
        for name, depth in MODELS[2:]:
            try:
                row = compare(name, depth, shape, index % 2 == 1)
            except torch.OutOfMemoryError as failure:
                row = {"name": name, "depth": depth, "shape": list(shape), "status": "out_of_memory", "error": str(failure)}
            rows.append(row)
            report = {"environment": environment, "description": description, "calls_per_repeat": CALLS,
                      "repeats": REPEATS, "records": rows}
            OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            print(name, shape, row.get("wall_speedup", row.get("status")), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
