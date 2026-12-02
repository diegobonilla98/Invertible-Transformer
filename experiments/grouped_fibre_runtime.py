import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from experiments.grouped_moving_fibre_spline_checks import extreme_projection_rounding
from experiments.stage_b_grouped_fibre import CONFIG as STAGE_B
from experiments.stage_b_grouped_fibre import OUTPUT as STAGE_B_OUTPUT
from experiments.stage_b_grouped_fibre import TEACHER, held_out, random_sequences, train
from src.candidates.grouped_moving_fibre_spline import GroupedMovingFibreSpline
from src.evaluators.mathematics import examine


REFERENCE = "7523901"
SOURCE = "src/candidates/grouped_moving_fibre_spline.py"
OUTPUT = Path(__file__).parent / "results" / "grouped_fibre_runtime_cpu.json"


def reference_class():
    root = Path(__file__).resolve().parents[1]
    code = subprocess.check_output(("git", "show", f"{REFERENCE}:{SOURCE}"), cwd=root)
    scope = {"__name__": "grouped_fibre_reference"}
    exec(compile(code, f"{REFERENCE}:{SOURCE}", "exec"), scope)
    return scope["GroupedMovingFibreSpline"]


def models(reference, dtype, device="cpu", **settings):
    baseline = reference(**settings).to(device=device, dtype=dtype)
    with torch.no_grad():
        for name, parameter in baseline.named_parameters():
            if name != "shape":
                parameter.normal_(std=0.65)
    current = GroupedMovingFibreSpline(**settings).to(device=device, dtype=dtype)
    current.load_state_dict(baseline.state_dict())
    return baseline, current


def differentiable_values(model, x, direction, weight, ld_weight):
    tracked = x.detach().requires_grad_()
    transform = model if direction == 1 else model.inverse
    result, logdet = transform(tracked)
    objective = (result * weight).sum() + (logdet * ld_weight).sum()
    gradients = torch.autograd.grad(objective, (tracked, *model.parameters()))
    return (result, logdet, *gradients)


def parity(reference):
    cases = (
        ("aligned", (12, 5), False, 3, 5),
        ("ragged", (11, 5), True, 3, 5),
        ("mean", (11, 5), False, 3, 5),
        ("batched", (2, 3, 11, 5), True, 3, 5),
        ("noncontiguous", (12, 5), True, 3, 5),
        ("one_group", (5, 5), True, 7, 5),
        ("one_feature", (7, 1), True, 3, 5),
        ("zero_foreign_group", (5, 5), True, 3, 5),
        ("large_tail", (5, 5), True, 3, 5),
    )
    report = {}
    for label, shape, positional, group_size, bins in cases:
        baseline, optimized = models(reference, torch.float64, features=shape[-1], group_size=group_size,
                                     heads=3, width=5, bins=bins, positional=positional,
                                     mean_query=label == "mean", initial_a=1.6)
        x = torch.randn(shape, dtype=torch.float64)
        independent = torch.randn_like(x)
        if label == "noncontiguous":
            x = x.mT.contiguous().mT
            independent = independent.mT.contiguous().mT
        elif label == "zero_foreign_group":
            x[:group_size, 0].zero_()
        elif label == "large_tail":
            x[:group_size, 0] = x.new_tensor([1.0, 0.0, 0.0])
            x[0, 1] = 1e120
        weight = torch.randn_like(x)
        ld_weight = torch.randn(x.shape[:-2], dtype=x.dtype)
        branches = {}
        for sign, value in ((1, x), (-1, independent)):
            lhs = differentiable_values(baseline, value, sign, weight, ld_weight)
            rhs = differentiable_values(optimized, value, sign, weight, ld_weight)
            gaps = [(i - j).abs().max().item() for i, j in zip(lhs, rhs)]
            gradient_error = max((i - j).abs().max().item() / (1 + i.abs().max().item()) for i, j in zip(lhs[2:], rhs[2:]))
            assert max(gaps[:2]) < 5e-14 and gradient_error < 5e-13, (label, sign, gaps)
            branches[str(sign)] = {"output_max_abs": gaps[0], "logdet_max_abs": gaps[1],
                                   "input_gradient_max_abs": gaps[2], "parameter_gradient_max_abs": max(gaps[3:]),
                                   "gradient_max_relative": gradient_error, "output_elementwise_equal": torch.equal(lhs[0], rhs[0]),
                                   "logdet_elementwise_equal": torch.equal(lhs[1], rhs[1])}
        if len(shape) == 2:
            ambient = examine(optimized, x, independent)
            keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                    "inverse_logdet_error", "inverse_jacobian_product_error", "logdet_closure")
            branches["ambient"] = {key: ambient[key] for key in keys}
            assert max(branches["ambient"].values()) < 2e-11
        report[label] = branches
    return report


@torch.no_grad()
def dtypes(reference):
    report = {}
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        old, new = models(reference, torch.float64 if dtype == torch.float64 else torch.float32,
                          features=7, group_size=5, bins=7, heads=3, width=5, initial_a=1.6)
        report[str(dtype)] = []
        for amplitude in (0.01, 1, 100):
            x = (torch.randn(3, 27, 7) * amplitude).to(dtype)
            y_ref, ld_ref = old(x)
            y, ld = new(x)
            independent = torch.randn_like(x) * amplitude
            independent_ref, ild_ref = old.inverse(independent)
            independent_new, ild = new.inverse(independent)
            x_back, ld_back = new.inverse(y)
            y_back, _ = new(independent_new)
            output_gap = max((y_ref - y).abs().max().item(), (independent_ref - independent_new).abs().max().item())
            logdet_gap = max((ld_ref - ld).abs().max().item(), (ild_ref - ild).abs().max().item())
            assert output_gap == logdet_gap == 0, (dtype, amplitude, output_gap, logdet_gap)
            report[str(dtype)].append({"amplitude": amplitude, "output_both_directions_gap": output_gap,
                                       "logdet_both_directions_gap": logdet_gap,
                                       "forward_roundtrip_relative": float((x_back.double() - x.double()).norm() / x.double().norm()),
                                       "independent_roundtrip_relative": float((y_back.double() - independent.double()).norm() / independent.double().norm()),
                                       "logdet_closure": float((ld + ld_back).abs().max())})
    return report


def run_operation(model, x, operation):
    if operation == "forward_backward":
        model.zero_grad(set_to_none=True)
        y, logdet = model(x)
        (y.square().mean() + logdet.square().mean()).backward()
    else:
        with torch.no_grad():
            (model if operation == "forward" else model.inverse)(x)


def timing(old, new, x, operation):
    calls = 16
    runs = {"reference_ms": [], "optimized_ms": []}
    arms = (("reference_ms", old), ("optimized_ms", new))
    for _, model in arms:
        for _ in range(5):
            run_operation(model, x, operation)
    for repeat in range(5):
        for label, model in arms[::1 if repeat % 2 == 0 else -1]:
            started = time.perf_counter()
            for _ in range(calls):
                run_operation(model, x, operation)
            runs[label].append(1000 * (time.perf_counter() - started) / calls)
    result = {label: statistics.median(values) for label, values in runs.items()}
    return {**result, "speedup": result["reference_ms"] / result["optimized_ms"], "raw_ms": runs}


def allocation_traffic(model, x):
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as profiler:
        run_operation(model, x, "forward")
    events = profiler.events()
    return {"positive_self_allocation_bytes": sum(max(event.self_cpu_memory_usage, 0) for event in events),
            "aten_calls": sum(event.key.startswith("aten::") for event in events),
            "clone_calls": sum(event.key == "aten::clone" for event in events),
            "pad_calls": sum(event.key == "aten::pad" for event in events)}


def performance(reference):
    report = {}
    for label, shape, group_size, bins, width, positional in (
        ("stage_b", (80, 12, 3), 3, 4, 12, False),
        ("image_fibre", (80, 49, 16), 7, 8, 3, True),
        ("long_ragged", (8, 257, 32), 7, 8, 8, True),
        ("wider", (4, 1024, 64), 8, 8, 8, True),
    ):
        baseline, current = models(reference, torch.float32, features=shape[-1], group_size=group_size,
                                   bins=bins, width=width, positional=positional, initial_a=1.6)
        x = torch.randn(shape)
        with torch.no_grad():
            for old, new in ((baseline, current), (baseline.inverse, current.inverse)):
                reference_output, reference_logdet = old(x)
                current_output, current_logdet = new(x)
                assert torch.equal(reference_output, current_output) and torch.equal(reference_logdet, current_logdet), label
        report[label] = {"shape": shape, "group_size": group_size,
                         "allocation_traffic": {"reference": allocation_traffic(baseline, x), "optimized": allocation_traffic(current, x)}}
        for operation in ("forward", "inverse", "forward_backward"):
            report[label][operation] = timing(baseline, current, x, operation)
    return report


def stage_b_replay():
    raw = (STAGE_B_OUTPUT / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    pairs = [json.loads(row) for row in raw]
    originals = {row["seed"]: row for row in pairs if row["model"] == "full"}
    report = {}
    for seed, row in originals.items():
        x = random_sequences(STAGE_B["train_examples"], STAGE_B["tokens"], seed + 10000)
        target, target_ld = TEACHER(x)
        test = held_out(STAGE_B["tokens"], seed + 20000)
        transfer = held_out(STAGE_B["transfer_tokens"], seed + 30000)
        rerun = train("full", seed, x, target, target_ld, test, transfer)
        gap = max(abs(value - row[scope][key]) for scope in ("test", "double_length", "intervention")
                  for key, value in rerun[scope].items())
        assert gap < 5e-6, (seed, gap)
        report[str(seed)] = {"maximum_primary_metric_gap": gap}
    return report


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    baseline = reference_class()
    current_source = Path(__file__).resolve().parents[1] / SOURCE
    report = {"reference_head": REFERENCE, "optimized_source_sha256": hashlib.sha256(current_source.read_bytes()).hexdigest(),
              "torch": torch.__version__, "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
              "parity": parity(baseline), "dtypes": dtypes(baseline), "extreme_projection_rounding": extreme_projection_rounding(),
              "performance": performance(baseline), "original_stage_b_replay": stage_b_replay()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, result in report["performance"].items():
        print(key, {operation: round(result[operation]["speedup"], 3) for operation in ("forward", "inverse", "forward_backward")},
              result["allocation_traffic"])


if __name__ == "__main__":
    main()
