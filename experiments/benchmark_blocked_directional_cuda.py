import json
import subprocess
from pathlib import Path
from statistics import median

import torch

from src.candidates.blocked_directional_attention import blocked_ordered_remote_attention
from src.candidates.coherent_phase_ordered import ordered_remote_attention


OUTPUT = Path(__file__).parent / "results" / "benchmark_blocked_directional_cuda_v1.json"
BATCH, HEADS = 2, 2
WIDTHS = (8, 20, 32)
POSITIONS = (16, 128, 512, 2048)
SEED = 125762
WARMUP = 8
REPEATS = 4
ITERATIONS = 12
KERNELS = {"materialized": ordered_remote_attention, "blocked": blocked_ordered_remote_attention}


def _time_once(step):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start.record()
    for _ in range(ITERATIONS):
        step()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / ITERATIONS


def _peak_bytes(step):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak


def _operations(kernel, inputs, probe):
    def forward():
        with torch.no_grad():
            return kernel(*inputs)

    def forward_vjp():
        return torch.autograd.grad(kernel(*inputs), inputs, probe)

    return {"forward": forward, "forward_vjp": forward_vjp}


def _case(positions, width, generator):
    shape = (BATCH, HEADS, positions, width)
    inputs = tuple(torch.randn(shape, device="cuda", dtype=torch.float32, generator=generator, requires_grad=True)
                   for _ in range(3))
    probe = torch.randn(shape, device="cuda", dtype=torch.float32, generator=generator)
    steps = {name: _operations(kernel, inputs, probe) for name, kernel in KERNELS.items()}
    metrics = {name: {} for name in KERNELS}
    for operation in ("forward", "forward_vjp"):
        for variant in KERNELS:
            for _ in range(WARMUP):
                steps[variant][operation]()
        samples = {name: [] for name in KERNELS}
        for repeat in range(REPEATS):
            order = tuple(KERNELS) if repeat % 2 == 0 else tuple(reversed(KERNELS))
            for name in order:
                samples[name].append(_time_once(steps[name][operation]))
        for name in KERNELS:
            metrics[name][operation] = {"median_ms": median(samples[name]), "samples_ms": samples[name],
                                        "peak_additional_allocated_bytes": _peak_bytes(steps[name][operation])}
    before, after = (steps[name]["forward"]() for name in KERNELS)
    state_error = (before - after).abs().max().item()
    before_grad, after_grad = (steps[name]["forward_vjp"]() for name in KERNELS)
    gradient_error = max((x - y).abs().max().item() for x, y in zip(before_grad, after_grad))
    if max(state_error, gradient_error) >= 1e-5:
        raise AssertionError(f"FP32 CUDA parity failure for {shape}: state {state_error}, gradients {gradient_error}")
    return {"positions": positions, "width": width, "block_size": min(positions, width), "kernels": metrics,
            "max_absolute_state_error": state_error, "max_absolute_gradient_error": gradient_error}


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires CUDA")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    gpu = torch.cuda.get_device_properties(0)
    driver = subprocess.check_output(("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"),
                                     text=True).splitlines()[0].strip()
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    rows = []
    for positions in POSITIONS:
        for width in WIDTHS:
            row = _case(positions, width, generator)
            rows.append(row)
            print(positions, width, *(f"{v['forward']['median_ms']:.4f}/{v['forward_vjp']['median_ms']:.4f}"
                                     for v in row["kernels"].values()), flush=True)
    return {"gpu": gpu.name, "gpu_total_memory_bytes": gpu.total_memory, "driver": driver,
            "cuda": torch.version.cuda, "torch": torch.__version__, "tf32_allowed_for_matmul": torch.backends.cuda.matmul.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "dtype": "float32",
            "batch": BATCH, "heads": HEADS, "seed": SEED, "warmup": WARMUP, "repeats": REPEATS, "iterations": ITERATIONS,
            "timing": "Eager CUDA event time per invocation, synchronized and warmed. Forward uses no_grad. "
                      "Forward VJP includes a new graph and autograd.grad with one fixed output cotangent.",
            "memory": "Max allocated CUDA bytes minus pre-operation live baseline, including output and gradients "
                      "when present. The baseline includes the common inputs and cotangent.", "rows": rows}


if __name__ == "__main__":
    if OUTPUT.is_file():
        raise FileExistsError(OUTPUT)
    result = run()
    with OUTPUT.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
