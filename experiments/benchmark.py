import gc
import itertools
import json
import platform
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional

from src.architectures.fit import SequenceFlow
from src.baselines.coupling import AttentionCoupling
from src.candidates.fibre import GramFibre
from src.candidates.lorentz import LorentzAttention
from src.candidates.seed import GramCayley
from src.candidates.torus import TorusAttention


DEVICE = "cuda"
SEED = 20261202
TOKEN_COUNTS = (16, 64, 256, 1024, 4096)
FEATURE_COUNTS = (16, 64)
BATCH_SIZES = (1, 8)
HEADS = 4
CPU_THREADS = 2
WARMUP = 3
BURSTS = 5
CALLS_PER_BURST = 4
DEPTH_COUNTS = (4, 12)
DEPTH_SHAPE = (4, 1024, 64)
BENCHMARK_METHOD = {
    "forward": "inference mode with logdet included for reversible implementations",
    "inverse": "inference mode on independently sampled inputs with inverse logdet included",
    "forward_logdet_only": "explicit logdet on a fresh input, including its required statistics",
    "forward_backward": "forward, output-probe loss, per-coordinate logdet where applicable, and backward; no optimizer update",
    "peak_cuda_tensor_extra_mib": "PyTorch live tensor allocator peak above resident inputs and model in a distinct call, excluding non-Torch workspace",
    "wall": "host elapsed time per call averaged within each burst, with one synchronization per burst",
    "cuda_event": "elapsed device time per call averaged within each burst, including gaps between dispatched kernels",
}


class SelfAttention(nn.Module):
    def __init__(self, features, heads):
        super().__init__()
        self.qkv = nn.Linear(features, 3 * features)
        self.output = nn.Linear(features, features)
        self.heads = heads

    def forward(self, x):
        batch, tokens, features = x.shape
        queries, keys, values = self.qkv(x).reshape(
            batch, tokens, 3, self.heads, features // self.heads
        ).unbind(dim=2)
        y = functional.scaled_dot_product_attention(
            queries.transpose(1, 2), keys.transpose(1, 2), values.transpose(1, 2)
        )
        return self.output(y.transpose(1, 2).reshape(batch, tokens, features))


def gram_logdet(model, x):
    if isinstance(model, GramCayley):
        return x.new_zeros(x.shape[:-2])
    coordinates, _, unit_fraction = model._statistics(x)
    fraction = model.radial_limit * torch.tanh(model.radial_weight.to(x)) * coordinates[..., 0]
    return model._log_det(x, fraction, unit_fraction)


def timing(function, model, x, cuda):
    for _ in range(WARMUP):
        function()
    model.zero_grad(set_to_none=True)
    x.grad = None
    synchronize(cuda)
    wall_samples = []
    event_samples = []
    for _ in range(BURSTS):
        if cuda:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
        begin = time.perf_counter()
        if cuda:
            start_event.record()
        for _ in range(CALLS_PER_BURST):
            function()
        if cuda:
            end_event.record()
        synchronize(cuda)
        wall_samples.append(1000 * (time.perf_counter() - begin) / CALLS_PER_BURST)
        if cuda:
            event_samples.append(start_event.elapsed_time(end_event) / CALLS_PER_BURST)
    model.zero_grad(set_to_none=True)
    x.grad = None
    synchronize(cuda)
    peak_delta = None
    if cuda:
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        result = function()
        synchronize(cuda)
        peak_delta = (torch.cuda.max_memory_allocated() - before) / 1024**2
        del result
        model.zero_grad(set_to_none=True)
        x.grad = None
    return {
        "status": "ok",
        "wall_ms_median": statistics.median(wall_samples),
        "wall_ms_samples": wall_samples,
        "cuda_event_ms_median": statistics.median(event_samples) if cuda else None,
        "cuda_event_ms_samples": event_samples,
        "peak_cuda_tensor_extra_mib": peak_delta,
    }


def synchronize(cuda):
    if cuda:
        torch.cuda.synchronize()


def measure(function, model, x, cuda):
    try:
        return timing(function, model, x, cuda)
    except torch.OutOfMemoryError as error:
        failure = {"status": "out_of_memory", "error": str(error)}
    model.zero_grad(set_to_none=True)
    x.grad = None
    gc.collect()
    if cuda:
        torch.cuda.empty_cache()
    return failure


def attention_backend(forward):
    with torch.autograd.profiler.profile() as profile:
        forward()
    return sorted({
        event.name for event in profile.function_events
        if "aten::_scaled_dot_product_" in event.name
    })


def benchmark_one(name, model, batch, tokens, features, depth, device, profile_sdpa=None):
    generator = torch.Generator(device=device).manual_seed(SEED + 100000 * batch + 100 * tokens + features)
    shape = (batch, tokens, features)
    x = torch.randn(shape, device=device, generator=generator, requires_grad=True)
    y = torch.randn(shape, device=device, generator=generator)
    probe = torch.randn(shape, device=device, generator=generator)
    reversible = hasattr(model, "inverse")
    cuda = x.is_cuda

    @torch.inference_mode()
    def forward():
        return model(x)

    @torch.inference_mode()
    def inverse():
        return model.inverse(y)

    @torch.inference_mode()
    def logdet():
        return gram_logdet(model, x)

    def training():
        model.zero_grad(set_to_none=True)
        x.grad = None
        result = model(x)
        if reversible:
            output, log_abs_det = result
            loss = (output * probe).mean() + log_abs_det.mean() / (tokens * features)
        else:
            loss = (result * probe).mean()
        loss.backward()
        return loss

    measurements = {"forward": measure(forward, model, x, cuda)}
    if reversible:
        measurements["inverse"] = measure(inverse, model, x, cuda)
    if isinstance(model, (GramCayley, GramFibre)):
        with torch.inference_mode():
            torch.testing.assert_close(forward()[1], logdet())
        measurements["forward_logdet_only"] = measure(logdet, model, x, cuda)
    measurements["forward_backward"] = measure(training, model, x, cuda)
    kernels = []
    if profile_sdpa is None:
        profile_sdpa = name in ("self_attention", "attention_coupling", "torus_softmax")
    if profile_sdpa and measurements["forward"]["status"] == "ok":
        kernels = attention_backend(forward)
    return {
        "implementation": name,
        "tokens": tokens,
        "features": features,
        "batch": batch,
        "depth": depth,
        "learnable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "contains_logdet": reversible,
        "attention_operators_in_forward": kernels,
        "measurements": measurements,
    }


def benchmark_environment(device, heads):
    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_THREADS)
    requested_device = torch.device(device)
    cuda = requested_device.type == "cuda"
    if cuda:
        device_index = requested_device.index
        torch.cuda.set_device(torch.cuda.current_device() if device_index is None else device_index)
    return {
        "device": device,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "gpu_total_mib": torch.cuda.get_device_properties(device).total_memory / 1024**2 if cuda else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "dtype": "float32",
        "heads": heads,
        "seed": SEED,
        "warmup": WARMUP,
        "bursts": BURSTS,
        "calls_per_burst": CALLS_PER_BURST,
        "cpu_threads": CPU_THREADS,
    }


def run(device, batches, lengths, widths, depths):
    environment = benchmark_environment(device, HEADS)
    cases = list(itertools.product(batches, lengths, widths))
    order = random.Random(SEED)
    results = []
    for batch, tokens, width in cases:
        factories = [
            ("gram_cayley", lambda: GramCayley(width, HEADS)),
            ("gram_fibre", lambda: GramFibre(width, HEADS)),
            ("self_attention", lambda: SelfAttention(width, HEADS)),
            ("attention_coupling", lambda: AttentionCoupling(width, width, HEADS)),
            ("torus_softmax", lambda: TorusAttention(width, HEADS, width // HEADS)),
            ("torus_linear", lambda: TorusAttention(width, HEADS, width // HEADS, kernel="linear")),
            ("lorentz_linear", lambda: LorentzAttention(width, HEADS)),
        ]
        order.shuffle(factories)
        for name, factory in factories:
            model = factory().to(device)
            results.append(benchmark_one(name, model, batch, tokens, width, 1, device))
            del model
        print(f"{device} B={batch} N={tokens} D={width} complete", flush=True)
    batch, tokens, width = DEPTH_SHAPE
    for depth in depths:
        factories = (
            ("gram_cayley", lambda: GramCayley(width, HEADS)),
            ("gram_fibre", lambda: GramFibre(width, HEADS)),
            ("torus_linear", lambda: TorusAttention(width, HEADS, width // HEADS, kernel="linear")),
            ("lorentz_linear", lambda: LorentzAttention(width, HEADS)),
        )
        for name, factory in factories:
            model = SequenceFlow(width, factory, depth).to(device)
            results.append(benchmark_one(name, model, batch, tokens, width, depth, device))
            del model
        print(f"{device} B={batch} N={tokens} D={width} depth={depth} complete", flush=True)
    return {"environment": environment, "records": results}


def main():
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set DEVICE to cpu to run a CPU suite.")
    timestamp = datetime.now(timezone.utc)
    results = run(DEVICE, BATCH_SIZES, TOKEN_COUNTS, FEATURE_COUNTS, DEPTH_COUNTS)
    results["utc_started"] = timestamp.isoformat()
    results["utc_finished"] = datetime.now(timezone.utc).isoformat()
    results["method"] = BENCHMARK_METHOD
    directory = Path(__file__).parent / "results"
    directory.mkdir(exist_ok=True)
    output = directory / f"benchmark_{DEVICE}_{timestamp:%Y%m%dT%H%M%SZ}.json"
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(output, flush=True)


if __name__ == "__main__":
    main()
