import json
import math
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.experimental.gluon._runtime import GluonASTSource

from src.architectures.fused_walsh import _batch_layout, _geometry, _shuffle_walsh_kernel, _walsh_kernel, fused_walsh
from src.candidates import carrier_triangular_banded as carrier
from src.candidates.carrier_triangular_banded import padded_walsh, walsh_matrix


CPU_OUTPUT = Path(__file__).parent / "results" / "fused_walsh_checks_cpu.json"
CUDA_OUTPUT = Path(__file__).parent / "results" / "fused_walsh_checks_cuda.json"
INTERPRETER_OUTPUT = Path(__file__).parent / "results" / "fused_walsh_checks_interpreter.json"
SEED = 86569
RUN_CUDA = False
CUDA_SHAPES = ((64, 2, 24, 16), (64, 4, 24, 18), (16, 2, 98, 16), (4, 2, 256, 24),
               (2, 4, 512, 24), (2, 2, 1024, 16), (1, 2, 2048, 24))


def relative_max(left, right):
    return float((left - right).abs().max() / max(float(right.abs().max()), 1e-12))


def dense_map(matrix, values):
    return matrix @ values


def functorch_check(device):
    gen = torch.Generator(device=device).manual_seed(SEED + 239)
    sample = torch.randn(4, 7, 3, generator=gen, dtype=torch.float64, device=device)
    direction = torch.randn(sample.shape, generator=gen, dtype=sample.dtype, device=device)
    matrix = walsh_matrix(7).to(sample)
    expected = dense_map(matrix, sample)
    observed, jvp = torch.func.jvp(fused_walsh, (sample,), (direction,))
    _, vjp = torch.func.vjp(fused_walsh, sample)
    vmap = torch.func.vmap(fused_walsh)(sample)
    explicit = torch.func.jacrev(fused_walsh)(sample[0])
    direct = torch.func.jacrev(lambda arr: dense_map(matrix, arr))(sample[0])
    errors = {
        "state": relative_max(observed, expected), "jvp": relative_max(jvp, dense_map(matrix, direction)),
        "vjp": relative_max(vjp(direction)[0], dense_map(matrix, direction)),
        "vmap": relative_max(vmap, expected), "jacrev": relative_max(explicit, direct),
    }
    assert max(errors.values()) < 2e-15
    return errors


def states(device, dtype):
    generator = torch.Generator(device=device).manual_seed(SEED)
    options = dict(generator=generator, dtype=dtype, device=device)
    return [
        ("matrix", torch.randn(3, 5, **options)),
        ("contiguous", torch.randn(2, 3, 24, 18, **options)),
        ("head_stride", torch.randn(4, 49, 3, 9, **options).transpose(1, 2)),
        ("feature_stride", torch.randn(2, 2, 97, 30, **options)[..., 1::2]),
        ("broadcast_stride", torch.randn(3, 1, 129, 10, **options).expand(-1, 3, -1, -1)),
        ("five_axes", torch.randn(2, 3, 7, 2, 8, **options).transpose(2, 3)),
        ("long_ragged", torch.randn(3, 519, 7, **options)),
        ("two_thousand", torch.randn(1, 2048, 5, **options)),
        ("beyond_kernel", torch.randn(1, 2049, 3, **options)),
    ]


def check_shapes(device, dtype):
    generator = torch.Generator(device=device).manual_seed(SEED + 220)
    records = []
    tolerance = {torch.float64: 4e-15, torch.float32: 1e-6, torch.float16: 0.0030, torch.bfloat16: 0.023}[dtype]
    for label, x in states(device, dtype):
        x.requires_grad_()
        cotangent = torch.randn(x.shape, generator=generator, device=device, dtype=dtype)
        actual = fused_walsh(x)
        gradient = torch.autograd.grad(actual, x, cotangent)[0]
        if x.shape[-2] <= 129:
            matrix = walsh_matrix(x.shape[-2]).to(device=device)
            expected = (matrix @ x.detach().double()).to(dtype)
            expected_gradient = (matrix @ cotangent.double()).to(dtype)
        else:
            expected = padded_walsh(x.detach().double()).to(dtype)
            expected_gradient = padded_walsh(cotangent.double()).to(dtype)
        state_error, gradient_error = relative_max(actual.detach(), expected), relative_max(gradient, expected_gradient)
        on_kernel = actual.grad_fn.__class__.__name__ == "_FusedWalshBackward"
        assert on_kernel == (device == "cuda" and x.shape[-2] <= 2048)
        assert max(state_error, gradient_error) <= tolerance
        records.append({"label": label, "shape": list(x.shape), "stride": list(x.stride()),
                        "custom_backward": on_kernel, "state_relative_max": state_error,
                        "backward_relative_max": gradient_error})
    for shape in ((0, 3), (2, 7, 0), (0, 3, 2), (1, 12)):
        x = torch.empty(shape, device=device, dtype=dtype)
        y = fused_walsh(x)
        assert y.shape == x.shape and y.dtype == x.dtype and y.numel() == x.numel()
        if shape == (1, 12):
            x.fill_(1)
            assert torch.equal(fused_walsh(x), x)
    return records


def offline_case(length, channels, use_shuffle, dtype):
    stages, block_n, block_c, warps = _geometry(length, channels)
    kernel = _shuffle_walsh_kernel if use_shuffle else _walsh_kernel
    builder = GluonASTSource if use_shuffle else ASTSource
    args = {"length": length, "channels": channels, "inner_batch": 2, "stride_a": 2 * length * channels,
            "stride_b": channels, "stride_n": 2 * channels, "stride_c": 1,
            "channel_groups": triton.cdiv(channels, block_c), "block_n": block_n,
            "block_c": block_c, "stages": stages, "normalizer": 1 / math.sqrt(block_n)}
    if use_shuffle:
        args["warps"] = warps
    sig = {p: f"*{dtype}" if p in ("source", "output") else "constexpr" for p in kernel.arg_names}
    complete = triton.compile(builder(kernel, sig, constexprs=args), target=GPUTarget("cuda", 89, 32),
                              options={"num_warps": warps, "enable_fp_fusion": False})
    ptx = complete.asm["ptx"]
    return {"length": length, "channels": channels, "dtype": dtype, "warp_shuffle": use_shuffle,
            "shared_bytes": complete.metadata.shared, "ptx_bytes": len(ptx),
            "warp_shuffle_instructions": ptx.count("shfl."), "barrier_instructions": ptx.count("bar.sync")}


def cpu_audit():
    cases = ((3, 9, True, "fp32"), (24, 16, True, "fp32"), (24, 18, True, "fp16"),
             (24, 18, True, "bf16"), (24, 9, False, "fp64"), (49, 24, False, "fp32"),
             (98, 16, False, "fp32"), (256, 24, False, "fp32"), (519, 7, False, "fp16"),
             (1024, 16, False, "fp32"), (2048, 5, False, "fp32"))
    dtypes = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
    return {"scope": "CPU eager fallback and offline CUDA compiler evidence. No CUDA execution.",
            "fallback": {str(dtype): check_shapes("cpu", dtype) for dtype in dtypes},
            "tensor_function_transforms": functorch_check("cpu"),
            "offline_sm89": [offline_case(*case) for case in cases]}


def interpreter_audit():
    generator = torch.Generator().manual_seed(SEED + 677)
    evidence = []
    for length in (3, 24, 49, 98, 129, 513, 2048):
        x = torch.randn(2, length, 3, 7, generator=generator).transpose(1, 2)
        source, count, inner, stride_a, stride_b = _batch_layout(x)
        channels = x.shape[-1]
        stages, block_n, block_c, warps = _geometry(length, channels)
        groups = triton.cdiv(channels, block_c)
        result = x.new_empty(x.shape)
        _walsh_kernel[(count * groups,)](
            source, result, length, channels, inner, stride_a, stride_b, source.stride(-2), source.stride(-1),
            groups, block_n, block_c, stages, 1 / math.sqrt(block_n), num_warps=warps, enable_fp_fusion=False,
        )
        reference = padded_walsh(x)
        error = relative_max(result, reference)
        assert error < 1e-6
        evidence.append({"length": length, "reference_relative_max": error})
    return {"scope": "Triton standard kernel interpreter on CPU, strided batch inputs. No CUDA execution.",
            "seed": SEED + 677, "parity": evidence}


def capture(operation, count=120, repeats=7):
    for _ in range(3):
        values = operation()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        values = operation()
    graph.replay()
    stats = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        end.synchronize()
        stats.append(start.elapsed_time(end) * 1000 / count)
    live = values if isinstance(values, tuple) else (values,)
    assert all(v.isfinite().all() for v in live)
    return {"median_us": median(stats), "repeats_us": stats}


def cuda_timings():
    generator = torch.Generator(device="cuda").manual_seed(SEED + 200)
    rows = []
    for shape in CUDA_SHAPES:
        values = torch.randn(shape, generator=generator, device="cuda").requires_grad_()
        weights = torch.randn(shape, generator=generator, device="cuda")
        algorithms = {"kernel": fused_walsh, "eager_butterfly": padded_walsh}
        if shape[-2] <= 256:
            matrix = walsh_matrix(shape[-2]).to(values)
            algorithms["cached_dense"] = lambda x: matrix @ x
        timing = {}
        for label, transform in algorithms.items():
            def forward():
                with torch.no_grad():
                    return transform(values)

            def backward():
                output = transform(values)
                return torch.autograd.grad(output, values, weights)

            timing[label] = {"forward": capture(forward), "forward_backward": capture(backward)}
        rows.append({"shape": list(shape), "timings": timing})
    return rows


def carrier_parity():
    torch.manual_seed(SEED + 307)
    model = carrier.CarrierTriangularBandedTransport(16, mode="carrier_adaptive", dense_limit=0,
                                                    bands=4, heads=2, width=8, bins=6).to(device="cuda")
    with torch.no_grad():
        model.flow.projection.weight.normal_(0, 0.4)
        model.flow.readout.weight.normal_(0, 0.4)
        model.flow.base_table.normal_(0, 0.2)
    generator = torch.Generator(device="cuda").manual_seed(SEED + 307)
    state = torch.randn(4, 49, 16, generator=generator, device="cuda").requires_grad_()
    cotangent = torch.randn(state.shape, generator=generator, device="cuda")
    parameters = tuple(model.parameters())
    target = torch.randn(state.shape, generator=generator, device="cuda")
    records = []
    for method, point in ((model, state), (model.inverse, target.requires_grad_())):
        before, before_ld = method(point)
        gradients = torch.autograd.grad((before * cotangent).mean() + before_ld.mean() / 100, (point, *parameters))
        with patch.object(carrier, "padded_walsh", fused_walsh):
            after, after_ld = method(point)
            updated = torch.autograd.grad((after * cotangent).mean() + after_ld.mean() / 100, (point, *parameters))
        errors = {"state_relative_max": relative_max(after.detach(), before.detach()),
                  "logdet_absolute_max": float((after_ld - before_ld).abs().max().detach()),
                  "input_gradient_relative_max": relative_max(updated[0], gradients[0]),
                  "parameter_gradient_relative_max": max(relative_max(a, b) for a, b in zip(updated[1:], gradients[1:]))}
        assert errors["state_relative_max"] < 2e-6 and errors["logdet_absolute_max"] < 4e-5
        assert max(errors["input_gradient_relative_max"], errors["parameter_gradient_relative_max"]) < 2e-4
        records.append(errors)
    return records


def cuda_audit():
    torch.set_float32_matmul_precision("highest")
    dtypes = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
    return {"scope": "real CUDA validation and CUDA Graph device event timings",
            "device": torch.cuda.get_device_name(), "validation": {str(dtype): check_shapes("cuda", dtype) for dtype in dtypes},
            "tensor_function_transforms": functorch_check("cuda"), "carrier_forward_inverse_parity": carrier_parity(),
            "timings": cuda_timings()}


def run():
    torch.set_num_threads(2)
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if RUN_CUDA and interpret:
        raise ValueError("disable the CPU interpreter for physical CUDA validation")
    where, audit = (INTERPRETER_OUTPUT, interpreter_audit) if interpret else (CPU_OUTPUT, cpu_audit)
    if RUN_CUDA:
        where, audit = CUDA_OUTPUT, cuda_audit
    if where.exists():
        raise FileExistsError(f"existing Walsh evidence at {where}")
    result = audit()
    where.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(where)


if __name__ == "__main__":
    run()
