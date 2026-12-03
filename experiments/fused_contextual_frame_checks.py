import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import triton
import triton.language as tl
from torch.utils._python_dispatch import TorchDispatchMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.language.extra.cuda import libdevice
from triton.runtime.interpreter import TensorHandle

from experiments.companion_kernel_checks import _full_gpu
from experiments.stage_d_mnist_companion_frames import build as build_mnist

from src.candidates.companion_kernel import _strides
from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport
from src.candidates.fused_contextual_frame import (
    FusedContextualCompanionFrameTransport,
    _frame_backward,
    _frame_forward,
    _matrix_stride,
    fused_contextual_prefix,
)


ROOT = Path(__file__).parent / "results"
RUN_GPU = os.getenv("FIT_CONTEXTUAL_CUDA") == "1"
RUN_INTERPRETER = os.getenv("TRITON_INTERPRET") == "1"
CAP = 0.75
INNER = 0.85
MARGIN = 1 - INNER**2


class OperatorCount(TorchDispatchMode):
    def __init__(self):
        self.calls = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.calls += 1
        return func(*args, **({} if kwargs is None else kwargs))


def _interpreter_tanh(operand):
    return tl.tensor(TensorHandle(np.tanh(operand.handle.data), operand.dtype.scalar), operand.type)


def _interpreter_rsqrt(operand):
    value = np.reciprocal(np.sqrt(operand.handle.data))
    return tl.tensor(TensorHandle(value, operand.dtype.scalar), operand.type)


def _fixture(shape, device, dtype):
    batch, bands, pairs = shape
    sample = torch.randn(batch, pairs, bands, 4, device=device, dtype=dtype).transpose(1, 2)
    sample *= torch.linspace(0.1, 1.1, pairs, device=device, dtype=dtype)[None, None, :, None]
    sample[..., 0, :] = sample.new_tensor([0.0, 0.0, 0.0, 0.0])
    sample[..., 1, :] = sample.new_tensor([1.0, 0.0, 0.0, 0.0])
    sample[..., 2, :] = sample.new_tensor([1.01, 0.0, 0.0, 0.0])
    raw = torch.randn(batch, pairs, bands, 6, device=device, dtype=dtype).transpose(1, 2)
    gate = torch.rand(batch, pairs, bands, device=device, dtype=dtype).transpose(1, 2)
    model = ContextualCompanionFrameTransport(
        bands * 4, bands=bands, heads=2, width=8, order=2, frame_init_scale=0.27, learn_core=True,
    ).to(device=device, dtype=dtype)
    core = model.companion_basis(raw).detach().requires_grad_()
    return model, tuple(x.requires_grad_() for x in (sample, raw, gate, core))


def _native_prefix(model, x, raw, gate, core):
    eligible = (x.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, x, 0)
    logits = CAP * raw.tanh().unflatten(-1, (2, 3))
    left = model.companion_basis._normalize(logits[..., 0, :])
    right = model.companion_basis._normalize(logits[..., 1, :])
    basis = core @ ((left[..., :, None] * right[..., None, :]).flatten(-2) @ model.companion_basis.products).unflatten(-1, (4, 4))
    rotated = (safe[..., None, :] @ basis).squeeze(-2)
    profile = model._angle_profile(rotated, basis, safe.square().sum(dim=-1))
    return rotated, gate * profile * eligible.squeeze(-1), basis


def _interpreter_run(inputs, probes):
    x, p, g, raw_core = inputs
    core = raw_core.expand(*x.shape[:-1], 4, 4).contiguous()
    bands, pairs = x.shape[1:3]
    count = x.numel() // 4
    rows = 16
    grid = (triton.cdiv(count, rows),)
    w, a, q = (x.new_empty((*x.shape[:-1], 4)), g.new_empty(g.shape), core.new_empty(core.shape))
    strides = (_strides(x), _strides(p), _strides(g.unsqueeze(-1)), _matrix_stride(core))
    x_dense, p_dense, g_dense = x.contiguous(), p.contiguous(), g.contiguous()
    dense = (_strides(x_dense), _strides(p_dense), _strides(g_dense.unsqueeze(-1)), strides[-1])
    _frame_forward[grid](
        x_dense, p_dense, g_dense, core, w, a, q, count, CAP, MARGIN, bands, pairs, *dense, rows,
    )
    dw, da, dq = tuple(probe.contiguous() for probe in probes)
    dp, dx, dg, dc = torch.empty_like(p_dense), torch.empty_like(x_dense), torch.empty_like(g_dense), torch.empty_like(core)
    _frame_backward[grid](
        x_dense, p_dense, g_dense, core, dw, da, dq, dx, dp, dg, dc, count, CAP, MARGIN, bands, pairs, *dense,
        _strides(dw), _strides(da.unsqueeze(-1)), _matrix_stride(dq), True, rows,
    )
    return (w, a, q), (dx, dp, dg, dc.sum_to_size(raw_core.shape))


def _audit_prefix(shape, device, dtype, target):
    model, inputs = _fixture(shape, device, dtype)
    output = _native_prefix(model, *inputs)
    probes = tuple(torch.randn_like(value) for value in output)
    original = torch.autograd.grad(output, inputs, grad_outputs=probes)
    if target == "interpreter":
        replacement, gradients = _interpreter_run(inputs, probes)
    else:
        replacement = fused_contextual_prefix(*inputs, CAP, MARGIN, model.companion_basis.products)
        gradients = torch.autograd.grad(replacement, inputs, grad_outputs=probes)
    error = {
        "state_gate_basis": [float((old - new).detach().abs().max()) for old, new in zip(output, replacement, strict=True)],
        "value_logits_gate_core": [float((old - new).detach().abs().max()) for old, new in zip(original, gradients, strict=True)],
        "nonzero_guard": int(torch.count_nonzero(output[1])),
        "partially_active_guard": int(torch.count_nonzero((output[1] > 0) & (output[1] < inputs[2] - 1e-6))),
    }
    assert max(error["state_gate_basis"]) < (4e-6 if dtype == torch.float32 else 2e-13)
    assert max(error["value_logits_gate_core"]) < (7e-4 if dtype == torch.float32 else 2e-11)
    assert error["partially_active_guard"] > 0
    return error


def _audit_model(device, dtype):
    settings = dict(features=8, bands=2, heads=2, width=8, geometry="mixed", order=2, learn_core=True, frame_init_scale=0.24)
    original = ContextualCompanionFrameTransport(**settings, fused=True).to(device=device, dtype=dtype)
    replacement = FusedContextualCompanionFrameTransport(**settings).to(device=device, dtype=dtype)
    with torch.no_grad():
        original.readout.weight.normal_(0, 0.55)
        original.base_table.normal_(0, 0.12)
    replacement.load_state_dict(original.state_dict())
    sample = (0.63 * torch.randn(4, 9, 8, device=device, dtype=dtype)).requires_grad_()
    probe = torch.randn_like(sample)
    runs = []
    for direction in (1, -1):
        direct = original if direction == 1 else original.inverse
        optimized = replacement if direction == 1 else replacement.inverse
        expected = direct(sample)
        actual = optimized(sample)
        expected_vjp = torch.autograd.grad((expected[0] * probe).sum() + 0.67 * expected[1].sum(),
                                          (sample, *original.parameters()))
        actual_vjp = torch.autograd.grad((actual[0] * probe).sum() + 0.67 * actual[1].sum(),
                                        (sample, *replacement.parameters()))
        errors = {
            "direction": direction,
            "state": float((expected[0] - actual[0]).detach().abs().max()),
            "logdet": float((expected[1] - actual[1]).detach().abs().max()),
            "gradient": max(float((p - q).detach().abs().max()) for p, q in zip(expected_vjp, actual_vjp, strict=True)),
        }
        threshold = 1e-4 if dtype == torch.float32 else 2e-11
        assert max(errors[name] for name in ("state", "logdet", "gradient")) < threshold
        runs.append(errors)
    encoded, forward_ld = replacement(sample)
    decoded, inverse_ld = replacement.inverse(encoded)
    independent = sample + 0.17 * torch.randn_like(sample)
    reverse_decoded = replacement(replacement.inverse(independent)[0])[0]
    closure = {
        "roundtrip": float((decoded - sample).detach().abs().max()),
        "independent_output": float((reverse_decoded - independent).detach().abs().max()),
        "logdet_closure": float((forward_ld + inverse_ld).detach().abs().max()),
    }
    assert max(closure.values()) < (2e-4 if dtype == torch.float32 else 2e-11)
    return {"parity": runs, "closure": closure}


def _profile_cpu():
    model, (sample, frame, gate, _) = _fixture((3, 4, 24), "cpu", torch.float64)
    angular = torch.randn_like(sample, requires_grad=True)
    with OperatorCount() as forward:
        core = model.companion_basis(frame)
        output = _native_prefix(model, sample, frame, gate, core)
    with OperatorCount() as backward:
        torch.autograd.grad(tuple(value.sum() for value in output), (sample, frame, gate, *model.companion_basis.parameters()))
    with OperatorCount() as full_forward:
        result = model._companion_action(sample, torch.cat((angular, frame), dim=-1), gate, 1)
    with OperatorCount() as full_backward:
        torch.autograd.grad(tuple(value.sum() for value in result), (sample, angular, frame, gate, *model.companion_basis.parameters()))
    return {"native_prefix": {"forward": forward.calls, "backward": backward.calls},
            "native_full_local": {"forward": full_forward.calls, "backward": full_backward.calls}}


def _compile_sm89():
    base = dict(cap=CAP, margin=MARGIN, bands=4, pairs=24, x_stride=(384, 96, 4, 1), p_stride=(576, 144, 6, 1),
                g_stride=(96, 24, 1, 1), c_stride=(0, 16, 0, 4, 1), rows=16)
    output = {}
    for dtype in ("fp32", "fp64"):
        for entry in (_frame_forward, _frame_backward):
            constants = dict(base)
            if entry is _frame_backward:
                constants.update(dw_stride=(384, 96, 4, 1), da_stride=(96, 24, 1, 1),
                                 dq_stride=(1536, 384, 16, 4, 1), core_trainable=True)
            signature = {name: "constexpr" if name in constants else "i32" if name == "count" else "*" + dtype
                         for name in entry.arg_names}
            compiled = triton.compile(ASTSource(entry, signature, constexprs=constants), target=GPUTarget("cuda", 89, 32),
                                      options={"num_warps": 4, "enable_fp_fusion": False})
            output[f"{dtype}_{entry.__name__}"] = {"cubin_bytes": len(compiled.asm["cubin"]),
                                                  "shared_bytes": compiled.metadata.shared}
    return output


def _timing(function, gradients=None, warmup=8, repeats=60):
    def call():
        value = function()
        if gradients is not None:
            torch.autograd.grad(tuple(item.sum() for item in value), gradients)

    for _ in range(warmup):
        call()
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(repeats):
        call()
    torch.cuda.synchronize()
    return 1000 * (perf_counter() - start) / repeats


def _timing_gpu():
    shape = (64, 4, 24)
    model, (sample, frame, gate, _) = _fixture(shape, "cuda", torch.float32)
    angular = torch.randn_like(sample, requires_grad=True)
    replacement = FusedContextualCompanionFrameTransport(
        16, bands=4, heads=2, width=8, order=2, learn_core=True, fused=True,
    ).cuda()
    replacement.load_state_dict(model.state_dict())
    model.fused = True
    report = {}
    for name, candidate in (("native_prefix_fused_character", model), ("fused_prefix_fused_character", replacement)):
        func = lambda: candidate._companion_action(sample, torch.cat((angular, frame), dim=-1), gate, 1)
        data = (sample, angular, frame, gate, candidate.companion_basis.spins)
        with torch.no_grad():
            no_grad = _timing(func)
            inverse = _timing(lambda: candidate._companion_action(sample, torch.cat((angular, frame), dim=-1), gate, -1))
        report[name] = {"forward_ms": no_grad, "inverse_ms": inverse, "forward_backward_ms": _timing(func, data)}
    return {"shape": shape, "cohort": report}


def main():
    torch.manual_seed(36481)
    torch.set_num_threads(1)
    if RUN_INTERPRETER:
        libdevice.tanh = _interpreter_tanh
        libdevice.rsqrt = _interpreter_rsqrt
        report = {"interpreter": {
            str(dtype): _audit_prefix((2, 3, 19), "cpu", dtype, "interpreter") for dtype in (torch.float32, torch.float64)
        }}
        filename = "fused_contextual_frame_interpreter.json"
    elif RUN_GPU:
        report = {"device": torch.cuda.get_device_name(), "pytorch": torch.__version__, "triton": triton.__version__, "prefix": {}, "model": {}}
        for dtype in (torch.float32, torch.float64):
            report["prefix"][str(dtype)] = _audit_prefix((4, 3, 19), "cuda", dtype, "runtime")
            report["model"][str(dtype)] = _audit_model("cuda", dtype)
            print(f"{dtype} parity passed", flush=True)
        report["mnist_optimizer"] = _full_gpu("contextual_torus", build_mnist, ContextualCompanionFrameTransport,
                                                FusedContextualCompanionFrameTransport, "cuda")
        print("MNIST optimizer replay passed", flush=True)
        report["timing"] = _timing_gpu()
        filename = "fused_contextual_frame_gpu.json"
    else:
        report = {
            "paired_model_fp64": _audit_model("cpu", torch.float64),
            "prefix_fp64": _audit_prefix((4, 3, 19), "cpu", torch.float64, "runtime"),
            "cpu_dispatch_operator_calls": _profile_cpu(),
            "compiled_sm89": _compile_sm89(),
        }
        filename = "fused_contextual_frame_cpu.json"
    (ROOT / filename).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
