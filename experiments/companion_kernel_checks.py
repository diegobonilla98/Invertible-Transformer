import copy
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton
from torch.utils._python_dispatch import TorchDispatchMode
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from experiments.captured_flow_update import CapturedFlowUpdate
from experiments.stage_d_ball_companion_fit import build
from src.candidates.ball_companion_transport import BallCompanionTransport, spherical_ball_displacement
from src.candidates.companion_kernel import (
    BALL_STRENGTH,
    FusedBallCompanionTransport,
    _ball_backward,
    _ball_forward,
    fused_ball_displacement,
)


DEVICE = "cpu"
SEED = 22491
TILE_SHAPE = (64, 4, 24, 4)
GPU_ACTION_SHAPES = (TILE_SHAPE, (16, 8, 63, 8))
MODEL_SHAPE = (64, 49, 16)
TRIALS = 7
REPLAYS = 40
OUTPUT = Path(__file__).parent / "results"


class _DispatchCount(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.ops.append(str(func))
        return func(*args, **({} if kwargs is None else kwargs))


def _analytic_adjoint(values, parameters, gate, direction, dy, dl):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(eligible, values, 0)
    radius = safe.square().sum(dim=-1, keepdim=True)
    shell = (1 - radius).clamp_min(0) * eligible
    profile = shell.square()
    bounded = parameters.tanh()
    norm = (1 + bounded.square().sum(dim=-1, keepdim=True)).rsqrt()
    unit = bounded * norm
    gain = direction * BALL_STRENGTH
    amplitude = gain * profile * gate[..., None]
    strength = amplitude * unit
    projection = (safe * strength).sum(dim=-1, keepdim=True)
    boost_norm = strength.square().sum(dim=-1, keepdim=True)
    boost = radius * boost_norm
    den = 1 + 2 * projection + boost
    numerator = radius * strength * (1 + projection) - (projection + boost) * safe
    change = 2 * numerator / den
    weight = (values.shape[-1] - 1) * dl[..., None]
    dn = 2 * dy / den
    dd = -((dy * change).sum(dim=-1, keepdim=True) + weight) / den
    direct_x = (dn * safe).sum(dim=-1, keepdim=True)
    direct_strength = (dn * strength).sum(dim=-1, keepdim=True)
    de = 2 * dd + radius * direct_strength - direct_x
    ds = dd - weight / (1 - boost) - direct_x
    dr = (1 + projection) * direct_strength + ds * boost_norm
    dw = radius * (1 + projection) * dn + de * safe + 2 * radius * ds * strength
    dk = (dw * unit).sum(dim=-1, keepdim=True)
    dg = gain * profile * dk
    dr = dr - 2 * shell * gain * gate[..., None] * dk
    dx = (-(projection + boost) * dn + de * strength + 2 * dr * safe) * eligible
    db = amplitude * dw
    dp = norm * (db - (db * unit).sum(dim=-1, keepdim=True) * unit) * (1 - bounded.square())
    return dx, dp, dg.squeeze(-1)


def _fixture(shape, device, dtype):
    batch, bands, pairs, width = shape
    generator = torch.Generator(device=device).manual_seed(SEED)
    x = torch.randn((batch, pairs, bands, width + 1), generator=generator, device=device, dtype=dtype)
    x = 0.45 * x[..., 1:].transpose(1, 2)
    x[0, 0, 0] = 0
    x[0, 0, 1] = 0
    x[0, 0, 1, 0] = 1
    x[0, 0, 2] *= 1e4
    p = torch.randn((batch, pairs, bands, width + 3), generator=generator, device=device, dtype=dtype)
    p = p[..., :width].transpose(1, 2)
    g = torch.rand((batch, pairs, bands), generator=generator, device=device, dtype=dtype).transpose(1, 2)
    g[0, 0, 3] = 0
    probe_x = torch.randn((batch, pairs, bands, width), device=device, generator=generator, dtype=dtype).transpose(1, 2)
    probe_log = torch.randn((batch, pairs, bands), device=device, generator=generator, dtype=dtype).transpose(1, 2)
    return (x, p, g), (probe_x, probe_log)


def _signatures(operation, inputs, probes, direction):
    leaves = tuple(tensor.detach().requires_grad_() for tensor in inputs)
    state, logdet = operation(*leaves, direction)
    gradient = torch.autograd.grad((state * probes[0]).sum() + (logdet * probes[1]).sum(), leaves)
    return state.detach(), logdet.detach(), *gradient


def _maxima(reference, observed):
    return {name: float((expected - actual).abs().max()) for name, expected, actual in zip(
        ("state", "logdet", "input_vjp", "parameter_vjp", "gate_vjp"), reference, observed, strict=True
    )}


def offline_compilation():
    cases = []
    target = GPUTarget("cuda", 89, 32)
    state_stride = (384, 96, 4, 1)
    gate_stride = (96, 24, 1, 1)
    fixed = dict(gain=BALL_STRENGTH, bands=4, pairs=24, width=4, x_stride=state_stride,
                 p_stride=state_stride, g_stride=gate_stride, block_rows=32, block_width=4)
    for dtype in ("fp32", "fp64"):
        for entry in (_ball_forward, _ball_backward):
            constant = fixed.copy()
            if entry is _ball_backward:
                constant.update(dy_stride=state_stride, dl_stride=gate_stride, has_dy=True, has_dl=True)
            signature = {name: ("constexpr" if name in constant else "i32" if name == "count" else "*" + dtype)
                         for name in entry.arg_names}
            result = triton.compile(ASTSource(entry, signature, constexprs=constant),
                                    target=target, options={"num_warps": 4, "enable_fp_fusion": False})
            cases.append({"dtype": dtype, "entry": entry.__name__, "cubin_bytes": len(result.asm["cubin"]),
                          "shared_bytes": result.metadata.shared})
    return cases


def cpu_audit():
    inputs, probes = _fixture((3, 4, 5, 4), "cpu", torch.float64)
    checks = []
    for direction in (1, -1):
        source = _signatures(spherical_ball_displacement, inputs, probes, direction)
        analytic = _analytic_adjoint(*inputs, direction, *probes)
        direct = fused_ball_displacement(*inputs, direction)
        errors = _maxima(source, (*direct, *analytic))
        assert max(errors.values()) < 2e-12, errors
        checks.append({"direction": direction, **errors})
    leaves = tuple(value.detach().requires_grad_(True) for value in inputs)
    with _DispatchCount() as forward:
        state, logdet = spherical_ball_displacement(*leaves, 1)
    loss = (state * probes[0]).sum() + (logdet * probes[1]).sum()
    with _DispatchCount() as backward:
        torch.autograd.grad(loss, leaves)
    return {"fp64_adjoint_checks": checks, "aten_forward_dispatches": len(forward.ops),
            "aten_backward_dispatches": len(backward.ops), "offline_compilation": offline_compilation()}


def _capture(call, device):
    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            call()
    current.wait_stream(stream)
    torch.cuda.synchronize(device)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    return graph.replay, output


def _paired_timing(native, fused, device):
    times = ([], [])
    for trial in range(TRIALS):
        for index in ((0, 1) if trial % 2 == 0 else (1, 0)):
            action = (native, fused)[index]
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            started.record()
            for _ in range(REPLAYS):
                action()
            finished.record()
            finished.synchronize()
            times[index].append(started.elapsed_time(finished) / REPLAYS)
    old, new = map(statistics.median, times)
    return {"native_ms_median": old, "fused_ms_median": new, "native_ms": times[0], "fused_ms": times[1],
            "speedup": old / new, "fraction_reduction": 1 - new / old}


def _standalone_gpu():
    parity, timings = [], []
    for shape in GPU_ACTION_SHAPES:
        for dtype in (torch.float32, torch.float64):
            inputs, probes = _fixture(shape, DEVICE, dtype)
            for direction in (1, -1):
                expected = _signatures(spherical_ball_displacement, inputs, probes, direction)
                observed = _signatures(fused_ball_displacement, inputs, probes, direction)
                errors = _maxima(expected, observed)
                tolerance = 9e-6 if dtype == torch.float32 else 2e-11
                assert max(errors.values()) < tolerance, (shape, dtype, direction, errors)
                parity.append({"shape": shape, "dtype": str(dtype), "direction": direction, **errors})
        inputs, probes = _fixture(shape, DEVICE, torch.float32)
        for direction in (1, -1):
            for backward in (False, True):
                def operation(method):
                    if backward:
                        return _signatures(method, inputs, probes, direction)
                    return method(*inputs, direction)

                native, native_result = _capture(lambda: operation(spherical_ball_displacement), DEVICE)
                fused, fused_result = _capture(lambda: operation(fused_ball_displacement), DEVICE)
                timing = _paired_timing(native, fused, DEVICE)
                timings.append({"shape": shape, "direction": direction, "backward": backward, **timing})
                del native, native_result, fused, fused_result
    return {"parity": parity, "capture": timings}


def _full_gpu(model_name="ball_angular", factory=build, original=BallCompanionTransport,
              replacement=FusedBallCompanionTransport, device=None):
    device = DEVICE if device is None else device
    seed = 8147
    torch.manual_seed(seed)
    native = factory(model_name, "fused").to(device)
    with torch.no_grad():
        for layer in native.modules():
            if isinstance(layer, BallCompanionTransport):
                layer.readout.weight.normal_(0, 0.12)
                layer.base_table.normal_(0, 0.045)
    fused = copy.deepcopy(native)
    for layer in fused.modules():
        if type(layer) is original:
            layer.__class__ = replacement
    assert any(type(layer) is replacement for layer in fused.modules())
    generator = torch.Generator(device=device).manual_seed(seed)
    example = torch.randn(MODEL_SHAPE, device=device, generator=generator)
    probe_state = torch.randn(example.shape, device=device, generator=generator) / 784
    probe_log = torch.randn(len(example), device=device, generator=generator) / 784
    parity = []
    for inverse in (False, True):
        def signature(model):
            x = example.detach().requires_grad_()
            y, ld = model.inverse(x) if inverse else model(x)
            gradients = torch.autograd.grad((y * probe_state).sum() + (ld * probe_log).sum(), (x, *model.parameters()))
            return y.detach(), ld.detach(), gradients[0], torch.cat([grad.reshape(-1) for grad in gradients[1:]])

        one, two = signature(native), signature(fused)
        discrepancy = {name: float((a - b).norm() / (1 + a.norm())) for name, a, b in zip(
            ("state", "logdet", "input_vjp", "parameter_vjp"), one, two, strict=True
        )}
        assert max(discrepancy.values()) < 1e-4, discrepancy
        parity.append({"inverse": inverse, **discrepancy})
    native_update = CapturedFlowUpdate(native, example, 0.0025, 0.0001, 784)
    fused_update = CapturedFlowUpdate(fused, example, 0.0025, 0.0001, 784)
    losses = []
    for _ in range(12):
        old, new = native_update(example), fused_update(example)
        losses.append(float((old - new).abs()))
    assert max(losses) < 2e-4, losses
    timing = _paired_timing(lambda: native_update(example), lambda: fused_update(example), device)
    return {"shapes": MODEL_SHAPE, "same_weight_parity": parity, "loss_cycle": losses, "timing": timing,
            "native_setup_seconds": native_update.setup_seconds, "fused_setup_seconds": fused_update.setup_seconds}


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    started = time.perf_counter()
    if DEVICE == "cpu":
        results = cpu_audit()
    else:
        results = {"gpu": torch.cuda.get_device_name(), "action": _standalone_gpu(), "full_model": _full_gpu()}
    results.update({"device": DEVICE, "torch": torch.__version__, "triton": triton.__version__,
                    "total_seconds": time.perf_counter() - started})
    timestamp = datetime.now(timezone.utc)
    destination = OUTPUT / f"companion_kernel_{DEVICE}_{timestamp:%Y%m%dT%H%M%SZ}.json"
    with destination.open("x", encoding="utf-8") as file:
        file.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
