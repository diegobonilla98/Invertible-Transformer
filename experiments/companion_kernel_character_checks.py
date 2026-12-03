import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from experiments.companion_kernel_checks import _capture, _fixture, _full_gpu, _maxima, _paired_timing, _signatures
from experiments.stage_d_companion_characters import build as build_character_model
from src.candidates.companion_character_transport import (
    GAIN_CAP,
    PROFILE_PEAK,
    SOFTENER,
    CompanionCharacterTransport,
    companion_character_displacement,
)
from src.candidates.companion_kernel_character import (
    FusedCompanionCharacterTransport,
    _character_backward,
    _character_forward,
    fused_character_displacement,
)


DEVICE = "cpu"
GPU_SHAPE = (64, 4, 24, 4)
MODES = (("mixed", 1), ("independent", 1), ("mixed", 2), ("independent", 2))
FULL_OPTIMIZER = False
OUTPUT = Path(__file__).parent / "results"


def _complex_rows(inputs):
    return torch.view_as_complex(inputs.unflatten(-1, (2, 2)).contiguous())


def _real_rows(values):
    return torch.view_as_real(values.resolve_conj()).flatten(-2)


def _modulus_square(values):
    return values.real.square() + values.imag.square()


def _mix(planes):
    first, second = planes.unbind(-1)
    return torch.stack((first * second, first * second.conj()), dim=-1)


def _mix_adjoint(planes, grad):
    first, second = planes.unbind(-1)
    plus, minus = grad.unbind(-1)
    return torch.stack((plus * second.conj() + minus * second,
                        plus * first.conj() + minus.conj() * first), dim=-1)


def _adjoint(values, parameters, gate, direction, geometry, order, dy, dl):
    eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
    z = _complex_rows(torch.where(eligible, values, 0))
    radius = _modulus_square(z)
    nonzero = radius > 0
    inverse_norm = torch.where(nonzero, radius, 1).rsqrt()
    u = z * inverse_norm
    c = _mix(u) if geometry == "mixed" else u.square()
    h = c if order == 1 else c.square()
    shell = (1 - radius).clamp_min(0)
    denominator = radius + SOFTENER
    profile = shell.square() * (radius / denominator) / PROFILE_PEAK
    combined = profile.prod(dim=-1)
    tanh = _complex_rows(parameters.tanh())
    parameter_norm = (1 + _modulus_square(tanh)).rsqrt()
    parameters_unit = tanh * parameter_norm
    gain = direction * GAIN_CAP
    k = gain * gate * combined
    center = k[..., None] * parameters_unit
    w = center.conj() * h
    power = _modulus_square(w)
    projective = (1 + 2 * w.real + power).rsqrt()
    r = (1 + w.conj()) * projective
    rot_real = ((1 + r.real) * 0.5).sqrt() if order == 2 else r.real
    rot = torch.complex(rot_real, r.imag / (2 * rot_real)) if order == 2 else r
    d = _mix(rot) if geometry == "mixed" else rot
    change = torch.complex(-d.imag.square() / (1 + d.real), d.imag)
    d_output = _complex_rows(dy)
    dz = d_output * change.conj()
    d_change = d_output * z.conj()
    slope = d.imag / (1 + d.real)
    d_direction = torch.complex(d_change.real * slope.square(), d_change.imag - 2 * d_change.real * slope)
    d_rotation = _mix_adjoint(rot, d_direction) if geometry == "mixed" else d_direction
    if order == 2:
        d_imag = d_rotation.imag / (2 * rot_real)
        d_real = (d_rotation.real - d_imag * r.imag / rot_real) / (4 * rot_real)
        d_rotation = torch.complex(d_real, d_imag)
    d_w = (projective * (d_rotation - (d_rotation.conj() * r).real * r)).conj()
    d_w -= 2 * dl[..., None] * (w / (1 - power) + (1 + w) * projective.square())
    d_center = d_w.conj() * h
    dh = d_w * center
    dc = dh if order == 1 else 2 * dh * c.conj()
    du = _mix_adjoint(u, dc) if geometry == "mixed" else 2 * dc * u.conj()
    dz += inverse_norm * (du - torch.where(nonzero, (du.conj() * u).real, 0) * u)
    dk = (d_center.conj() * parameters_unit).real.sum(dim=-1)
    g_grad = gain * combined * dk
    profile_slope = (-2 * shell * radius / denominator + shell.square() * SOFTENER / denominator.square()) / PROFILE_PEAK
    dq = (gain * gate * dk)[..., None] * profile.flip(-1) * profile_slope
    dz = (dz + 2 * dq * z) * eligible
    dunit = k[..., None] * d_center
    dtanh = parameter_norm * (dunit - (dunit.conj() * parameters_unit).real * parameters_unit)
    p_grad = _real_rows(dtanh) * (1 - parameters.tanh().square())
    return _real_rows(dz), p_grad, g_grad


def _offline_compilation():
    cases = []
    target = GPUTarget("cuda", 89, 32)
    stride = (384, 96, 4, 1)
    gate_stride = (96, 24, 1, 1)
    base = dict(gain=GAIN_CAP, softener=SOFTENER, peak=PROFILE_PEAK, bands=4, pairs=24,
                x_stride=stride, p_stride=stride, g_stride=gate_stride, rows=32)
    for geometry, order in MODES:
        for dtype in ("fp32", "fp64"):
            for entry in (_character_forward, _character_backward):
                constants = {**base, "mixed": geometry == "mixed", "order": order}
                if entry is _character_backward:
                    constants.update(dy_stride=stride, dl_stride=gate_stride, has_dy=True, has_dl=True)
                signature = {name: ("constexpr" if name in constants else "i32" if name == "count" else "*" + dtype)
                             for name in entry.arg_names}
                kernel = triton.compile(ASTSource(entry, signature, constexprs=constants), target=target,
                                        options={"num_warps": 4, "enable_fp_fusion": False})
                cases.append({"geometry": geometry, "order": order, "dtype": dtype, "entry": entry.__name__,
                              "cubin_bytes": len(kernel.asm["cubin"]), "shared_bytes": kernel.metadata.shared})
    return cases


def _function(implementation, geometry, order):
    def apply(x, parameters, gate, direction):
        return implementation(x, parameters, gate, direction, geometry, order)
    return apply


def _cpu():
    inputs, probes = _fixture((3, 4, 5, 4), "cpu", torch.float64)
    inputs[0][0, 0, 4, :2] = 0
    checks, loops, fallback_checks = [], [], []
    for geometry, order in MODES:
        source = _function(companion_character_displacement, geometry, order)
        fallback = _function(fused_character_displacement, geometry, order)
        for direction in (1, -1):
            expected = _signatures(source, inputs, probes, direction)
            actual = (*fallback(*inputs, direction), *_adjoint(*inputs, direction, geometry, order, *probes))
            errors = _maxima(expected, actual)
            assert max(errors.values()) < 2e-12, (geometry, order, direction, errors)
            checks.append({"geometry": geometry, "order": order, "direction": direction, **errors})
        loops.extend({"geometry": geometry, "order": order, **case} for case in _roundtrips(fallback, inputs))
        values, parameters, gate = inputs
        broadcast = (values, parameters[:1], gate[:1])
        expected = source(*broadcast, 1)
        actual = fallback(*broadcast, 1)
        identical = all(torch.equal(first, second) for first, second in zip(expected, actual, strict=True))
        assert identical, (geometry, order)
        fallback_checks.append({"geometry": geometry, "order": order, "broadcast_equal": identical})
    assert all(max(case["state_max_abs"], case["logdet_closure_max_abs"]) < 2e-12 for case in loops)
    return {"fp64_adjoint_checks": checks, "roundtrips": loops, "cpu_fallback": fallback_checks,
            "offline_compilation": _offline_compilation()}


@torch.no_grad()
def _roundtrips(method, inputs):
    observed, parameters, gate = inputs
    generator = torch.Generator(device=observed.device).manual_seed(22062)
    independent = 0.4 * torch.randn(observed.shape, dtype=observed.dtype, device=observed.device, generator=generator)
    rows = []
    for initial, sign in ((observed, 1), (independent, -1)):
        delta, logdet = method(initial, parameters, gate, sign)
        mapped = initial + delta
        reverse_delta, inverse_logdet = method(mapped, parameters, gate, -sign)
        rows.append({"first_direction": sign, "state_max_abs": float((mapped + reverse_delta - initial).abs().max()),
                     "logdet_closure_max_abs": float((logdet + inverse_logdet).abs().max())})
    return rows


def _single_cotangents(methods, inputs, probes):
    results = {}
    for output_index in (0, 1):
        signatures = []
        for operation in methods:
            leaves = tuple(tensor.detach().requires_grad_() for tensor in inputs)
            output = operation(*leaves, 1)[output_index]
            signatures.append(torch.autograd.grad((output * probes[output_index]).sum(), leaves))
        names = ("input_vjp", "parameter_vjp", "gate_vjp")
        errors = {name: float((expected - actual).abs().max()) for name, expected, actual in zip(
            names, *signatures, strict=True
        )}
        assert max(errors.values()) < 2e-5, errors
        results["state_only" if output_index == 0 else "logdet_only"] = errors
    return results


def _gpu():
    parity, capture, roundtrips, single_cotangents = [], [], [], []
    for geometry, order in MODES:
        native = _function(companion_character_displacement, geometry, order)
        fused = _function(fused_character_displacement, geometry, order)
        for dtype in (torch.float32, torch.float64):
            inputs, probes = _fixture(GPU_SHAPE, DEVICE, dtype)
            for direction in (1, -1):
                expected = _signatures(native, inputs, probes, direction)
                actual = _signatures(fused, inputs, probes, direction)
                errors = _maxima(expected, actual)
                threshold = 2e-5 if dtype == torch.float32 else 2e-11
                assert max(errors.values()) < threshold, (geometry, order, direction, errors)
                parity.append({"geometry": geometry, "order": order, "direction": direction,
                               "dtype": str(dtype), **errors})
            loops = _roundtrips(fused, inputs)
            assert all(max(case["state_max_abs"], case["logdet_closure_max_abs"]) < threshold for case in loops), loops
            roundtrips.extend({"geometry": geometry, "order": order, "dtype": str(dtype), **case} for case in loops)
        inputs, probes = _fixture(GPU_SHAPE, DEVICE, torch.float32)
        if geometry == "mixed" and order == 1:
            single_cotangents.append(_single_cotangents((native, fused), inputs, probes))
        for direction in (1, -1):
            for backward in (False, True):
                def operation(function):
                    if backward:
                        return _signatures(function, inputs, probes, direction)
                    return function(*inputs, direction)

                first, retained_first = _capture(lambda: operation(native), DEVICE)
                second, retained_second = _capture(lambda: operation(fused), DEVICE)
                timing = _paired_timing(first, second, DEVICE)
                capture.append({"geometry": geometry, "order": order, "direction": direction,
                                "backward": backward, **timing})
                del first, retained_first, second, retained_second
    return {"gpu": torch.cuda.get_device_name(), "shape": GPU_SHAPE, "same_weight_parity": parity,
            "roundtrips": roundtrips, "single_cotangents": single_cotangents, "capture": capture}


def main():
    torch.set_num_threads(2)
    began = time.perf_counter()
    results = _cpu() if DEVICE == "cpu" else _gpu()
    if DEVICE == "cuda" and FULL_OPTIMIZER:
        results["full_mixed_model"] = _full_gpu(
            "mixed_harmonic", build_character_model, CompanionCharacterTransport,
            FusedCompanionCharacterTransport, device=DEVICE,
        )
    results.update({"device": DEVICE, "torch": torch.__version__, "triton": triton.__version__,
                    "total_seconds": time.perf_counter() - began})
    started = datetime.now(timezone.utc)
    destination = OUTPUT / f"companion_kernel_character_{DEVICE}_{started:%Y%m%dT%H%M%SZ}.json"
    with destination.open("x", encoding="utf-8") as file:
        file.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
