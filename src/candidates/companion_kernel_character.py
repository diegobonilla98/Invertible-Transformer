import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.candidates.companion_character_transport import (
    GAIN_CAP,
    PROFILE_PEAK,
    SOFTENER,
    CompanionCharacterTransport,
    companion_character_displacement,
)
from src.candidates.companion_kernel import _geometry, _row_offset, _strides


@triton.jit
def _complex(a, b, c, d):
    return a * c - b * d, a * d + b * c


@triton.jit
def _realimag(x, rows: tl.constexpr):
    return tl.split(tl.reshape(x, (rows, 2, 2)))


@triton.jit
def _packed(real, imag, rows: tl.constexpr):
    return tl.reshape(tl.join(real, imag), (rows, 4))


@triton.jit
def _mix(real, imag):
    a, c = tl.split(real)
    b, d = tl.split(imag)
    first_r, first_i = _complex(a, b, c, d)
    second_r, second_i = _complex(a, b, c, -d)
    return tl.join(first_r, second_r), tl.join(first_i, second_i)


@triton.jit
def _mix_adjoint(real, imag, gr, gi):
    a, c = tl.split(real)
    b, d = tl.split(imag)
    pr, mr = tl.split(gr)
    pi, mi = tl.split(gi)
    d0r, d0i = _complex(pr, pi, c, -d)
    add0r, add0i = _complex(mr, mi, c, d)
    d1r, d1i = _complex(pr, pi, a, -b)
    add1r, add1i = _complex(mr, -mi, a, b)
    return tl.join(d0r + add0r, d1r + add1r), tl.join(d0i + add0i, d1i + add1i)


@triton.jit
def _phase_state(x, raw, gate, gain: tl.constexpr, softener: tl.constexpr, peak: tl.constexpr,
                 mixed: tl.constexpr, order: tl.constexpr, rows: tl.constexpr):
    eligible = tl.min((tl.abs(x) <= 1).to(tl.int32), axis=1) > 0
    safe = tl.where(eligible[:, None], x, 0)
    xr, xi = _realimag(safe, rows)
    radius = xr * xr + xi * xi
    nonzero = radius > 0
    inverse_norm = libdevice.rsqrt(tl.where(nonzero, radius, 1))
    ur, ui = xr * inverse_norm, xi * inverse_norm
    if mixed:
        cr, ci = _mix(ur, ui)
    else:
        cr, ci = _complex(ur, ui, ur, ui)
    if order == 2:
        hr, hi = _complex(cr, ci, cr, ci)
    else:
        hr, hi = cr, ci
    inherited = tl.maximum(1 - radius, 0)
    typed_softener = tl.full((1,), softener, x.dtype)
    typed_peak = tl.full((1,), peak, x.dtype)
    profile = inherited * inherited * (radius / (radius + typed_softener)) / typed_peak
    profile0, profile1 = tl.split(profile)
    combined_profile = profile0 * profile1
    raw_r, raw_i = _realimag(raw, rows)
    tanh_r, tanh_i = libdevice.tanh(raw_r), libdevice.tanh(raw_i)
    parameter_norm = libdevice.rsqrt(1 + (tanh_r * tanh_r + tanh_i * tanh_i))
    pr, pi = parameter_norm * tanh_r, parameter_norm * tanh_i
    k = tl.full((1,), gain, x.dtype) * gate * combined_profile
    center_r, center_i = k[:, None] * pr, k[:, None] * pi
    wr, wi = _complex(center_r, -center_i, hr, hi)
    power = wr * wr + wi * wi
    denominator_change = 2 * wr + power
    inverse_projective = libdevice.rsqrt(1 + denominator_change)
    full_r, full_i = (1 + wr) * inverse_projective, -wi * inverse_projective
    if order == 2:
        rot_r = libdevice.sqrt((1 + full_r) * 0.5)
        rot_i = full_i / (2 * rot_r)
    else:
        rot_r, rot_i = full_r, full_i
    if mixed:
        dr, di = _mix(rot_r, rot_i)
    else:
        dr, di = rot_r, rot_i
    real_change = -(di * di) / (1 + dr)
    return (eligible, xr, xi, radius, nonzero, inverse_norm, ur, ui, cr, ci, hr, hi, inherited,
            profile, combined_profile, tanh_r, tanh_i, parameter_norm, pr, pi, k, center_r, center_i,
            wr, wi, power, denominator_change, inverse_projective, full_r, full_i, rot_r, rot_i, dr, di, real_change)


@triton.jit
def _character_read(x_ptr, p_ptr, g_ptr, count, bands: tl.constexpr, pairs: tl.constexpr,
                    x_stride: tl.constexpr, p_stride: tl.constexpr, g_stride: tl.constexpr,
                    rows: tl.constexpr):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    axis = tl.arange(0, 4)
    live = row < count
    x_index = _row_offset(row, bands, pairs, x_stride)[:, None] + axis[None, :] * x_stride[3]
    p_index = _row_offset(row, bands, pairs, p_stride)[:, None] + axis[None, :] * p_stride[3]
    x = tl.load(x_ptr + x_index, live[:, None], 0)
    raw = tl.load(p_ptr + p_index, live[:, None], 0)
    gate = tl.load(g_ptr + _row_offset(row, bands, pairs, g_stride), live, 0)
    return row, axis, live, x, raw, gate


@triton.jit
def _character_forward(x_ptr, p_ptr, g_ptr, y_ptr, l_ptr, count, gain: tl.constexpr, softener: tl.constexpr,
                       peak: tl.constexpr, mixed: tl.constexpr, order: tl.constexpr,
                       bands: tl.constexpr, pairs: tl.constexpr, x_stride: tl.constexpr,
                       p_stride: tl.constexpr, g_stride: tl.constexpr, rows: tl.constexpr):
    row, axis, live, x, raw, gate = _character_read(x_ptr, p_ptr, g_ptr, count, bands, pairs, x_stride, p_stride,
                                                    g_stride, rows)
    (_eligible, xr, xi, _radius, _nonzero, _inv, _ur, _ui, _cr, _ci, _hr, _hi, _inherited,
     _profile, _combined, _tr, _ti, _pn, _pr, _pi, _k, _center_r, _center_i,
     _wr, _wi, power, denominator_change, _ip, _fr, _fi, _rr, _ri, _dr, di, real_change) = _phase_state(
        x, raw, gate, gain, softener, peak, mixed, order, rows)
    out_r, out_i = _complex(xr, xi, real_change, di)
    ld = tl.sum(libdevice.log1p(-power) - libdevice.log1p(denominator_change), axis=1)
    tl.store(y_ptr + row[:, None] * 4 + axis[None, :], _packed(out_r, out_i, rows), live[:, None])
    tl.store(l_ptr + row, ld, live)


@triton.jit
def _character_backward(x_ptr, p_ptr, g_ptr, dy_ptr, dl_ptr, dx_ptr, dp_ptr, dg_ptr, count,
                        gain: tl.constexpr, softener: tl.constexpr, peak: tl.constexpr,
                        mixed: tl.constexpr, order: tl.constexpr, bands: tl.constexpr, pairs: tl.constexpr,
                        x_stride: tl.constexpr, p_stride: tl.constexpr, g_stride: tl.constexpr,
                        dy_stride: tl.constexpr, dl_stride: tl.constexpr, has_dy: tl.constexpr,
                        has_dl: tl.constexpr, rows: tl.constexpr):
    row, axis, live, x, raw, gate = _character_read(x_ptr, p_ptr, g_ptr, count, bands, pairs, x_stride, p_stride,
                                                    g_stride, rows)
    (eligible, xr, xi, radius, nonzero, inverse_norm, ur, ui, cr, ci, hr, hi, inherited,
     profile, combined_profile, tanh_r, tanh_i, parameter_norm, pr, pi, k, center_r, center_i,
     wr, wi, power, denominator_change, inverse_projective, full_r, full_i, rot_r, rot_i, dr, di,
     real_change) = _phase_state(x, raw, gate, gain, softener, peak, mixed, order, rows)
    if has_dy:
        dy_index = _row_offset(row, bands, pairs, dy_stride)[:, None] + axis[None, :] * dy_stride[3]
        dy = tl.load(dy_ptr + dy_index, live[:, None], 0)
        dyr, dyi = _realimag(dy, rows)
    else:
        dyr, dyi = tl.full((rows, 2), 0, x.dtype), tl.full((rows, 2), 0, x.dtype)
    if has_dl:
        dl = tl.load(dl_ptr + _row_offset(row, bands, pairs, dl_stride), live, 0)
    else:
        dl = tl.full((rows,), 0, x.dtype)
    dxr, dxi = _complex(dyr, dyi, real_change, -di)
    dchange_r, dchange_i = _complex(dyr, dyi, xr, -xi)
    slope = di / (1 + dr)
    grow_r, grow_i = dchange_r * slope * slope, dchange_i - 2 * dchange_r * slope
    if mixed:
        drot_r, drot_i = _mix_adjoint(rot_r, rot_i, grow_r, grow_i)
    else:
        drot_r, drot_i = grow_r, grow_i
    if order == 2:
        dfull_i = drot_i / (2 * rot_r)
        dfull_r = (drot_r - dfull_i * full_i / rot_r) / (4 * rot_r)
    else:
        dfull_r, dfull_i = drot_r, drot_i
    tangent = dfull_r * full_r + dfull_i * full_i
    dwr = inverse_projective * (dfull_r - tangent * full_r)
    dwi = -inverse_projective * (dfull_i - tangent * full_i)
    log_boost = 2 * dl[:, None] / (1 - power)
    log_scale = 2 * dl[:, None] / (1 + denominator_change)
    dwr = dwr - log_boost * wr - log_scale * (1 + wr)
    dwi = dwi - (log_boost + log_scale) * wi
    dh_r, dh_i = _complex(dwr, dwi, center_r, center_i)
    dcenter_r, dcenter_i = _complex(dwr, -dwi, hr, hi)
    if order == 2:
        dc_r, dc_i = _complex(2 * dh_r, 2 * dh_i, cr, -ci)
    else:
        dc_r, dc_i = dh_r, dh_i
    if mixed:
        dur, dui = _mix_adjoint(ur, ui, dc_r, dc_i)
    else:
        dur, dui = _complex(2 * dc_r, 2 * dc_i, ur, -ui)
    norm_adjoint = tl.where(nonzero, dur * ur + dui * ui, 0)
    dxr += inverse_norm * (dur - norm_adjoint * ur)
    dxi += inverse_norm * (dui - norm_adjoint * ui)
    dk = tl.sum(dcenter_r * pr + dcenter_i * pi, axis=1)
    typed_gain = tl.full((1,), gain, x.dtype)
    dg = typed_gain * combined_profile * dk
    profile0, profile1 = tl.split(profile)
    other_profile = tl.join(profile1, profile0)
    typed_softener = tl.full((1,), softener, x.dtype)
    typed_peak = tl.full((1,), peak, x.dtype)
    radial_base = radius + typed_softener
    slope_profile = (-2 * inherited * radius / radial_base
                     + inherited * inherited * typed_softener / (radial_base * radial_base)) / typed_peak
    dq = (typed_gain * gate * dk)[:, None] * other_profile * slope_profile
    dxr, dxi = (dxr + 2 * dq * xr) * eligible[:, None], (dxi + 2 * dq * xi) * eligible[:, None]
    dpr, dpi = k[:, None] * dcenter_r, k[:, None] * dcenter_i
    parameter_projection = dpr * pr + dpi * pi
    dparam_r = parameter_norm * (dpr - parameter_projection * pr) * (1 - tanh_r * tanh_r)
    dparam_i = parameter_norm * (dpi - parameter_projection * pi) * (1 - tanh_i * tanh_i)
    output = row[:, None] * 4 + axis[None, :]
    tl.store(dx_ptr + output, _packed(dxr, dxi, rows), live[:, None])
    tl.store(dp_ptr + output, _packed(dparam_r, dparam_i, rows), live[:, None])
    tl.store(dg_ptr + row, dg, live)


class _FusedCharacter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, parameters, gate, direction, mixed, order):
        output = values.new_empty(values.shape)
        logdet = gate.new_empty(gate.shape)
        grid, count, bands, pairs, _, rows, _ = _geometry(values)
        _character_forward[grid](
            values, parameters, gate, output, logdet, count, direction * GAIN_CAP, SOFTENER, PROFILE_PEAK,
            mixed, order, bands, pairs, _strides(values), _strides(parameters), _strides(gate.unsqueeze(-1)), rows,
            num_warps=4, enable_fp_fusion=False,
        )
        ctx.mode = direction, mixed, order
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(values, parameters, gate)
        return output, logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, dy, dl):
        values, parameters, gate = ctx.saved_tensors
        direction, mixed, order = ctx.mode
        dx = values.new_empty(values.shape)
        dp = parameters.new_empty(parameters.shape)
        dg = gate.new_empty(gate.shape)
        grid, count, bands, pairs, _, rows, _ = _geometry(values)
        with torch.cuda.device(values.device):
            _character_backward[grid](
                values, parameters, gate, dy if dy is not None else values, dl if dl is not None else gate,
                dx, dp, dg, count, direction * GAIN_CAP, SOFTENER, PROFILE_PEAK, mixed, order, bands, pairs,
                _strides(values), _strides(parameters), _strides(gate.unsqueeze(-1)),
                _strides(dy) if dy is not None else (0, 0, 0, 0),
                _strides(dl.unsqueeze(-1)) if dl is not None else (0, 0, 0, 0),
                dy is not None, dl is not None, rows, num_warps=4, enable_fp_fusion=False,
            )
        return dx, dp, dg, None, None, None


def fused_character_displacement(values, parameters, gate, direction, geometry="mixed", order=1):
    supported = (
        geometry in ("mixed", "independent") and order in (1, 2) and direction in (-1, 1)
        and values.is_cuda and values.ndim in (2, 3, 4) and values.numel() != 0 and values.shape[-1] == 4
        and values.shape == parameters.shape and gate.shape == values.shape[:-1]
        and values.device == parameters.device == gate.device
        and values.dtype == parameters.dtype == gate.dtype and values.dtype in (torch.float32, torch.float64)
        and not torch._C._are_functorch_transforms_active()
    )
    if supported:
        with torch.cuda.device(values.device):
            return _FusedCharacter.apply(values, parameters, gate, direction, geometry == "mixed", order)
    return companion_character_displacement(values, parameters, gate, direction, geometry, order)


class FusedCompanionCharacterTransport(CompanionCharacterTransport):
    def _companion_action(self, values, parameters, gate, direction):
        if self.geometry == "rotation":
            return super()._companion_action(values, parameters, gate, direction)
        return fused_character_displacement(values, parameters, gate, direction, self.geometry, self.order)
