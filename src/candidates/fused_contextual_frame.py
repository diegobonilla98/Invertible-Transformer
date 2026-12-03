import math

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda import libdevice

from src.candidates.companion_kernel import _row_offset, _strides
from src.candidates.companion_kernel_character import fused_character_displacement
from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport
from src.candidates.learned_companion_frame import LearnableCompanionBasis
from src.candidates.orthogonal_anchor_transport import smooth_step


@triton.jit
def _quat_sign(row, col, right: tl.constexpr):
    sign = 1 - 2 * ((10318 >> (4 * row + col)) & 1)
    if right:
        sign = sign * tl.where((row == 0) != (col == 0), -1, 1)
    return sign


@triton.jit
def _quat_matrix(q, right: tl.constexpr, rows: tl.constexpr):
    even, odd = tl.split(tl.reshape(q, (rows, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    axis = tl.arange(0, 4)
    row, col = axis[:, None], axis[None, :]
    coordinate = row ^ col
    entry = tl.where(coordinate[None, :, :] == 0, a[:, None, None],
                     tl.where(coordinate[None, :, :] == 1, b[:, None, None],
                              tl.where(coordinate[None, :, :] == 2, c[:, None, None], d[:, None, None])))
    return entry * _quat_sign(row, col, right)[None, :, :]


@triton.jit
def _quat_adjoint(dmatrix, right: tl.constexpr, rows: tl.constexpr):
    axis = tl.arange(0, 4)
    row, col = axis[:, None], axis[None, :]
    signed = dmatrix * _quat_sign(row, col, right)[None, :, :]
    coordinate = (row ^ col)[None, :, :]
    adjoint = tl.where(coordinate[:, None, :, :] == axis[None, :, None, None], signed[:, None, :, :], 0)
    return tl.sum(tl.sum(adjoint, axis=3), axis=2)


@triton.jit
def _small_matmul(left, right):
    return tl.sum(left[:, :, :, None] * right[:, None, :, :], axis=2)


@triton.jit
def _small_transpose(matrix):
    return tl.permute(matrix, (0, 2, 1))


@triton.jit
def _step_profile(x):
    clipped = tl.minimum(tl.maximum(x, 0), 1)
    return clipped * clipped * (3 - 2 * clipped), tl.where((x > 0) & (x < 1), 6 * clipped * (1 - clipped), 0)


@triton.jit
def _product_of_faces(faces, rows: tl.constexpr):
    even, odd = tl.split(tl.reshape(faces, (rows, 2, 2)))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    remaining_even = tl.join((third * second) * fourth, (first * second) * fourth)
    remaining_odd = tl.join((first * third) * fourth, (first * third) * second)
    remaining = tl.reshape(tl.join(remaining_even, remaining_odd), (rows, 4))
    return (first * second) * (third * fourth), remaining


@triton.jit
def _phase_prefix(x_ptr, p_ptr, g_ptr, c_ptr, count, cap: tl.constexpr, margin: tl.constexpr,
                  bands: tl.constexpr, pairs: tl.constexpr, x_stride: tl.constexpr,
                  p_stride: tl.constexpr, g_stride: tl.constexpr, c_stride: tl.constexpr, rows: tl.constexpr):
    row = tl.program_id(0) * rows + tl.arange(0, rows)
    axis = tl.arange(0, 4)
    mat_axis = tl.arange(0, 16)
    live = row < count
    x_base = _row_offset(row, bands, pairs, x_stride)
    p_base = _row_offset(row, bands, pairs, p_stride)
    g_base = _row_offset(row, bands, pairs, g_stride)
    c_base = _row_offset(row, bands, pairs, c_stride)
    x = tl.load(x_ptr + x_base[:, None] + axis[None, :] * x_stride[3], live[:, None], 0)
    one = tl.load(p_ptr + p_base[:, None] + (axis[None, :] - 1) * p_stride[3],
                  live[:, None] & (axis[None, :] > 0), 0)
    two = tl.load(p_ptr + p_base[:, None] + (axis[None, :] + 2) * p_stride[3],
                  live[:, None] & (axis[None, :] > 0), 0)
    core_values = tl.load(c_ptr + c_base[:, None] + (mat_axis[None, :] // 4) * c_stride[3]
                          + (mat_axis[None, :] % 4) * c_stride[4], live[:, None], 0)
    gate = tl.load(g_ptr + g_base, live, 0)
    valid = tl.min((tl.abs(x) <= 1).to(tl.int32), axis=1) > 0
    safe = tl.where(valid[:, None], x, 0)
    first, second = libdevice.tanh(one), libdevice.tanh(two)
    scale = tl.full((1,), cap, x.dtype)
    first_raw = tl.where(axis[None, :] == 0, 1, scale * first)
    second_raw = tl.where(axis[None, :] == 0, 1, scale * second)
    norm_first = libdevice.rsqrt(tl.sum(first_raw * first_raw, axis=1))
    norm_second = libdevice.rsqrt(tl.sum(second_raw * second_raw, axis=1))
    q_first, q_second = first_raw * norm_first[:, None], second_raw * norm_second[:, None]
    lmat, rmat = _quat_matrix(q_first, False, rows), _quat_matrix(q_second, True, rows)
    core = tl.reshape(core_values, (rows, 4, 4))
    local = _small_matmul(lmat, rmat)
    basis = _small_matmul(core, local)
    rotated = tl.sum(safe[:, :, None] * basis, axis=1)
    plane = axis < 2
    energy_first = tl.sum(tl.where(plane[None, :], rotated * rotated, 0), axis=1)
    energy_second = tl.sum(tl.where(plane[None, :], 0, rotated * rotated), axis=1)
    projection_first = tl.sum(tl.where(plane[None, None, :], basis * basis, 0), axis=2)
    projection_second = tl.sum(tl.where(plane[None, None, :], 0, basis * basis), axis=2)
    bound_a = projection_first * energy_first[:, None]
    bound_b = projection_second * energy_second[:, None]
    gap = 1 - bound_a - bound_b
    discriminant = gap * gap - 4 * bound_a * bound_b
    typed_margin = tl.full((1,), margin, x.dtype)
    face_gap, dface_gap = _step_profile(gap / typed_margin)
    face_discriminant, dface_discriminant = _step_profile(discriminant / (typed_margin * typed_margin))
    profile, remaining = _product_of_faces(face_gap * face_discriminant, rows)
    return (row, axis, mat_axis, live, valid, safe, gate, first, second, q_first, q_second, norm_first, norm_second,
            core, lmat, rmat, local, basis, rotated, energy_first, energy_second, projection_first,
            projection_second, bound_a, bound_b, gap, face_gap, dface_gap, face_discriminant,
            dface_discriminant, profile, remaining)


@triton.jit
def _frame_forward(x_ptr, p_ptr, g_ptr, c_ptr, w_ptr, a_ptr, q_ptr, count, cap: tl.constexpr,
                   margin: tl.constexpr, bands: tl.constexpr, pairs: tl.constexpr, x_stride: tl.constexpr,
                   p_stride: tl.constexpr, g_stride: tl.constexpr, c_stride: tl.constexpr, rows: tl.constexpr):
    (row, axis, mat_axis, live, valid, _safe, gate, _one, _two, _q1, _q2, _n1, _n2, _core,
     _lmat, _rmat, _local, basis, rotated, _s1, _s2, _pa, _pb, _a, _b, _gap, _fg, _dfg, _fd,
     _dfd, profile, _remaining) = _phase_prefix(
        x_ptr, p_ptr, g_ptr, c_ptr, count, cap, margin, bands, pairs, x_stride, p_stride, g_stride, c_stride, rows)
    tl.store(w_ptr + row[:, None] * 4 + axis[None, :], rotated, live[:, None])
    tl.store(a_ptr + row, gate * profile * valid, live)
    tl.store(q_ptr + row[:, None] * 16 + mat_axis[None, :], tl.reshape(basis, (rows, 16)), live[:, None])


@triton.jit
def _frame_backward(x_ptr, p_ptr, g_ptr, c_ptr, dw_ptr, da_ptr, dq_ptr, dx_ptr, dp_ptr, dg_ptr, dc_ptr,
                    count, cap: tl.constexpr, margin: tl.constexpr, bands: tl.constexpr, pairs: tl.constexpr,
                    x_stride: tl.constexpr, p_stride: tl.constexpr, g_stride: tl.constexpr,
                    c_stride: tl.constexpr, dw_stride: tl.constexpr, da_stride: tl.constexpr,
                    dq_stride: tl.constexpr, core_trainable: tl.constexpr, rows: tl.constexpr):
    (row, axis, mat_axis, live, valid, safe, gate, first, second, q1, q2, n1, n2, core, lmat, rmat,
     local, basis, rotated, energy_first, energy_second, projection_first, projection_second, bound_a,
     bound_b, gap, face_gap, dface_gap, face_discriminant, dface_discriminant, profile,
     remaining) = _phase_prefix(
        x_ptr, p_ptr, g_ptr, c_ptr, count, cap, margin, bands, pairs, x_stride, p_stride, g_stride, c_stride, rows)
    grad_w = tl.load(dw_ptr + _row_offset(row, bands, pairs, dw_stride)[:, None]
                     + axis[None, :] * dw_stride[3], live[:, None], 0)
    grad_gate = tl.load(da_ptr + _row_offset(row, bands, pairs, da_stride), live, 0)
    grad_q = tl.load(dq_ptr + _row_offset(row, bands, pairs, dq_stride)[:, None]
                     + (mat_axis[None, :] // 4) * dq_stride[3] + (mat_axis[None, :] % 4) * dq_stride[4],
                     live[:, None], 0)
    typed_margin = tl.full((1,), margin, safe.dtype)
    face_adjoint = (grad_gate * gate * valid)[:, None] * remaining
    discriminant_adjoint = face_adjoint * face_gap * dface_discriminant / (typed_margin * typed_margin)
    gap_adjoint = face_adjoint * face_discriminant * dface_gap / typed_margin + 2 * gap * discriminant_adjoint
    a_adjoint = -gap_adjoint - 4 * bound_b * discriminant_adjoint
    b_adjoint = -gap_adjoint - 4 * bound_a * discriminant_adjoint
    d_energy_first = tl.sum(a_adjoint * projection_first, axis=1)
    d_energy_second = tl.sum(b_adjoint * projection_second, axis=1)
    plane = axis < 2
    energy_adjoint = tl.where(plane[None, :], d_energy_first[:, None], d_energy_second[:, None])
    dw = grad_w + 2 * rotated * energy_adjoint
    face_a = a_adjoint * energy_first[:, None]
    face_b = b_adjoint * energy_second[:, None]
    profile_adjoint = tl.where(plane[None, None, :], face_a[:, :, None], face_b[:, :, None])
    dq = tl.reshape(grad_q, (rows, 4, 4)) + 2 * basis * profile_adjoint + safe[:, :, None] * dw[:, None, :]
    dx = tl.sum(dw[:, None, :] * basis, axis=2) * valid[:, None]
    dg = grad_gate * profile * valid
    dlocal = _small_matmul(_small_transpose(core), dq)
    dl = _small_matmul(dlocal, _small_transpose(rmat))
    dr = _small_matmul(_small_transpose(lmat), dlocal)
    dq1, dq2 = _quat_adjoint(dl, False, rows), _quat_adjoint(dr, True, rows)
    dot_first = tl.sum(dq1 * q1, axis=1)
    dot_second = tl.sum(dq2 * q2, axis=1)
    typed_cap = tl.full((1,), cap, safe.dtype)
    dp_first = typed_cap * n1[:, None] * (dq1 - dot_first[:, None] * q1) * (1 - first * first)
    dp_second = typed_cap * n2[:, None] * (dq2 - dot_second[:, None] * q2) * (1 - second * second)
    tl.store(dx_ptr + row[:, None] * 4 + axis[None, :], dx, live[:, None])
    tl.store(dp_ptr + row[:, None] * 6 + axis[None, :] - 1, dp_first, live[:, None] & (axis[None, :] > 0))
    tl.store(dp_ptr + row[:, None] * 6 + axis[None, :] + 2, dp_second, live[:, None] & (axis[None, :] > 0))
    tl.store(dg_ptr + row, dg, live)
    if core_trainable:
        dc = _small_matmul(dq, _small_transpose(local))
        tl.store(dc_ptr + row[:, None] * 16 + mat_axis[None, :], tl.reshape(dc, (rows, 16)), live[:, None])


def _matrix_stride(value):
    return (0,) * (5 - value.ndim) + value.stride()


def _launch_shape(x):
    shape = (1,) * (4 - x.ndim) + x.shape
    _, bands, pairs, _ = shape
    count = x.numel() // 4
    rows = 16
    return (triton.cdiv(count, rows),), count, bands, pairs, rows


class _FusedFramePrefix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, frame, gate, core, cap, margin):
        grid, count, bands, pairs, rows = _launch_shape(x)
        rotated = x.new_empty(x.shape)
        guarded_gate = gate.new_empty(gate.shape)
        basis = x.new_empty((*x.shape[:-1], 4, 4))
        with torch.cuda.device(x.device):
            _frame_forward[grid](
                x, frame, gate, core, rotated, guarded_gate, basis, count, cap, margin, bands, pairs,
                _strides(x), _strides(frame), _strides(gate.unsqueeze(-1)), _matrix_stride(core), rows,
                num_warps=4, enable_fp_fusion=False,
            )
        ctx.cap_and_margin = cap, margin
        ctx.save_for_backward(x, frame, gate, core)
        return rotated, guarded_gate, basis

    @staticmethod
    @once_differentiable
    def backward(ctx, dw, da, dq):
        x, frame, gate, core = ctx.saved_tensors
        cap, margin = ctx.cap_and_margin
        grid, count, bands, pairs, rows = _launch_shape(x)
        dx = x.new_empty(x.shape)
        dp = frame.new_empty(frame.shape)
        dg = gate.new_empty(gate.shape)
        core_trainable = ctx.needs_input_grad[3]
        dc = core.new_empty(core.shape) if core_trainable else None
        with torch.cuda.device(x.device):
            _frame_backward[grid](
                x, frame, gate, core, dw, da, dq, dx, dp, dg, dc if core_trainable else core, count, cap, margin,
                bands, pairs, _strides(x), _strides(frame), _strides(gate.unsqueeze(-1)), _matrix_stride(core),
                _strides(dw), _strides(da.unsqueeze(-1)), _matrix_stride(dq), core_trainable, rows,
                num_warps=4, enable_fp_fusion=False,
            )
        return dx, dp, dg, dc, None, None


def _native_prefix(x, frame, gate, core, cap, margin, products):
    local = cap * frame.tanh().unflatten(-1, (2, 3))
    left, right = LearnableCompanionBasis._normalize(local).unbind(dim=-2)
    product = (left[..., :, None] * right[..., None, :]).flatten(-2) @ products.to(x)
    basis = core @ product.unflatten(-1, (4, 4))
    valid = (x.detach().abs() <= 1).all(dim=-1, keepdim=True)
    safe = torch.where(valid, x, 0)
    rotated = (safe[..., None, :] @ basis).squeeze(-2)
    radii = rotated.unflatten(-1, (2, 2)).square().sum(dim=-1)
    projection = basis.unflatten(-1, (2, 2)).square().sum(dim=-1)
    first, second = (projection * radii[..., None, :]).unbind(dim=-1)
    gap = 1 - first - second
    square_gap = gap.square() - 4 * first * second
    faces = smooth_step(gap / margin) * smooth_step(square_gap / margin**2)
    f0, f1, f2, f3 = faces.unbind(-1)
    return rotated, gate * ((f0 * f1) * (f2 * f3)) * valid.squeeze(-1), basis


def fused_contextual_prefix(x, frame, gate, core, cap, margin, products):
    supported = (
        x.is_cuda and x.ndim in (2, 3, 4) and x.numel() > 0 and x.shape[-1] == 4
        and frame.shape == (*x.shape[:-1], 6) and gate.shape == x.shape[:-1]
        and x.dtype in (torch.float32, torch.float64) and x.dtype == frame.dtype == gate.dtype == core.dtype
        and x.device == frame.device == gate.device == core.device
        and 0 < cap <= 1e6 and math.isfinite(margin) and 1e-8 <= margin <= 1
        and not torch._C._are_functorch_transforms_active()
    )
    if supported:
        expanded_core = core.expand(*x.shape[:-1], 4, 4)
        return _FusedFramePrefix.apply(x, frame, gate, expanded_core, cap, margin)
    return _native_prefix(x, frame, gate, core, cap, margin, products)


class FusedContextualCompanionFrameTransport(ContextualCompanionFrameTransport):
    def _companion_action(self, values, parameters, gate, direction):
        if self.geometry == "rotation":
            return super()._companion_action(values, parameters, gate, direction)
        angular, frame = parameters.split((self.band_width, self.frame_channels), dim=-1)
        core = self.companion_basis(frame)
        coordinates, guarded_gate, basis = fused_contextual_prefix(
            values, frame, gate, core, self.frame_cap, 1 - self.guard_inner**2, self.companion_basis.products,
        )
        delta, logdet = fused_character_displacement(coordinates, angular, guarded_gate, direction, self.geometry, self.order)
        return (delta[..., None, :] @ basis.mT).squeeze(-2), logdet
