import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from torch.overrides import TorchFunctionMode

from src.candidates.adaptive_overlap_cycle_phase import AdaptiveOverlapCyclePhase, _last_pair, solve_weighted_cycle


@triton.jit
def _log_sum(a, b):
    return tl.maximum(a, b) + libdevice.log1p(libdevice.exp(-tl.abs(a - b)))


@triton.jit(do_not_specialize=["width", "keep"])
def _reduce(P, N, M, T, NP, NN, NM, NT, U, L, R, width, keep, tile: tl.constexpr):
    j = tl.program_id(0) * tile + tl.arange(0, tile)
    source = tl.program_id(1) * width
    target = tl.program_id(1) * keep + j
    active = j < keep
    i = 2 * j
    left = (i + width - 1) % width
    far_left = (i + width - 2) % width
    right = (i + 1) % width
    left_present = (i > 0) | (width % 2 == 0)
    right_present = i + 1 < width
    ap = tl.load(P + source + left, active, 0)
    an = tl.load(N + source + left, active, 0)
    bp = tl.load(P + source + i, active, 0)
    bn = tl.load(N + source + i, active, 0)
    cp = tl.load(P + source + right, active, 0)
    cn = tl.load(N + source + right, active, 0)
    a = _log_sum(ap, an)
    b = _log_sum(bp, bn)
    c = _log_sum(cp, cn)
    far = _log_sum(tl.load(P + source + far_left, active, 0), tl.load(N + source + far_left, active, 0))
    left_mass = tl.load(M + source + left, active, 0)
    right_mass = tl.load(M + source + right, active, 0)
    left_diagonal = _log_sum(left_mass, _log_sum(a, far))
    right_diagonal = _log_sum(right_mass, _log_sum(b, c))
    left_transfer = a + left_mass - left_diagonal
    right_transfer = b + right_mass - right_diagonal
    log_four: tl.constexpr = 1.3862943611198906188
    left_increase = _log_sum(left_transfer, log_four + ap + an - left_diagonal)
    right_increase = _log_sum(right_transfer, log_four + bp + bn - right_diagonal)
    mass = tl.load(M + source + i, active, 0)
    new_mass = tl.where(left_present, _log_sum(mass, left_increase), mass)
    new_mass = tl.where(right_present, _log_sum(new_mass, right_increase), new_mass)
    left_contrast = libdevice.tanh(0.5 * (ap - an))
    right_contrast = libdevice.tanh(0.5 * (bp - bn))
    left_rhs = tl.load(T + source + left, active, 0)
    right_rhs = tl.load(T + source + right, active, 0)
    new_rhs = (libdevice.exp(mass - new_mass) * tl.load(T + source + i, active, 0)
               - libdevice.exp(tl.where(left_present, left_transfer - new_mass, -float("inf"))) * left_contrast * left_rhs
               - libdevice.exp(tl.where(right_present, right_transfer - new_mass, -float("inf"))) * right_contrast * right_rhs)
    new_positive = tl.where(right_present, _log_sum(bp + cn, bn + cp) - right_diagonal, bp)
    new_negative = tl.where(right_present, _log_sum(bp + cp, bn + cn) - right_diagonal, bn)
    tl.store(NP + target, new_positive, active)
    tl.store(NN + target, new_negative, active)
    tl.store(NM + target, new_mass, active)
    tl.store(NT + target, new_rhs, active)
    tape = active & right_present
    tl.store(U + target, libdevice.exp(right_mass - right_diagonal) * right_rhs, tape)
    tl.store(L + target, libdevice.exp(b - right_diagonal) * right_contrast, tape)
    tl.store(R + target, libdevice.exp(c - right_diagonal) * libdevice.tanh(0.5 * (cp - cn)), tape)


@triton.jit
def _finish(P, N, M, T, OUT, batch, tile: tl.constexpr):
    sample = tl.program_id(0) * tile + tl.arange(0, tile)
    valid = sample < batch
    i = 2 * sample
    p = _log_sum(tl.load(P + i, valid, 0), tl.load(P + i + 1, valid, 0))
    n = _log_sum(tl.load(N + i, valid, 0), tl.load(N + i + 1, valid, 0))
    first = tl.load(M + i, valid, 0)
    last = tl.load(M + i + 1, valid, 0)
    u = tl.load(T + i, valid, 0)
    v = tl.load(T + i + 1, valid, 0)
    coupling = _log_sum(p, n)
    diag = _log_sum(last, coupling)
    transfer = coupling + last - diag
    new_mass = _log_sum(first, _log_sum(transfer, 1.3862943611198906188 + p + n - diag))
    contrast = libdevice.tanh(0.5 * (p - n))
    a = libdevice.exp(first - new_mass) * u - libdevice.exp(transfer - new_mass) * contrast * v
    b = libdevice.exp(last - diag) * v - libdevice.exp(coupling - diag) * contrast * a
    tl.store(OUT + i, a, valid)
    tl.store(OUT + i + 1, b, valid)


@triton.jit(do_not_specialize=["width", "keep"])
def _expand(X, U, L, R, OUT, width, keep, tile: tl.constexpr):
    j = tl.program_id(0) * tile + tl.arange(0, tile)
    src = tl.program_id(1) * keep
    dst = tl.program_id(1) * width + 2 * j
    left = tl.load(X + src + j, j < keep, 0)
    odd = 2 * j + 1 < width
    right = tl.load(X + src + (j + 1) % keep, odd, 0)
    rhs = tl.load(U + src + j, odd, 0)
    ratio_left = tl.load(L + src + j, odd, 0)
    ratio_right = tl.load(R + src + j, odd, 0)
    tl.store(OUT + dst, left, j < keep)
    tl.store(OUT + dst + 1, rhs - ratio_left * left - ratio_right * right, odd)


@triton.jit
def _reduce_vjp_core(ap, an, bp, bn, cp, cn, fp, fn, ml, mi, mr, left_rhs, rhs, right_rhs,
                     use_left, use_right, gp, gn, gm, gt, gu, gl, gr):
    a = _log_sum(ap, an)
    b = _log_sum(bp, bn)
    c = _log_sum(cp, cn)
    f = _log_sum(fp, fn)
    dl = _log_sum(ml, _log_sum(a, f))
    dr = _log_sum(mr, _log_sum(b, c))
    left = a + ml - dl
    right = b + mr - dr
    product_left = 1.3862943611198906188 + ap + an - dl
    product_right = 1.3862943611198906188 + bp + bn - dr
    added_left = _log_sum(left, product_left)
    added_right = _log_sum(right, product_right)
    new_mass = tl.where(use_left, _log_sum(mi, added_left), mi)
    new_mass = tl.where(use_right, _log_sum(new_mass, added_right), new_mass)
    center_coefficient = libdevice.exp(mi - new_mass)
    left_coefficient = libdevice.exp(tl.where(use_left, left - new_mass, -float("inf")))
    right_coefficient = libdevice.exp(tl.where(use_right, right - new_mass, -float("inf")))
    contrast_left = libdevice.tanh(0.5 * (ap - an))
    contrast_right = libdevice.tanh(0.5 * (bp - bn))
    contrast_far_right = libdevice.tanh(0.5 * (cp - cn))
    from_center = gt * center_coefficient * rhs
    from_left = -gt * left_coefficient * contrast_left * left_rhs
    from_right = -gt * right_coefficient * contrast_right * right_rhs
    g_mass = gm - from_center - from_left - from_right
    g_added_left = g_mass * libdevice.exp(tl.where(use_left, added_left - new_mass, -float("inf")))
    g_added_right = g_mass * libdevice.exp(tl.where(use_right, added_right - new_mass, -float("inf")))
    g_left = from_left + g_added_left * libdevice.exp(left - added_left)
    g_right = from_right + g_added_right * libdevice.exp(right - added_right)
    g_product_left = g_added_left * libdevice.exp(product_left - added_left)
    g_product_right = g_added_right * libdevice.exp(product_right - added_right)
    di = from_center + g_mass * center_coefficient
    dt = gt * center_coefficient
    dtl = -gt * left_coefficient * contrast_left
    dtr = -gt * right_coefficient * contrast_right
    dcl = -gt * left_coefficient * left_rhs
    dcr = -gt * right_coefficient * right_rhs

    tape_mass = libdevice.exp(mr - dr)
    tape_left = libdevice.exp(b - dr)
    tape_right = libdevice.exp(c - dr)
    tape_m_grad = gu * tape_mass * right_rhs
    tape_l_grad = gl * tape_left * contrast_right
    tape_r_grad = gr * tape_right * contrast_far_right
    dtr += gu * tape_mass
    dcr += gl * tape_left
    dcf = gr * tape_right

    gp_path = tl.where(use_right, gp, 0)
    gn_path = tl.where(use_right, gn, 0)
    plus = _log_sum(bp + cn, bn + cp)
    minus = _log_sum(bp + cp, bn + cn)
    gx = gp_path * libdevice.exp(bp + cn - plus)
    gy = gp_path * libdevice.exp(bn + cp - plus)
    gz = gn_path * libdevice.exp(bp + cp - minus)
    gh = gn_path * libdevice.exp(bn + cn - minus)
    gdl = -g_left - g_product_left
    gdr = -g_right - g_product_right - tape_m_grad - tape_l_grad - tape_r_grad - gp_path - gn_path
    ga = g_left + gdl * libdevice.exp(a - dl)
    gb = g_right + tape_l_grad + gdr * libdevice.exp(b - dr)
    gc = tape_r_grad + gdr * libdevice.exp(c - dr)
    gf = gdl * libdevice.exp(f - dl)
    dml = g_left + gdl * libdevice.exp(ml - dl)
    dmr = g_right + tape_m_grad + gdr * libdevice.exp(mr - dr)
    left_contrast_term = dcl * 0.5 * (1 - contrast_left * contrast_left)
    right_contrast_term = dcr * 0.5 * (1 - contrast_right * contrast_right)
    far_contrast_term = dcf * 0.5 * (1 - contrast_far_right * contrast_far_right)
    dap = ga * libdevice.exp(ap - a) + g_product_left + left_contrast_term
    dan = ga * libdevice.exp(an - a) + g_product_left - left_contrast_term
    dbp = gb * libdevice.exp(bp - b) + g_product_right + right_contrast_term + gx + gz + tl.where(use_right, 0, gp)
    dbn = gb * libdevice.exp(bn - b) + g_product_right - right_contrast_term + gy + gh + tl.where(use_right, 0, gn)
    dcp = gc * libdevice.exp(cp - c) + far_contrast_term + gy + gz
    dcn = gc * libdevice.exp(cn - c) - far_contrast_term + gx + gh
    dfp = gf * libdevice.exp(fp - f)
    dfn = gf * libdevice.exp(fn - f)
    return dbp, dbn, dap, dan, dcp, dcn, dfp, dfn, dml, di, dmr, dtl, dt, dtr


@triton.jit(do_not_specialize=["width", "keep", "batch"])
def _reduce_vjp(P, N, M, T, GP, GN, GM, GT, GU, GL, GR, flat, width, keep, batch, tile: tl.constexpr):
    j = tl.program_id(0) * tile + tl.arange(0, tile)
    sample = tl.program_id(1)
    source = sample * width
    target = sample * keep + j
    active = j < keep
    i = 2 * j
    left = (i + width - 1) % width
    far = (i + width - 2) % width
    right = (i + 1) % width
    use_left = (i > 0) | (width % 2 == 0)
    use_right = i + 1 < width
    tape = active & use_right
    values = _reduce_vjp_core(
        tl.load(P + source + left, active, 0), tl.load(N + source + left, active, 0),
        tl.load(P + source + i, active, 0), tl.load(N + source + i, active, 0),
        tl.load(P + source + right, active, 0), tl.load(N + source + right, active, 0),
        tl.load(P + source + far, active, 0), tl.load(N + source + far, active, 0),
        tl.load(M + source + left, active, 0), tl.load(M + source + i, active, 0), tl.load(M + source + right, active, 0),
        tl.load(T + source + left, active, 0), tl.load(T + source + i, active, 0), tl.load(T + source + right, active, 0),
        use_left, use_right,
        tl.load(GP + target, active, 0), tl.load(GN + target, active, 0), tl.load(GM + target, active, 0),
        tl.load(GT + target, active, 0), tl.load(GU + target, tape, 0), tl.load(GL + target, tape, 0), tl.load(GR + target, tape, 0),
    )
    for channel in tl.static_range(14):
        tl.store(flat + channel * batch * keep + target, values[channel], active)


@triton.jit(do_not_specialize=["width", "keep", "batch"])
def _merge_vjp(flat, P, N, M, T, width, keep, batch, tile: tl.constexpr):
    j = tl.program_id(0) * tile + tl.arange(0, tile)
    sample = tl.program_id(1)
    row = sample * keep + j
    neighbor = sample * keep + (j + 1) % keep
    channels = batch * keep
    valid = j < keep
    odd = 2 * j + 1 < width
    far_even = valid & ((j + 1 < keep) | (width % 2 == 0))
    first = flat + row
    next = flat + neighbor
    p_even = tl.load(first, valid, 0) + tl.load(next + 6 * channels, far_even, 0)
    n_even = tl.load(first + channels, valid, 0) + tl.load(next + 7 * channels, far_even, 0)
    p_odd = tl.load(first + 4 * channels, odd, 0) + tl.load(next + 2 * channels, odd, 0)
    n_odd = tl.load(first + 5 * channels, odd, 0) + tl.load(next + 3 * channels, odd, 0)
    m_even = tl.load(first + 9 * channels, valid, 0)
    t_even = tl.load(first + 12 * channels, valid, 0)
    m_odd = tl.load(first + 10 * channels, odd, 0) + tl.load(next + 8 * channels, odd, 0)
    t_odd = tl.load(first + 13 * channels, odd, 0) + tl.load(next + 11 * channels, odd, 0)
    destination = sample * width + 2 * j
    tl.store(P + destination, p_even, valid)
    tl.store(N + destination, n_even, valid)
    tl.store(M + destination, m_even, valid)
    tl.store(T + destination, t_even, valid)
    tl.store(P + destination + 1, p_odd, odd)
    tl.store(N + destination + 1, n_odd, odd)
    tl.store(M + destination + 1, m_odd, odd)
    tl.store(T + destination + 1, t_odd, odd)


@triton.jit(do_not_specialize=["width", "keep"])
def _expand_vjp(X, L, R, G, OUT, U, GL, GR, width, keep, tile: tl.constexpr):
    j = tl.program_id(0) * tile + tl.arange(0, tile)
    reduced = tl.program_id(1) * keep
    expanded = tl.program_id(1) * width
    previous = (j + keep - 1) % keep
    valid = j < keep
    odd = 2 * j + 1 < width
    prev_present = valid & (2 * previous + 1 < width)
    left = tl.load(X + reduced + j, valid, 0)
    right = tl.load(X + reduced + (j + 1) % keep, odd, 0)
    adjacent = tl.load(G + expanded + 2 * j + 1, odd, 0)
    preceding = tl.load(G + expanded + 2 * previous + 1, prev_present, 0)
    left_ratio = tl.load(L + reduced + j, odd, 0)
    prev_ratio = tl.load(R + reduced + previous, prev_present, 0)
    dual = tl.load(G + expanded + 2 * j, valid, 0) - left_ratio * adjacent - prev_ratio * preceding
    tl.store(OUT + reduced + j, dual, valid)
    tl.store(U + reduced + j, adjacent, odd)
    tl.store(GL + reduced + j, -left * adjacent, odd)
    tl.store(GR + reduced + j, -right * adjacent, odd)


def _solve(positive, negative, mass, rhs_ratio, save=False):
    shape = positive.shape
    state = tuple(value.reshape(-1, value.shape[-1]).contiguous() for value in (positive, negative, mass, rhs_ratio))
    batch, width = state[0].shape
    history = []
    tile = 128
    while width > 2:
        keep = (width + 1) // 2
        values = tuple(positive.new_empty((batch, keep)) for _ in range(7))
        _reduce[(triton.cdiv(keep, tile), batch)](*state, *values, width, keep, tile, enable_fp_fusion=False)
        history.append((state, values[4:], width, keep))
        state = values[:4]
        width = keep
    solution = positive.new_empty((batch, width))
    _finish[(triton.cdiv(batch, tile),)](*state, solution, batch, tile, enable_fp_fusion=False)
    solutions = []
    for _, tape, width, keep in reversed(history):
        if save:
            solutions.append(solution)
        expanded = positive.new_empty((batch, width))
        _expand[(triton.cdiv(keep, tile), batch)](solution, *tape, expanded, width, keep, tile, enable_fp_fusion=False)
        solution = expanded
    if save:
        return solution.reshape(shape), history, tuple(reversed(solutions)), state
    return solution.reshape(shape)


class _ImplicitSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positive, negative, mass, rhs_ratio):
        solution = _solve(positive, negative, mass, rhs_ratio)
        ctx.save_for_backward(positive, negative, mass, rhs_ratio, solution)
        return solution

    @staticmethod
    def backward(ctx, cotangent):
        positive, negative, mass, rhs_ratio, solution = ctx.saved_tensors
        if torch.is_grad_enabled():
            state = (positive, negative, mass, rhs_ratio)
            variables = tuple(value for value, need in zip(state, ctx.needs_input_grad, strict=True) if need)
            derivatives = iter(torch.autograd.grad(solve_weighted_cycle(*state), variables, cotangent, create_graph=True))
            return tuple(next(derivatives) if need else None for need in ctx.needs_input_grad)
        p, n, m, ratio, x, gradient = [value.double() for value in (positive, negative, mass, rhs_ratio, solution, cotangent)]
        log_rhs = gradient.abs().log() - m
        largest = log_rhs.amax(dim=-1, keepdim=True)
        scale = torch.where(largest.isfinite(), largest, 0)
        dual = _solve(p, n, m, gradient.sign() * (log_rhs - scale).exp())
        next_dual, next_x = dual.roll(-1, dims=-1), x.roll(-1, dims=-1)
        grad_p = -(p + scale).exp() * (dual + next_dual) * (x + next_x)
        grad_n = -(n + scale).exp() * (dual - next_dual) * (x - next_x)
        grad_r = (m + scale).exp() * dual
        grad_m = grad_r * (ratio - x)
        return tuple(value.to(positive.dtype) for value in (grad_p, grad_n, grad_m, grad_r))


def _tape_vjp(cotangent, terminal, transitions, levels):
    batch = terminal[0].shape[0]
    dual = cotangent.reshape(batch, -1).contiguous()
    tape_duals = []
    tile = 128
    for (width, keep), transition in zip(levels, transitions, strict=True):
        _, tape, intermediate = transition
        results = tuple(dual.new_empty((batch, keep)) for _ in range(4))
        _expand_vjp[(triton.cdiv(keep, tile), batch)](
            intermediate, *tape[1:], dual, *results, width, keep, tile, enable_fp_fusion=False)
        dual = results[0]
        tape_duals.append(results[1:])
    with torch.enable_grad():
        leaves = tuple(value.detach().requires_grad_(True) for value in terminal)
        result = torch.autograd.grad(_last_pair(*leaves), leaves, dual)
    for (width, keep), transition, tape_dual in reversed(list(zip(levels, transitions, tape_duals, strict=True))):
        state = transition[0]
        flat = dual.new_empty((14, batch, keep))
        grid = (triton.cdiv(keep, tile), batch)
        _reduce_vjp[grid](*state, *result, *tape_dual, flat, width, keep, batch, tile, enable_fp_fusion=False)
        result = tuple(dual.new_empty((batch, width)) for _ in range(4))
        _merge_vjp[grid](flat, *result, width, keep, batch, tile)
    return tuple(value.reshape(cotangent.shape) for value in result)


class _TapeSolve(torch.autograd.Function):
    @staticmethod
    def forward(ctx, positive, negative, mass, rhs_ratio):
        inputs = (positive, negative, mass, rhs_ratio)
        solution, history, intermediate, terminal = _solve(*inputs, save=True)
        ctx.levels = tuple((width, keep) for _, _, width, keep in history)
        transitions = tuple(value for (state, tape, _, _), retained in zip(history, intermediate, strict=True)
                            for value in (*state, *tape, retained))
        ctx.save_for_backward(*inputs, *terminal, *transitions)
        return solution

    @staticmethod
    def backward(ctx, cotangent):
        inputs = ctx.saved_tensors[:4]
        if torch.is_grad_enabled():
            variables = tuple(value for value, need in zip(inputs, ctx.needs_input_grad, strict=True) if need)
            derivatives = iter(torch.autograd.grad(solve_weighted_cycle(*inputs), variables, cotangent, create_graph=True))
            return tuple(next(derivatives) if need else None for need in ctx.needs_input_grad)
        saved = ctx.saved_tensors
        transitions = [(saved[start:start + 4], saved[start + 4:start + 7], saved[start + 7])
                       for start in range(8, len(saved), 8)]
        return _tape_vjp(cotangent, saved[4:8], transitions, ctx.levels)


class _PreparedSign(TorchFunctionMode):
    def __init__(self, sign):
        self.sign = sign

    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is torch.Tensor.new_tensor and len(args) == 2 and args[1] == (1.0, -1.0) and not kwargs:
            return self.sign.to(args[0])
        return function(*args, **({} if kwargs is None else kwargs))


class PreparedCycleSign:
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("cycle_conjugation_sign", torch.tensor((1.0, -1.0)), persistent=False)

    def _transform(self, inputs, direction):
        if inputs.is_cuda and torch.cuda.is_current_stream_capturing():
            with _PreparedSign(self.cycle_conjugation_sign):
                return super()._transform(inputs, direction)
        return super()._transform(inputs, direction)


class FusedAdaptiveOverlapCyclePhase(PreparedCycleSign, AdaptiveOverlapCyclePhase):
    _solver = _TapeSolve

    def _phase_lift(self, log_weight, positive, negative, log_mass, rhs_ratio):
        if (not positive.is_cuda or positive.dtype != torch.float32 or not positive.numel()
                or positive.numel() // positive.shape[-1] > 65535):
            return super()._phase_lift(log_weight, positive, negative, log_mass, rhs_ratio)
        state = (positive, negative, log_mass, rhs_ratio)
        solution = self._solver.apply(*state) if torch.is_grad_enabled() and any(item.requires_grad for item in state) else _solve(*state)
        neighbor = solution.roll(-1, dims=-1)
        return log_weight.exp() * torch.stack((solution + neighbor, solution - neighbor), dim=-1)


class ImplicitFusedAdaptiveOverlapCyclePhase(FusedAdaptiveOverlapCyclePhase):
    _solver = _ImplicitSolve
