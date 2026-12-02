import math

import torch
from torch import nn
from torch.autograd.function import once_differentiable


def _spectral_terms(singular, a):
    normalized_reciprocal = torch.hypot(singular, torch.ones_like(singular)).reciprocal()
    delta = normalized_reciprocal.square()
    ratio_square = a + (1 - a) * delta
    ratio = ratio_square.sqrt()
    gram_differences = a + (1 - a) * delta[..., :, None] * delta[..., None, :]
    return normalized_reciprocal, delta, ratio, gram_differences


def _inverse_singular(singular, a):
    squared = singular.square()
    small = squared.clamp_max(1)
    bias = 1 - small
    low = 2 / ((bias.square() + 4 * a * small).sqrt() + bias)
    reciprocal = squared.clamp_min(1).reciprocal()
    shift = reciprocal - 1
    high = ((shift.square() + 4 * a * reciprocal).sqrt() - shift) / (2 * a)
    return singular * torch.where(squared <= 1, low, high).sqrt()


def _matrix_pullback(grad, left, right_h, singular, a, reciprocal, ratio, inverse):
    projected = grad @ right_h.mT
    coordinates = left.mT @ projected
    symmetric = 0.5 * (coordinates + coordinates.mT)
    skew = 0.5 * (coordinates - coordinates.mT)
    normalized = singular * reciprocal
    cross = normalized[..., :, None] * reciprocal[..., None, :]
    average = 0.5 * (ratio[..., :, None] + ratio[..., None, :])
    factor = (a - 1) / (4 * average)
    minus_difference = average + factor * (cross + cross.mT).square()
    plus_difference = average + factor * (cross - cross.mT).square()
    if inverse:
        minus_difference = minus_difference.reciprocal()
        plus_difference = plus_difference.reciprocal()
    core = left @ (minus_difference * symmetric + plus_difference * skew)
    if left.shape[-2] > left.shape[-1]:
        residual_ratio = ratio.reciprocal() if inverse else ratio
        core = core + (projected - left @ coordinates) * residual_ratio[..., None, :]
    return core @ right_h, coordinates.diagonal(dim1=-2, dim2=-1)


class _SingularValueMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, inverse, qr):
        if qr:
            basis, triangular = torch.linalg.qr(x, mode="reduced")
            left, singular, right_h = torch.linalg.svd(triangular, full_matrices=False)
            left = basis @ left
        else:
            left, singular, right_h = torch.linalg.svd(x, full_matrices=False)
        input_values = _inverse_singular(singular, a) if inverse else singular
        reciprocal, delta, ratio, gram_differences = _spectral_terms(input_values, a)
        output_values = input_values if inverse else singular * ratio
        output = (left * output_values[..., None, :]) @ right_h
        shape_factor = x.shape[-2] - x.shape[-1] - 1
        logdet = gram_differences.log().triu().sum(dim=(-2, -1)) + shape_factor * ratio.log().sum(dim=-1)
        ctx.inverse = inverse
        ctx.shape_factor = shape_factor
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(left, input_values, right_h, a, reciprocal, delta, ratio, gram_differences)
        return output, -logdet if inverse else logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, grad_logdet):
        left, singular, right_h, a, reciprocal, delta, ratio, gram_differences = ctx.saved_tensors
        diagonal = gram_differences.diagonal(dim1=-2, dim2=-1)
        scalar_derivative = diagonal / ratio
        parameter_derivative = singular * (1 - delta) / (2 * ratio)
        if ctx.inverse:
            parameter_derivative = -parameter_derivative / scalar_derivative
        grad_x = None
        grad_a = torch.zeros_like(a)
        if grad_output is not None:
            grad_x, singular_probes = _matrix_pullback(
                grad_output, left, right_h, singular, a, reciprocal, ratio, ctx.inverse
            )
            grad_a = grad_a + (singular_probes * parameter_derivative).sum()
        if grad_logdet is not None:
            ratio_inverse_square = ratio.square().reciprocal()
            gram_gradient = (delta[..., None, :] / gram_differences).sum(dim=-1) + delta / diagonal
            delta_gradient = (1 - a) * (gram_gradient + 0.5 * ctx.shape_factor * ratio_inverse_square)
            spectral_gradient = -2 * singular * delta.square() * delta_gradient
            pair_delta = delta[..., :, None] * delta[..., None, :]
            parameter_logdet = ((1 - pair_delta) / gram_differences).triu().sum(dim=(-2, -1))
            parameter_logdet = parameter_logdet + 0.5 * ctx.shape_factor * (
                (1 - delta) * ratio_inverse_square
            ).sum(dim=-1)
            if ctx.inverse:
                parameter_logdet = -parameter_logdet - (spectral_gradient * parameter_derivative).sum(dim=-1)
                spectral_gradient = -spectral_gradient / scalar_derivative
            logdet_gradient = (left * (grad_logdet[..., None] * spectral_gradient)[..., None, :]) @ right_h
            grad_x = logdet_gradient if grad_x is None else grad_x + logdet_gradient
            grad_a = grad_a + (grad_logdet * parameter_logdet).sum()
        return grad_x, grad_a, None, None


class _GramSpectralMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a, inverse, rayleigh):
        scale = x.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1)
        reduced = x / scale
        eigenvalues, vectors = torch.linalg.eigh(reduced.mT @ reduced)
        if rayleigh:
            reduced_coordinates = reduced @ vectors
            singular = reduced_coordinates.norm(dim=-2) * scale[..., 0]
            coordinates = reduced_coordinates * scale
        else:
            singular = eigenvalues.clamp_min(0).sqrt() * scale[..., 0]
            coordinates = x @ vectors
        if inverse:
            singular = _inverse_singular(singular, a)
        _, delta, ratio, gram_differences = _spectral_terms(singular, a)
        residual_scale = (a - 1) * (1 - delta) / (1 + ratio)
        if inverse:
            residual_scale = -residual_scale / ratio
        output = x + (coordinates * residual_scale[..., None, :]) @ vectors.mT
        shape_factor = x.shape[-2] - x.shape[-1] - 1
        logdet = gram_differences.log().triu().sum(dim=(-2, -1)) + shape_factor * ratio.log().sum(dim=-1)
        ctx.inverse = inverse
        ctx.shape_factor = shape_factor
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(vectors, coordinates, a, delta, ratio, gram_differences, residual_scale)
        return output, -logdet if inverse else logdet

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output, grad_logdet):
        vectors, coordinates, a, delta, ratio, gram_differences, residual_scale = ctx.saved_tensors
        diagonal = gram_differences.diagonal(dim1=-2, dim2=-1)
        pair_delta = delta[..., :, None] * delta[..., None, :]
        grad_x = None
        grad_a = torch.zeros_like(a)
        if grad_output is not None:
            projected = grad_output @ vectors
            product = coordinates.mT @ projected
            symmetric = 0.5 * (product + product.mT)
            loewner = (a - 1) * pair_delta / (ratio[..., :, None] + ratio[..., None, :])
            parameter_derivative = (1 - delta) / (2 * ratio)
            if ctx.inverse:
                ratio_product = ratio[..., :, None] * ratio[..., None, :]
                loewner = -loewner / (ratio_product * gram_differences)
                parameter_derivative = -(1 - delta) / (2 * ratio * diagonal)
            gram_gradient = coordinates @ (2 * loewner * symmetric)
            grad_x = grad_output + (projected * residual_scale[..., None, :] + gram_gradient) @ vectors.mT
            grad_a = grad_a + (product.diagonal(dim1=-2, dim2=-1) * parameter_derivative).sum()
        if grad_logdet is not None:
            ratio_inverse_square = ratio.square().reciprocal()
            gram_gradient = (delta[..., None, :] / gram_differences).sum(dim=-1) + delta / diagonal
            delta_gradient = (1 - a) * (gram_gradient + 0.5 * ctx.shape_factor * ratio_inverse_square)
            eigenvalue_gradient = -delta.square() * delta_gradient
            parameter_logdet = ((1 - pair_delta) / gram_differences).triu().sum(dim=(-2, -1))
            parameter_logdet = parameter_logdet + 0.5 * ctx.shape_factor * (
                (1 - delta) * ratio_inverse_square
            ).sum(dim=-1)
            if ctx.inverse:
                parameter_path = delta * (1 - delta).square() * delta_gradient / diagonal
                parameter_logdet = -parameter_logdet - parameter_path.sum(dim=-1)
                eigenvalue_gradient = -eigenvalue_gradient / diagonal
            weighted = 2 * grad_logdet[..., None] * eigenvalue_gradient
            logdet_gradient = (coordinates * weighted[..., None, :]) @ vectors.mT
            grad_x = logdet_gradient if grad_x is None else grad_x + logdet_gradient
            grad_a = grad_a + (grad_logdet * parameter_logdet).sum()
        return grad_x, grad_a, None, None


class SingularValueTransport(nn.Module):
    def __init__(self, initial_a=1.3, log_bound=0.9, backend="svd", normalize_by_size=False):
        super().__init__()
        if not math.isfinite(initial_a) or initial_a <= 0 or not math.isfinite(log_bound) or log_bound <= 0:
            raise ValueError("the initial scale and log bound must be positive finite scalars")
        log_shape = math.log(initial_a) / log_bound
        if abs(log_shape) >= 1:
            raise ValueError("the initial scale must lie strictly inside the configured bound")
        if backend not in ("svd", "qr", "gram", "gram_rayleigh"):
            raise ValueError("choose an svd, qr, gram or gram_rayleigh spectral backend")
        self.log_bound = log_bound
        self.backend = backend
        self.normalize_by_size = normalize_by_size
        self.shape = nn.Parameter(torch.tensor(math.atanh(log_shape)))

    def _transform(self, inputs, inverse):
        if inputs.ndim < 2 or min(inputs.shape[-2:]) < 1:
            raise ValueError("expected nonempty matrices with optional batch dimensions")
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if self.normalize_by_size:
            length_scale = math.sqrt(max(x.shape[-2:]))
            x = x / length_scale
        transpose = x.shape[-2] < x.shape[-1]
        if transpose:
            x = x.mT
        a = (self.log_bound * self.shape.to(x).tanh()).exp()
        if self.backend in ("svd", "qr"):
            y, logdet = _SingularValueMap.apply(x, a, inverse, self.backend == "qr")
        else:
            y, logdet = _GramSpectralMap.apply(x, a, inverse, self.backend == "gram_rayleigh")
        if self.normalize_by_size:
            y = y * length_scale
        return (y.mT if transpose else y).to(dtype), logdet

    def forward(self, x):
        return self._transform(x, False)

    def inverse(self, y):
        return self._transform(y, True)
