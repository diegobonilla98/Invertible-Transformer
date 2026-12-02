import math

import torch
from torch import nn


def real_fourier_coordinates(x):
    tokens = x.shape[-2]
    spectrum = torch.fft.rfft(x, dim=-2, norm="ortho")
    interior = spectrum[..., 1:(tokens + 1) // 2, :]
    paired = torch.stack((interior.real, interior.imag), dim=-2).flatten(-3, -2) * math.sqrt(2)
    tail = spectrum[..., :1, :].real
    if tokens % 2 == 0:
        tail = torch.cat((tail, spectrum[..., -1:, :].real), dim=-2)
    return torch.cat((paired, tail), dim=-2)


def inverse_real_fourier_coordinates(x):
    tokens = x.shape[-2]
    endpoint_count = 2 - tokens % 2
    interior_count = tokens - endpoint_count
    pairs = x[..., :interior_count, :].unflatten(-2, (interior_count // 2, 2)) / math.sqrt(2)
    real, imaginary = pairs.unbind(-2)
    interior = torch.complex(real, imaginary)
    tail = x[..., interior_count:, :]
    endpoints = torch.complex(tail, torch.zeros_like(tail))
    spectrum = torch.cat((endpoints[..., :1, :], interior, endpoints[..., 1:, :]), dim=-2)
    return torch.fft.irfft(spectrum, n=tokens, dim=-2, norm="ortho")


class FourierCoordinateTransport(nn.Module):
    def __init__(self, transport):
        super().__init__()
        self.transport = transport

    def _transform(self, inputs, operation):
        if inputs.ndim < 2 or inputs.shape[-2] < 1 or not inputs.is_floating_point():
            raise ValueError("a nonempty real sequence axis is required")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        moved, logdet = operation(real_fourier_coordinates(state))
        return inverse_real_fourier_coordinates(moved).to(dtype), logdet

    def forward(self, state):
        return self._transform(state, self.transport)

    def inverse(self, state):
        return self._transform(state, self.transport.inverse)
