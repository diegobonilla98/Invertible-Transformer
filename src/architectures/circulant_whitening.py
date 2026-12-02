import math

import torch
from torch import nn


class PositionWhitening(nn.Module):
    def __init__(self, windows, floor=0.005):
        super().__init__()
        if windows.ndim != 3 or min(windows.shape) < 1 or not windows.is_floating_point() or not 0 < floor < 1:
            raise ValueError("real training windows and a relative floor in (0, 1) are required")
        reference = windows.detach().double()
        center = reference.mean(dim=0)
        residual = reference - center
        covariance = torch.einsum("bni,bnj->nij", residual, residual) / len(reference)
        values, axes = torch.linalg.eigh(covariance)
        minimum = floor * covariance.diagonal(dim1=-2, dim2=-1).mean().clamp_min(1e-12)
        values = values.clamp_min(minimum)
        root = values.sqrt()
        self.register_buffer("center", center.to(windows))
        self.register_buffer("whitener", ((axes * root.reciprocal().unsqueeze(-2)) @ axes.mT).to(windows))
        self.register_buffer("colorer", ((axes * root.unsqueeze(-2)) @ axes.mT).to(windows))
        self.register_buffer("whitening_logdet", (-0.5 * values.log().sum()).to(windows))

    def _transform(self, inputs, inverse):
        if inputs.ndim < 2 or inputs.shape[-2:] != self.center.shape or not inputs.is_floating_point():
            raise ValueError("expected a real sequence with the fitted window and feature dimensions")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        center = self.center.to(state)
        matrix = self.colorer if inverse else self.whitener
        output = torch.einsum("...ni,nji->...nj", state if inverse else state - center, matrix.to(state))
        logdet = self.whitening_logdet.to(state)
        if inverse:
            output = output + center
            logdet = -logdet
        return output.to(dtype), logdet.expand(inputs.shape[:-2])

    def forward(self, state):
        return self._transform(state, False)

    def inverse(self, state):
        return self._transform(state, True)


class CirculantWhitening(nn.Module):
    def __init__(self, windows, lag=16, floor=0.005, periodic=False):
        super().__init__()
        if windows.ndim != 3 or min(windows.shape) < 1 or not windows.is_floating_point():
            raise ValueError("a nonempty real tensor of training windows is required")
        count, self.tokens, self.features = windows.shape
        if type(lag) is not int or lag < 0 or lag >= self.tokens or not 0 < floor < 1:
            raise ValueError("the lag must be smaller than the window and the variance floor in (0, 1)")
        reference = windows.detach().double()
        center = reference.mean(dim=(0, 1))
        residual = reference - center
        if periodic:
            flattened = residual.flatten(0, 1)
            moments = [(flattened.mT @ residual.roll(-step, dims=1).flatten(0, 1)) / (count * self.tokens)
                       for step in range(lag + 1)]
        else:
            moments = [(residual[:, :self.tokens - step].flatten(0, 1).mT
                        @ residual[:, step:].flatten(0, 1)) / (count * self.tokens) for step in range(lag + 1)]
        rows = torch.stack(moments)
        frequency = torch.arange(self.tokens // 2 + 1, device=windows.device, dtype=torch.float64)
        lags = torch.arange(1, lag + 1, device=windows.device, dtype=torch.float64)
        angles = (2 * math.pi / self.tokens) * frequency[:, None] * lags
        real = angles.cos() * (1 - lags / (lag + 1))
        endpoint = (frequency == 0) | ((self.tokens % 2 == 0) & (frequency == self.tokens // 2))
        imaginary = torch.where(endpoint[:, None], 0, angles.sin()) * (1 - lags / (lag + 1))
        real_symbol = rows[0] + torch.einsum("fl,lij->fij", real, rows[1:] + rows[1:].mT)
        imaginary_symbol = torch.einsum("fl,lij->fij", imaginary, rows[1:] - rows[1:].mT)
        symbol = torch.complex(real_symbol, imaginary_symbol)
        values, axes = torch.linalg.eigh(symbol)
        minimum = floor * rows[0].diagonal().mean().clamp_min(1e-12)
        values = values.clamp_min(minimum)
        root = values.sqrt()
        weights = torch.where(endpoint, 1, 2).to(values)
        logdet = -0.5 * (weights[:, None] * values.log()).sum()
        self.register_buffer("center", center.to(windows))
        whitener = (axes * root.reciprocal().unsqueeze(-2)) @ axes.mH
        colorer = (axes * root.unsqueeze(-2)) @ axes.mH
        self.register_buffer("whitener", torch.view_as_real(whitener).to(windows))
        self.register_buffer("colorer", torch.view_as_real(colorer).to(windows))
        self.register_buffer("whitening_logdet", logdet.to(windows))

    def _transform(self, inputs, inverse):
        if inputs.ndim < 2 or inputs.shape[-2:] != (self.tokens, self.features) or not inputs.is_floating_point():
            raise ValueError("expected a real sequence with the fitted window and feature dimensions")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        center = self.center.to(state)
        spectrum = torch.fft.rfft(state if inverse else state - center, dim=-2, norm="ortho")
        matrix = self.colorer if inverse else self.whitener
        transformed = torch.einsum("...fi,fji->...fj", spectrum, torch.view_as_complex(matrix.to(state).contiguous()))
        output = torch.fft.irfft(transformed, n=self.tokens, dim=-2, norm="ortho")
        logdet = self.whitening_logdet.to(state)
        if inverse:
            output = output + center
            logdet = -logdet
        return output.to(dtype), logdet.expand(inputs.shape[:-2])

    def forward(self, state):
        return self._transform(state, False)

    def inverse(self, state):
        return self._transform(state, True)
