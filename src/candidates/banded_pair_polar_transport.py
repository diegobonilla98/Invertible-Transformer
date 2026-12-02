import torch
from torch import nn

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.pair_polar_transport import PairPolarTransport


class _JointBandPolar(PairPolarTransport):
    def __init__(self, band_width, bands, heads, width, bins, inner, outer, max_deviation,
                 positional, mean_query, shift, initial_amount):
        super().__init__(band_width, heads, width, bins, inner, outer, max_deviation,
                         positional, mean_query, shift, initial_amount)
        self.bands = bands
        if bands > 1:
            signature_width = bands * (2 * band_width + 1) + (4 if positional else 0)
            self.projection = nn.Linear(signature_width, 3 * heads * width)
            self.readout = nn.Linear(heads * width, 3 * bands * (bins - 1), bias=False)
            nn.init.zeros_(self.readout.weight)
        self.base_table = nn.Parameter(self.base_table.detach().repeat(bands, 1, 1))

    def _tables(self, frame, guard):
        band_signature = torch.cat((guard[..., None] * frame.flatten(-2), guard[..., None]), dim=-1)
        signature = band_signature.transpose(-3, -2).flatten(-2)
        if self.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        projected = self._bounded_linear(signature, self.projection).tanh().unflatten(-1, (3, self.heads, self.width))
        query, key, value = (part.transpose(-3, -2) for part in projected.unbind(-3))
        if self.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        context = bounded_attention(query, key, value, "linear").transpose(-3, -2).flatten(-2)
        offsets = self._bounded_linear(context, self.readout).unflatten(-1, (self.bands, 3, self.bins - 1))
        return offsets.transpose(-4, -3) + self.base_table.to(offsets).unsqueeze(-3)


class BandedPairPolarTransport(nn.Module):
    def __init__(self, features, bands=2, heads=2, width=8, bins=4, inner=(0.65, 0.65, 0.60), outer=(1.50, 1.50, 1.50),
                 max_deviation=0.8, positional=False, mean_query=False, shift=0, initial_amount=0.0):
        super().__init__()
        if not isinstance(bands, int) or bands < 1 or features % bands or features // bands < 2:
            raise ValueError("features must split into equal bands of width at least two")
        self.features = features
        self.bands = bands
        self.band_width = features // bands
        self.flow = _JointBandPolar(self.band_width, bands, heads, width, bins, inner, outer, max_deviation,
                                   positional, mean_query, shift, initial_amount)

    def _split(self, x):
        if x.ndim < 2 or x.shape[-2] < 1 or x.shape[-1] != self.features:
            raise ValueError("expected a nonempty token axis and the configured number of features")
        return x.unflatten(-1, (self.bands, self.band_width)).transpose(-3, -2)

    def pair_guards(self, x):
        guard, active = self.flow.pair_guards(self._split(x))
        return guard.mT, active.transpose(-3, -2)

    def _transform(self, inputs, direction):
        state = self._split(inputs)
        mapped, logdet = self.flow(state) if direction == 1 else self.flow.inverse(state)
        return mapped.transpose(-3, -2).flatten(-2), logdet.sum(dim=-1)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
