import torch
from torch import nn

from src.candidates.large_motion import large_motion_transport
from src.candidates.orthogonal_anchor_transport import OrthogonalAnchorTransport


class SingleGainAnchorTransport(OrthogonalAnchorTransport):
    def __init__(self, features, mode, **kwargs):
        super().__init__(features, **kwargs)
        if mode not in ("quadratic", "wide") or self.bins != 6:
            raise ValueError("use a six-bin signed reference or the corresponding wide law")
        self.table_channels = 1
        self.readout = nn.Linear(self.heads * self.width, self.bands * self.table_width, bias=False)
        self.base_table = nn.Parameter(torch.zeros(self.bands, self.table_width, 1))
        nn.init.zeros_(self.readout.weight)
        self.register_buffer("quadratic_pattern", torch.tensor((1, 1, -1, -1, -1)), persistent=False)
        self.quadratic = self.spline_builder
        self.spline_builder = self._wide if mode == "wide" else self._quadratic

    def _quadratic(self, values, logits, gate, bound, maximum, direction):
        return self.quadratic(values, logits * self.quadratic_pattern.to(logits), gate, bound, maximum, direction)

    def _wide(self, values, logits, gate, bound, maximum, direction):
        envelope = maximum * (self.bins - 2) / (self.bins - 1)
        gain = envelope * (logits.tanh() * gate).squeeze(-1)
        delta, logdet = large_motion_transport(values, gain, direction, bound=bound)
        return delta[..., None], logdet[..., None]
