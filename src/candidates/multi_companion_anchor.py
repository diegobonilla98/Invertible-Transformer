import math

import torch
from torch import nn

from src.candidates.orthogonal_anchor_transport import OrthogonalAnchorTransport, aligned_companion, anchored_polar, smooth_step


class MultiCompanionAnchorTransport(OrthogonalAnchorTransport):
    rows = 4

    def __init__(self, features, companion_coordinates=None, **options):
        super().__init__(features, companion_coordinates=companion_coordinates, **options)
        self.table_width = 1 + (self.rows - 1) * self.band_width
        signature_width = self.rows * features + self.bands + (4 if self.positional else 0)
        self.projection = nn.Linear(signature_width, 3 * self.heads * self.width)
        self.readout = nn.Linear(self.heads * self.width, self.bands * self.table_width * (self.bins - 1), bias=False)
        self.base_table = nn.Parameter(torch.zeros(self.bands, self.table_width, self.bins - 1))
        nn.init.zeros_(self.readout.weight)
        companion_axes = torch.arange(self.band_width) < self.companion_coordinates
        self.active_axes = torch.cat((torch.ones(1), companion_axes.float().repeat(self.rows - 1)))
        basis = torch.tensor(((1, 1, 1, 1), (1, -1, 1, -1), (-1, -1, 1, 1), (1, -1, -1, 1))) * 0.5
        self.register_buffer("token_basis", basis, persistent=False)

    def _layout(self, state):
        if state.ndim < 2 or state.shape[-2] < 1 or state.shape[-1] != self.features:
            raise ValueError("expected a nonempty token axis and the configured number of features")
        shifted = state.roll(-self.shift, dims=-2) if self.shift and state.shape[-2] > 1 else state
        covered = shifted.shape[-2] // self.rows * self.rows
        packed = shifted[..., :covered, :].unflatten(-1, (self.bands, self.band_width))
        return shifted, packed.transpose(-3, -2).unflatten(-2, (covered // self.rows, self.rows))

    def _chart(self, groups):
        mixed = self.token_basis.to(groups) @ groups
        anchor, partners = mixed[..., 0, :], mixed[..., 1:, :]
        a, u, visible, ga = anchored_polar(anchor, self.unit, self.band_width, self.radial)
        frame = self._frame(u)
        v, tail, safe = aligned_companion(partners, frame.unsqueeze(-3), self.band_width, self.companion)
        upper = 32 * math.sqrt(self.band_width) * self.companion[1]
        lower = 2 * math.sqrt(self.band_width) * self.companion[1]
        radius = torch.linalg.vector_norm(partners.clamp(-upper, upper), dim=-1)
        ga = ga * math.prod(smooth_step((upper - radius) / (upper - lower)).unbind(-1))
        support = ga[..., None] * math.prod((1 - tail).unbind(-1)) * safe
        contributions = (support[..., None] * tail * v.sign()).flatten(-2)
        signature = torch.cat((visible[..., None] * u, contributions, ga[..., None]), dim=-1)
        coordinates = torch.cat((a[..., None] / self.radial[0], v.flatten(-2) / self.companion[0]), dim=-1)
        gates = torch.cat((ga[..., None], support[..., None].expand_as(v).flatten(-2)), dim=-1)
        return anchor, frame, coordinates, gates, signature

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        shifted, groups = self._layout(state)
        if groups.shape[-3] == 0:
            return inputs, state.new_zeros(inputs.shape[:-2])
        anchor, frame, coordinates, gates, signature = self._chart(groups)
        tables = self._tables(signature)
        gate = (gates * self.active_axes.to(gates))[..., None]
        change, point_logdet = self.spline_builder(coordinates, tables, gate, 1.0, self.max_deviation, direction)
        log_radius_change = self.radial[0] * change[..., 0, 0]
        anchor_delta = log_radius_change.expm1()[..., None] * anchor
        coords_delta = (self.companion[0] * change[..., 1:, 0]).unflatten(-1, (self.rows - 1, self.band_width))
        partner_delta = coords_delta @ frame.mT
        local_delta = torch.cat((anchor_delta.unsqueeze(-2), partner_delta), dim=-2)
        moved = groups + self.token_basis.mT.to(local_delta) @ local_delta
        moved = moved.flatten(-3, -2).transpose(-3, -2).flatten(-2)
        covered = moved.shape[-2]
        if covered != shifted.shape[-2]:
            moved = torch.cat((moved, shifted[..., covered:, :]), dim=-2)
        if self.shift:
            moved = moved.roll(self.shift, dims=-2)
        logdet = self.band_width * log_radius_change + point_logdet[..., 0].sum(dim=-1)
        return moved.to(dtype), logdet.sum(dim=(-1, -2))
