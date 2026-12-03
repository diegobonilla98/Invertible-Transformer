import torch

from src.candidates.attention_kernel import bounded_attention, two_harmonics
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport
from src.candidates.unclipped_quadratic_inverse import unclipped_quadratic_displacement


def triangular_frame(pairs, coordinates, regular):
    a, b, c = coordinates.unbind(dim=-1)
    rows = torch.where(regular[..., None, None], pairs, 0)
    first, second = rows.unbind(dim=-2)
    u = first * (-a).exp()[..., None]
    v = (second * (-b).exp()[..., None] - c.tanh()[..., None] * u) * c.cosh()[..., None]
    return torch.stack((u, v), dim=-2)


def move_triangular_pairs(pairs, coordinates, movement, frame):
    _, b, c = coordinates.unbind(dim=-1)
    da, db, dc = movement.unbind(dim=-1)
    u, v = frame.unbind(dim=-2)
    first, second = pairs.unbind(dim=-2)
    c_new = c + dc
    mutual_sech = (c.cosh() * c_new.cosh()).reciprocal()
    correlation_difference = mutual_sech * dc.sinh()
    normalized_row = mutual_sech * (-2 * (c + 0.5 * dc).sinh() * (0.5 * dc).sinh())
    first_out = first + da.expm1()[..., None] * first
    reoriented = (correlation_difference[..., None] * u + normalized_row[..., None] * v)
    second_out = second + (b + db).exp()[..., None] * reoriented + db.expm1()[..., None] * second
    return torch.stack((first_out, second_out), dim=-2)


class TriangularBandedPairTransport(BandedPairPolarTransport):
    def __init__(self, features, centered=False, **kwargs):
        super().__init__(features, **kwargs)
        self.centered = centered
        self.flow.spline_builder = unclipped_quadratic_displacement

    def _tables(self, frame, guard):
        layer = self.flow
        if not self.centered:
            return layer._tables(frame, guard)
        shaped = torch.cat((guard[..., None] * frame.flatten(-2), guard[..., None]), dim=-1)
        signature = shaped.transpose(-3, -2).flatten(-2)
        if layer.positional:
            signature = torch.cat((signature, two_harmonics(signature)), dim=-1)
        packed = layer._bounded_linear(signature, layer.projection).tanh().unflatten(-1, (3, layer.heads, layer.width))
        query, key, value = (part.transpose(-3, -2) for part in packed.unbind(-3))
        if layer.mean_query:
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        deviation = value - value.mean(dim=-2, keepdim=True)
        context = bounded_attention(query, key, deviation, "linear").transpose(-3, -2).flatten(-2)
        offsets = layer._bounded_linear(context, layer.readout).unflatten(-1, (layer.bands, 3, layer.bins - 1))
        return offsets.transpose(-4, -3) + layer.base_table.to(offsets).unsqueeze(-3)

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = self._split(inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs)
        layer = self.flow
        shifted, pairs = layer._pair_layout(x)
        if pairs.shape[-3] == 0:
            return inputs, x.new_zeros(inputs.shape[:-2])
        coordinates, guard, regular, inner = layer._coordinates(pairs)
        frame = triangular_frame(pairs, coordinates, regular)
        tables = self._tables(frame, guard)
        displacement, point_ld = layer.spline_builder(coordinates / inner, tables, guard[..., None, None],
                                                     1.0, layer.max_deviation, direction)
        movement = inner * displacement[..., 0]
        mapped = move_triangular_pairs(pairs, coordinates, movement, frame).flatten(-3, -2)
        if shifted.shape[-2] != mapped.shape[-2]:
            mapped = torch.cat((mapped, shifted[..., -1:, :]), dim=-2)
        if layer.shift:
            mapped = mapped.roll(layer.shift, dims=-2)
        dc = movement[..., 2]
        c = coordinates[..., 2]
        log_cosh_ratio = torch.log1p(2 * (0.5 * dc).sinh().square() + c.tanh() * dc.sinh())
        volume = layer.features * movement[..., :2].sum(dim=-1) - (layer.features - 1) * log_cosh_ratio
        total = (point_ld[..., 0].sum(dim=-1) + volume).sum(dim=(-1, -2))
        return mapped.transpose(-3, -2).flatten(-2).to(dtype), total
