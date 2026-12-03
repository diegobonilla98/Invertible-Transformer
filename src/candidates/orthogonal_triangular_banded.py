import math

from torch.nn.functional import scaled_dot_product_attention

from src.candidates.carrier_triangular_banded import CarrierTriangularBandedTransport, padded_walsh
from src.candidates.routing_capacity import orthogonal_channel_readout


class OrthogonalChannelTriangularTransport(CarrierTriangularBandedTransport):
    def __init__(self, features, **kwargs):
        super().__init__(features, "carrier_adaptive", **kwargs)
        if self.flow.width % 2:
            raise ValueError("the orthogonal channel readout requires an even head width")
        self.orientation_scale = math.pi / 2

    def _context(self, query, key, value):
        rotation_query = self.orientation_scale * query.unflatten(-1, (-1, 2)).mean(dim=-1).transpose(-1, -2)
        rotation_key = -self.orientation_scale * key.unflatten(-1, (-1, 2)).mean(dim=-1).transpose(-1, -2)
        payload = value.unflatten(-1, (-1, 2)).transpose(-3, -2)
        matrix = self._carrier_matrix(value.shape[-2])

        def mix(states):
            return padded_walsh(states) if matrix is None else matrix.to(states) @ states

        mixed = orthogonal_channel_readout(rotation_query, rotation_key, payload, mix)
        return mixed.transpose(-3, -2).flatten(-2)


class DenseContextTriangularTransport(CarrierTriangularBandedTransport):
    def __init__(self, features, temperature, **kwargs):
        super().__init__(features, "carrier_adaptive", dense_limit=0, **kwargs)
        if not 0 < temperature < math.inf:
            raise ValueError("the attention logit multiplier must be positive and finite")
        self.temperature = temperature

    def _context(self, query, key, value):
        return scaled_dot_product_attention(query, key, value, scale=self.temperature / math.sqrt(self.flow.width))
