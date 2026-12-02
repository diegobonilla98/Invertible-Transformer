import math

from src.candidates.paired_token_rotation import PairedTokenRotation


class WeightedPairedRotation(PairedTokenRotation):
    def __init__(self, features, heads=2, width=8, level=0, positional=True, floor=0.25,
                 initial_angle=0.0, context_limit=1.0, virtual_floor=False):
        super().__init__(features, heads, width, level, "linear", positional, initial_angle, context_limit)
        if not math.isfinite(floor) or floor <= 0:
            raise ValueError("the global attention floor must be positive and finite")
        self.floor = floor
        self.virtual_floor = virtual_floor

    def _context_with_statistics(self, query, key, value, descriptions):
        query = 1 + 0.5 * query
        key = 1 + 0.5 * key
        mass = descriptions[..., :self.features].sum(dim=-1)
        if self.virtual_floor:
            total = mass.sum(dim=-1, keepdim=True) + self.floor
        else:
            mass = mass + self.floor / query.shape[-2]
            total = mass.sum(dim=-1, keepdim=True)
        scaled_mass = (mass / total)[..., None, :, None]
        context = key.mT @ (scaled_mass * value)
        key_average = (scaled_mass * key).sum(dim=-2, keepdim=True)
        if self.virtual_floor:
            _, reference_key, reference_value = self.project.bias.to(query).reshape(3, self.heads, self.width).tanh()
            reference_key = (1 + 0.5 * reference_key).unsqueeze(-2)
            reference_value = reference_value.unsqueeze(-2)
            null_mass = (self.floor / total)[..., None, :, None]
            context = context + null_mass * (reference_key.mT @ reference_value)
            key_average = key_average + null_mass * reference_key
        return (query @ context) / (query @ key_average.mT)

    def _recipient_scale(self, inverse_radius):
        return inverse_radius.square()
