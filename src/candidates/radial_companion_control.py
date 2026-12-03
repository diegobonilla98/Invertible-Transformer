import torch

from src.candidates.ball_companion_transport import BallCompanionTransport


class RadialCompanionControl(BallCompanionTransport):
    def _companion_action(self, values, parameters, gate, direction):
        eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
        safe = torch.where(eligible, values, 0)
        radius = torch.linalg.vector_norm(safe, dim=-1)
        coordinate = 2 * radius - 1
        change, radial_logdet = self.spline_builder(
            coordinate, parameters, gate[..., None] * eligible, 1.0, self.max_deviation, direction,
        )
        denominator = torch.where(radius > 0, radius, 1)
        relative_change = 0.5 * change.squeeze(-1) / denominator
        displacement = relative_change[..., None] * safe
        logdet = radial_logdet.squeeze(-1) + (self.band_width - 1) * torch.log1p(relative_change)
        return displacement, logdet
