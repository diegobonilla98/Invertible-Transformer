import math

import torch
from torch import nn

from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.companion_character_transport import CompanionCharacterTransport
from src.candidates.companion_kernel import fused_ball_displacement
from src.candidates.companion_kernel_character import fused_character_displacement
from src.candidates.mixed_companion_harmonic import MixedCompanionHarmonicTransport
from src.candidates.orthogonal_anchor_transport import algebra_left_table, smooth_step


class LearnableCompanionBasis(nn.Module):
    def __init__(self, bands, init_scale=0.0, radial_adaptive=False, initial_basis=None, freeze_frame=False):
        super().__init__()
        if bands < 1 or not math.isfinite(init_scale) or init_scale < 0:
            raise ValueError("use a positive band count and a finite nonnegative initialization scale")
        self.spins = nn.Parameter(init_scale * torch.randn(bands, 2, 3), requires_grad=not freeze_frame)
        self.radial_slope = (
            nn.Parameter(torch.zeros_like(self.spins), requires_grad=not freeze_frame) if radial_adaptive else None
        )
        self.register_buffer("initial_basis", self._checked_initial_basis(initial_basis, bands))
        indices, signs = algebra_left_table(4)
        left = torch.eye(4)[:, indices] * signs
        conjugation = torch.tensor([1.0, -1.0, -1.0, -1.0])
        right = left * conjugation[:, None] * conjugation[None, :]
        products = (left[:, None] @ right[None, :]).reshape(16, 16)
        self.register_buffer("products", products, persistent=False)

    @staticmethod
    def _checked_initial_basis(initial_basis, bands):
        if initial_basis is None:
            return None
        matrix = torch.as_tensor(initial_basis).detach().to(device="cpu", dtype=torch.float64)
        if matrix.shape == (4, 4):
            matrix = matrix.expand(bands, 4, 4)
        if matrix.shape != (bands, 4, 4) or not bool(torch.isfinite(matrix).all()):
            raise ValueError("the initial basis must be one finite 4×4 rotation or one per band")
        identity = torch.eye(4, dtype=matrix.dtype)
        error = (matrix.mT @ matrix - identity).abs().amax()
        if float(error) > 3e-5 or bool((torch.linalg.det(matrix) <= 0).any()):
            raise ValueError("each initial frame must be an orientation-preserving orthogonal matrix")
        left, _, right = torch.linalg.svd(matrix)
        return (left @ right).unsqueeze(-3)

    @staticmethod
    def _normalize(spins):
        scale = spins.detach().abs().amax(dim=-1, keepdim=True).clamp_min(1)
        quaternion = torch.cat((scale.reciprocal(), spins / scale), dim=-1)
        return quaternion * quaternion.square().sum(dim=-1, keepdim=True).rsqrt()

    def forward(self, like, squared_radius=None):
        spins = self.spins.to(like).unsqueeze(-3)
        if self.radial_slope is not None:
            if squared_radius is None:
                raise ValueError("radially adaptive frames require an invariant squared radius")
            radius_fraction = squared_radius / (1 + squared_radius)
            spins = spins + radius_fraction[..., None, None] * self.radial_slope.to(like).tanh().unsqueeze(-3)
        left, right = self._normalize(spins).unbind(dim=-2)
        products = (left[..., :, None] * right[..., None, :]).flatten(-2)
        rotation = (products @ self.products.to(like)).unflatten(-1, (4, 4))
        if self.initial_basis is not None:
            rotation = self.initial_basis.to(like) @ rotation
        return rotation


class _LearnedCompanionFrame:
    def _initialize_basis(self, placement, frame_init_scale, radial_adaptive, guard_inner, angular_guard,
                          initial_basis, freeze_frame):
        if self.band_width != 4 or placement not in ("chart", "angular"):
            raise ValueError("use width-four bands and chart or angular frame placement")
        if radial_adaptive and placement != "angular":
            raise ValueError("only the angular stage preserves the radius read by an adaptive frame")
        if not 0 < guard_inner < 1:
            raise ValueError("the angular guard's inner radius must lie strictly between zero and one")
        if angular_guard not in ("sphere", "torus"):
            raise ValueError("select the spherical guard or the invariant torus guard")
        self.placement = placement
        self.guard_inner = guard_inner
        self.angular_guard = angular_guard
        self.companion_basis = LearnableCompanionBasis(
            self.bands, frame_init_scale, radial_adaptive, initial_basis, freeze_frame
        )

    def _frame(self, u):
        chart = super()._frame(u)
        if self.placement == "chart":
            return chart @ self.companion_basis(u)
        return chart

    def _angle_profile(self, coordinates, basis, squared_radius):
        margin = 1 - self.guard_inner**2
        if self.angular_guard == "sphere":
            return smooth_step((1 - squared_radius) / margin)
        radii = coordinates.unflatten(-1, (2, 2)).square().sum(dim=-1)
        projection_energy = basis.unflatten(-1, (2, 2)).square().sum(dim=-1)
        first, second = (projection_energy * radii[..., None, :]).unbind(dim=-1)
        gap = 1 - first - second
        discriminant = gap.square() - 4 * first * second
        face = smooth_step(gap / margin) * smooth_step(discriminant / margin**2)
        face_0, face_1, face_2, face_3 = face.unbind(dim=-1)
        return (face_0 * face_1) * (face_2 * face_3)

    def _companion_action(self, values, parameters, gate, direction):
        if self.placement == "chart":
            return self._action(values, parameters, gate, direction)
        eligible = (values.detach().abs() <= 1).all(dim=-1, keepdim=True)
        safe = torch.where(eligible, values, 0)
        squared_radius = safe.square().sum(dim=-1)
        basis = self.companion_basis(safe, squared_radius)
        coordinates = (safe[..., None, :] @ basis).squeeze(-2)
        if self._needs_radial_guard:
            profile = self._angle_profile(coordinates, basis, squared_radius)
            local_gate = gate * profile * eligible.squeeze(-1)
        else:
            local_gate = gate
        delta, logdet = self._action(coordinates, parameters, local_gate, direction)
        return (delta[..., None, :] @ basis.mT).squeeze(-2), logdet


class LearnedFrameBallCompanionTransport(_LearnedCompanionFrame, BallCompanionTransport):
    def __init__(
        self, features, *, placement="chart", frame_init_scale=0.0, radial_adaptive=False,
        guard_inner=0.85, fused=False, initial_basis=None, freeze_frame=False, **settings,
    ):
        super().__init__(features, **settings)
        if self.mode not in ("angular", "rotation"):
            raise ValueError("use the norm-preserving spherical or rotation companion action")
        self.fused = fused
        self._needs_radial_guard = False
        self._initialize_basis(placement, frame_init_scale, radial_adaptive, guard_inner, "sphere",
                               initial_basis, freeze_frame)

    def _action(self, values, parameters, gate, direction):
        if self.fused and self.mode == "angular":
            return fused_ball_displacement(values, parameters, gate, direction)
        return BallCompanionTransport._companion_action(self, values, parameters, gate, direction)


class LearnedFrameCharacterTransport(_LearnedCompanionFrame, CompanionCharacterTransport):
    def __init__(
        self, features, *, placement="chart", frame_init_scale=0.0, radial_adaptive=False,
        guard_inner=0.85, angular_guard="sphere", fused=False, initial_basis=None, freeze_frame=False, **settings,
    ):
        super().__init__(features, **settings)
        self.fused = fused
        self._needs_radial_guard = True
        self._initialize_basis(placement, frame_init_scale, radial_adaptive, guard_inner, angular_guard,
                               initial_basis, freeze_frame)

    def _action(self, values, parameters, gate, direction):
        if self.fused and self.geometry != "rotation":
            return fused_character_displacement(values, parameters, gate, direction, self.geometry, self.order)
        return CompanionCharacterTransport._companion_action(self, values, parameters, gate, direction)


class LearnedFrameMixedHarmonicTransport(_LearnedCompanionFrame, MixedCompanionHarmonicTransport):
    def __init__(
        self, features, *, placement="chart", frame_init_scale=0.0, radial_adaptive=False,
        guard_inner=0.85, angular_guard="sphere", initial_basis=None, freeze_frame=False, **settings,
    ):
        super().__init__(features, **settings)
        self._needs_radial_guard = True
        self._initialize_basis(placement, frame_init_scale, radial_adaptive, guard_inner, angular_guard,
                               initial_basis, freeze_frame)

    def _action(self, values, parameters, gate, direction):
        return MixedCompanionHarmonicTransport._companion_action(self, values, parameters, gate, direction)
