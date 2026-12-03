import math

import torch
from torch import nn

from src.candidates.coherent_mean_detail import ROOT_HALF, CoherentMeanDetailTransport
from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport, _perpendicular
from src.candidates.signed_polar_context import _soft_plane


class MultiresolutionCoherentTransport(nn.Module):
    def __init__(self, *, fine=None, coarse=None, feedback_strength=0., feedback_axis=(1., 0.)):
        super().__init__()
        self.fine = CoherentMeanDetailTransport(beta=0.) if fine is None else fine
        self.coarse = CoherentPhaseWindowTransport() if coarse is None else coarse
        if not isinstance(self.fine, CoherentMeanDetailTransport) or self.fine.beta != 0 or self.fine.shift != 0:
            raise ValueError("the fine transport must keep the means of the unshifted Haar pairs")
        if not isinstance(self.coarse, CoherentPhaseWindowTransport):
            raise ValueError("use a windowed mean-phase coarse transport")
        axis = torch.as_tensor(feedback_axis, dtype=torch.float64).detach()
        if not math.isfinite(feedback_strength) or axis.shape != (2,) or not axis.isfinite().all() or axis.abs().max() == 0:
            raise ValueError("use a finite feedback strength and a nonzero finite planar axis")
        axis = axis / axis.abs().max()
        self.feedback_strength = feedback_strength
        self.register_buffer("feedback_axis", axis / axis.norm())

    @staticmethod
    def _chart(state, paired):
        even, odd = state[..., :paired, :].unflatten(-2, (paired // 2, 2)).unbind(-2)
        even, odd = ROOT_HALF * even, ROOT_HALF * odd
        return even + odd, even - odd

    @staticmethod
    def _shear_increment(mean, feedback):
        _, damping = _soft_plane(mean)
        phase = damping * feedback
        cosine_change = -2 * (.5 * phase).sin().square()
        return cosine_change[..., None] * mean + phase.sin()[..., None] * _perpendicular(mean)

    def _coarse_update(self, mean, detail, direction):
        operation = self.coarse if direction == 1 else self.coarse.inverse
        if self.feedback_strength == 0:
            return operation(mean)
        softened, _ = _soft_plane(detail)
        feedback = self.feedback_strength * (softened * self.feedback_axis.to(detail)).sum(dim=-1)
        charted = mean + self._shear_increment(mean, feedback)
        moved, logdet = operation(charted)
        change = (moved - charted) + (self._shear_increment(moved, -feedback)
                                      - self._shear_increment(charted, -feedback))
        return mean + change, logdet

    def _apply_coarse(self, state, paired, direction):
        if paired < 4:
            return state, state.new_zeros(state.shape[:-2])
        mean, detail = self._chart(state, paired)
        moved, logdet = self._coarse_update(mean, detail, direction)
        increment = ROOT_HALF * (moved - mean)
        repeated = torch.stack((increment, increment), dim=-2).flatten(-3, -2)
        output = state[..., :paired, :] + repeated
        if paired != state.shape[-2]:
            output = torch.cat((output, state[..., paired:, :]), dim=-2)
        return output, logdet

    def _transform(self, inputs, direction):
        if inputs.ndim < 2 or inputs.shape[-1] != 2 or not inputs.shape[-2] or not inputs.is_floating_point():
            raise ValueError("expected a nonempty sequence of real two-coordinate vectors")
        dtype = inputs.dtype
        state = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        paired = state.shape[-2] - state.shape[-2] % 2
        if direction == 1:
            state, fine_logdet = self.fine(state)
            state, coarse_logdet = self._apply_coarse(state, paired, direction)
        else:
            state, coarse_logdet = self._apply_coarse(state, paired, direction)
            state, fine_logdet = self.fine.inverse(state)
        return state.to(dtype), fine_logdet + coarse_logdet

    def forward(self, inputs):
        return self._transform(inputs, 1)

    def inverse(self, outputs):
        return self._transform(outputs, -1)
