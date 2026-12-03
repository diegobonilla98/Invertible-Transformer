import torch
from torch import nn


def slot_weights(address, centers):
    offset = address.unsqueeze(-1) - centers
    logits = -torch.hypot(torch.ones_like(offset), offset)
    membership = logits.softmax(-1)
    return membership / (1 + membership.sum(dim=-2, keepdim=True))


def bounded_values(values, reach):
    magnitude = values.abs().amax(dim=-1, keepdim=True).clamp_min(reach)
    normalized = values / magnitude
    return reach * normalized / ((reach / magnitude).square() + normalized.square().sum(-1, keepdim=True)).sqrt()


def slot_transport(query, key, values, centers, reach=3.0, inverse=False):
    if reach <= 0:
        raise ValueError("The token value radius must be positive.")
    q_weight = slot_weights(query, centers)
    k_weight = slot_weights(key, centers)
    left, right = values.chunk(2,dim=1)
    gain = -4 if inverse else 4
    left = left + gain * (q_weight @ (k_weight.mT @ bounded_values(right, reach)))
    right = right - gain * (k_weight @ (q_weight.mT @ bounded_values(left, reach)))
    left = left + gain * (q_weight @ (k_weight.mT @ bounded_values(right, reach)))
    return torch.cat((left,right),dim=1), values.new_zeros(len(values))


def hyperbolic_stretch(x, gain):
    magnitude = x.abs().clamp_min(4)
    exponential = (-2 * magnitude).exp()
    leading = gain.exp() * (1 - exponential)
    correction = ((leading + (leading.square() + 4 * exponential).sqrt()) / 2).log()
    tail = x + x.sign() * correction
    middle = torch.asinh(gain.exp() * torch.sinh(x.clamp(-4, 4)))
    result = torch.where(x.abs() <= 4, middle, tail)
    log_slope = gain - 0.5 * torch.log1p(torch.expm1(2 * gain) * x.tanh().square())
    return result, log_slope


class StableSlotFlow(nn.Module):
    def __init__(self, width, reach=3.0, spacing=6.0):
        super().__init__()
        if width < 4 or width % 2:
            raise ValueError("Use an even token width of at least four.")
        self.chart = nn.Linear(width-2,2)
        self.readout = nn.Linear(2,2)
        self.volume = nn.Linear(2,width-2)
        self.motion = nn.Parameter(torch.tensor([0.17,0.12,-0.13]))
        self.reach = reach
        self.spacing = spacing

    def forward(self, x, inverse=False):
        raw, value = x[..., :2], x[..., 2:]
        first, second = (raw + self.chart(value).tanh()).unbind(-1)
        shift, scale, drift = self.motion.tanh().unbind()
        if inverse:
            second_in, address_ld = hyperbolic_stretch(second - drift * first.tanh(), -scale * first.tanh())
            source = torch.stack((first - shift * second_in.tanh(), second_in), dim=-1)
            target = source
        else:
            source = torch.stack((first, second), dim=-1)
            first = first + shift * second.tanh()
            second_out, address_ld = hyperbolic_stretch(second, scale * first.tanh())
            target = torch.stack((first, second_out + drift * first.tanh()), dim=-1)
        query, key = self.readout(source).unbind(-1)
        volume_gain = 0.5 * self.volume(source).tanh()
        if inverse:
            value, volume_ld = hyperbolic_stretch(value, -volume_gain)
        left, right = value.chunk(2,dim=-1)
        centers = (torch.arange(x.size(1), device=x.device, dtype=x.dtype) - (x.size(1) - 1)/2) * self.spacing
        moved, _ = slot_transport(query,key,torch.cat((left,right),1),centers,self.reach,inverse)
        left, right = moved.chunk(2,dim=1)
        value = torch.cat((left,right),dim=-1)
        if not inverse:
            value, volume_ld = hyperbolic_stretch(value,volume_gain)
        raw = target - self.chart(value).tanh()
        return torch.cat((raw,value),dim=-1), address_ld.sum(-1) + volume_ld.sum((1,2))
