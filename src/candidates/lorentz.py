import torch
from torch import nn
from torch.nn import functional


class LorentzAttention(nn.Module):
    def __init__(self, features, heads=2, kernel="linear", boost_limit=0.8):
        super().__init__()
        if not 1 <= heads <= features:
            raise ValueError("the head count must be between one and the feature count")
        if kernel not in ("linear", "softmax") or not 0 <= boost_limit <= 1:
            raise ValueError("choose a supported kernel and a boost limit in [0, 1]")
        base, remainder = divmod(features, heads)
        self.widths = tuple(base + (index < remainder) for index in range(heads))
        self.kernel = kernel
        self.boost_limit = boost_limit
        self.readout = nn.Linear(3 * heads, features)
        self.log_temperature = nn.Parameter(torch.zeros(heads)) if kernel == "softmax" else None
        nn.init.normal_(self.readout.weight, std=0.15)
        nn.init.normal_(self.readout.bias, std=0.07)

    @staticmethod
    def _time(x):
        scale = x.detach().abs().amax(dim=-1).clamp_min(1)
        return scale * torch.sqrt((x / scale[..., None]).square().sum(dim=-1) + scale.reciprocal().square())

    @staticmethod
    def _weighted_lorentz(time, unit, weights):
        weighted_time = weights * time
        total_time = weighted_time.sum(dim=-1, keepdim=True)
        positive = total_time > 0
        denominator = torch.where(positive, total_time, 1)
        center = ((weighted_time / denominator)[..., None] * unit).sum(dim=-2, keepdim=True)
        relative = (unit - center).square().sum(dim=-1)
        variance = (weighted_time * relative).sum(dim=-1, keepdim=True)
        inverse_time = (weights / time).sum(dim=-1, keepdim=True)
        return 0.5 * (time * inverse_time + total_time / time + time * (variance + total_time * relative))

    def _summarize(self, x, time, index):
        unit = x / time[..., None]
        tokens = x.shape[-2]
        mean_distance = self._weighted_lorentz(time, unit, torch.full_like(time, 1 / tokens))
        values = (1 - 2 / (1 + mean_distance)).clamp_min(0)
        if self.kernel == "linear":
            attended = self._weighted_lorentz(time, unit, values / tokens) / mean_distance
        else:
            relative = unit[..., :, None, :] - unit[..., None, :, :]
            distance = (time[..., :, None] / time[..., None, :] + time[..., None, :] / time[..., :, None]) / 2
            distance = distance + (time[..., :, None] * relative.square().sum(dim=-1)) * time[..., None, :] / 2
            temperature = self.log_temperature[index].tanh().exp()
            scores = -temperature * (1 - 2 / (1 + distance))
            attended = (scores.softmax(dim=-1) @ values[..., None])[..., 0]
        return torch.stack((values.mean(-1), attended.mean(-1), attended.square().mean(-1)), dim=-1)

    def _transform(self, x, direction):
        if x.shape[-1] != sum(self.widths) or x.shape[-2] < 1:
            raise ValueError("expected a nonempty sequence with the configured feature count")
        dtype = x.dtype
        if dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        parts = x.split(self.widths, dim=-1)
        times = tuple(self._time(part) for part in parts)
        stats = torch.cat(tuple(self._summarize(part, time, index) for index, (part, time) in enumerate(zip(parts, times))), dim=-1)
        boost = functional.linear(stats, self.readout.weight.to(x), self.readout.bias.to(x))
        boost = boost.tanh().split(self.widths, dim=-1)
        logdet = x.new_zeros(x.shape[:-2])
        outputs = []
        for part, time, vector in zip(parts, times, boost):
            beta = direction * self.boost_limit * vector / vector.shape[-1]**0.5
            gamma = torch.sqrt(1 + beta.square().sum(dim=-1, keepdim=True))
            projection = (part * beta[..., None, :]).sum(dim=-1)
            y = part + beta[..., None, :] * (time + projection / (gamma + 1))[..., None]
            logdet = logdet + (gamma + projection / time).log().sum(dim=-1)
            outputs.append(y)
        return torch.cat(outputs, dim=-1).to(dtype), logdet

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)
