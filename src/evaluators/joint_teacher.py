import torch

from src.evaluators.context_phase_teacher import context_phase_forward, context_phase_inverse


def _amplitudes(x, direction):
    count = x.shape[-2]
    split = (count + 1) // 2
    sources = x[..., :split, :]
    active = x[..., split:, :].unflatten(-1, (-1, 2))
    if active.shape[-3] == 0:
        return x, x.new_zeros(x.shape[:-2])
    source = sources[..., :active.shape[-3], :].unflatten(-1, (-1, 2)).roll(shifts=1, dims=-2)
    active_energy = active.square().sum(dim=-1)
    source_energy = source.square().sum(dim=-1)
    total = active_energy + source_energy
    fraction = total / (1 + total)
    global_fraction = fraction.mean(dim=(-2, -1), keepdim=True)
    probe = fraction.roll(1, dims=-1)
    signal = 0.82 * torch.tanh(5 * probe + 3 * global_fraction - 4.2)
    strength = torch.log1p(signal * fraction * torch.rsqrt(1 + total))
    a = torch.exp(direction * strength)
    left = active_energy / (1 + total)
    denominator = 1 + direction * signal * left * torch.rsqrt(1 + total) * torch.exp(
        -strength if direction == -1 else torch.zeros_like(strength)
    )
    updated_active = active * torch.sqrt(a / denominator)[..., None]
    updated_source = source * torch.rsqrt(denominator)[..., None]
    updated_source = updated_source.roll(shifts=-1, dims=-2).flatten(-2)
    unpaired = sources[..., active.shape[-3]:, :]
    transformed = torch.cat((updated_source, unpaired, updated_active.flatten(-2)), dim=-2)
    logdet = direction * strength - 2 * denominator.log()
    return transformed, logdet.sum(dim=(-2, -1))


def joint_teacher_forward(x):
    if x.shape[-2] == 1:
        return x, x.new_zeros(x.shape[:-2])
    x, phase_logdet = context_phase_forward(x)
    x, amplitude_logdet = _amplitudes(x, 1)
    return x, phase_logdet + amplitude_logdet


def joint_teacher_inverse(y):
    if y.shape[-2] == 1:
        return y, y.new_zeros(y.shape[:-2])
    y, amplitude_logdet = _amplitudes(y, -1)
    y, phase_logdet = context_phase_inverse(y)
    return y, phase_logdet + amplitude_logdet


def undo_teacher_amplitudes(x):
    return _amplitudes(x, -1)[0]
