import math

import torch


LOG_TWO_PI = math.log(2 * math.pi)


def gaussian_log_density(x):
    return -0.5 * (x.square() + LOG_TWO_PI).sum(dim=(-2, -1))


def score_teacher(x, direction=1):
    key = x[..., :, 0] + 0.6 * x[..., :, 2]
    query = x[..., :, 1] - 0.4 * x[..., :, 3]
    energy = 1 + x.square().sum(dim=(-2, -1)) / x.shape[-2]
    gate = (x[..., :, 4] * x[..., :, 5]).mean(dim=-1) / energy
    score = query[..., :, None] * key[..., None, :] - key[..., :, None] * query[..., None, :]
    weight = direction * (2.1 + torch.tanh(3 * gate)) / (energy * x.shape[-2])
    return torch.matrix_exp(weight[..., None, None] * score) @ x


def positional_teacher(x, direction=1):
    n = x.shape[-2]
    position = (torch.arange(n, device=x.device, dtype=x.dtype) + 0.5) / n
    first = torch.ones_like(position)
    second = math.sqrt(2) * torch.sin(2 * math.pi * position)
    third = math.sqrt(2) * torch.cos(4 * math.pi * position)
    generator = (first[:, None] * second[None, :] - second[:, None] * first[None, :])
    generator = generator + 0.5 * (second[:, None] * third[None, :] - third[:, None] * second[None, :])
    norm = x.square().mean(dim=(-2, -1))
    measure = (x[..., :, 0] - x[..., :, 3]).square().mean(dim=-1) / (1 + norm)
    gate = direction * 1.2 * torch.tanh(2 * measure - 0.85)
    return torch.matrix_exp(gate[..., None, None] * generator / n) @ x


def _relational_step(x, direction, length, alternate):
    split = x.shape[-1] // 2
    frozen, active = x.split(split, dim=-1)
    if alternate:
        frozen, active = active, frozen
    lagged = frozen.roll(length, dims=-2)
    opposite = frozen.roll(-length, dims=-2)
    shift = 0.8 * torch.tanh(lagged + 0.35 * frozen.flip(-1)) + 0.35 * torch.sin(opposite)
    log_scale = 0.55 * torch.tanh(lagged.flip(-1) * opposite)
    if direction == 1:
        y = active * log_scale.exp() + shift
    else:
        y = (active - shift) * (-log_scale).exp()
    blocks = (y, frozen) if alternate else (frozen, y)
    return torch.cat(blocks, dim=-1), direction * log_scale.sum(dim=(-2, -1))


def relational_teacher(x, direction=1):
    stride = max(1, x.shape[-2] // 3)
    stages = ((stride, False), (stride + 1, True))
    logdet = x.new_zeros(x.shape[:-2])
    for lag, alternate in stages if direction == 1 else reversed(stages):
        x, increment = _relational_step(x, direction, lag, alternate)
        logdet = logdet + increment
    return x, logdet


def mixture(x, generator):
    features = x.shape[-1]
    tokens = x.shape[-2]
    coefficients = x.new_tensor([
        [1.50, -0.85, 0.40, 0.00, -0.50, 0.55],
        [-1.50, 0.85, -0.40, 0.00, 0.50, -0.55],
        [0.20, 1.10, 0.20, 1.15, 0.50, 0.50],
        [-0.20, -1.10, -0.20, -1.15, -0.50, -0.50],
    ])
    centers = coefficients[:, None, :].expand(-1, tokens, features)
    component = torch.randint(len(centers), (len(x),), generator=generator, device=x.device)
    scales = x.new_tensor([0.75, 0.83, 1.05, 0.70, 0.91, 0.80])
    samples = centers[component] + scales * x
    residuals = (samples[:, None] - centers) / scales
    conditional = gaussian_log_density(residuals) - tokens * scales.log().sum()
    return samples, torch.logsumexp(conditional, dim=-1) - math.log(len(centers))


def create_samples(task, count, tokens, features, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(count, tokens, features, generator=generator, device=device)
    if task == "score_rotation":
        return x, torch.cat([score_teacher(batch) for batch in x.split(512)])
    if task == "positional_rotation":
        return x, torch.cat([positional_teacher(batch) for batch in x.split(512)])
    if task == "relational_recovery":
        return x, relational_teacher(x)[0]
    if task == "relational_density":
        samples, logdet = relational_teacher(x)
        return samples, gaussian_log_density(x) - logdet
    if task == "mixture_density":
        return mixture(x, generator)
    raise ValueError(f"unknown synthetic task {task}")
