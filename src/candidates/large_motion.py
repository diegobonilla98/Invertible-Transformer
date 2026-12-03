import math

import torch


def large_motion_transport(values, gain, direction, *, bound=1.0, collar=0.1):
    if direction not in (1, -1) or not 0 < bound < math.inf or not 0 < collar < 0.5:
        raise ValueError("use direction ±1, a positive finite bound and collar in (0, 1/2)")
    inside = values.abs() < bound
    coordinate = values.clamp(-bound, bound) / bound
    peak = 1 - collar
    first = 1 - 1.5 * collar
    last = 0.5 * collar
    if direction == 1:
        size = coordinate.abs()
        center = size <= collar
        tail = size >= peak
        end = 1 - size
        profile = torch.where(center, peak - 0.5 * coordinate.square() / collar,
                              torch.where(tail, 0.5 * end.square() / collar, end - last))
        derivative = torch.where(center, -coordinate / collar,
                                 -coordinate.sign() * torch.where(tail, end / collar, 1))
        slope_change = gain * derivative
    else:
        side = torch.where(coordinate >= gain * peak, 1, -1)
        reflected = side * coordinate
        reflected_gain = side * gain
        center = reflected < collar + reflected_gain * first
        tail = reflected >= peak + reflected_gain * last
        center_mask = center.to(coordinate)
        tail_mask = tail.to(coordinate)
        left = collar * (1 - center_mask) + (1 - 2 * collar) * tail_mask
        offset = first + last * center_mask + (last - first) * tail_mask
        width = (1 - 2 * collar) + (3 * collar - 1) * (center_mask + tail_mask)
        left_derivative = torch.where(center, 0, -1)
        right_derivative = torch.where(tail, 0, -1)
        low = 1 + reflected_gain * left_derivative
        high = 1 + reflected_gain * right_derivative
        distance = reflected - (left + reflected_gain * offset)
        target_fraction = (2 * distance / (width * (low + high))).clamp(0, 1)
        root = torch.lerp(low.square(), high.square(), target_fraction).sqrt()
        fraction = 2 * distance / (width * (low + root))
        mix = (right_derivative - left_derivative) * fraction
        profile = offset + width * fraction * (left_derivative + 0.5 * mix)
        slope_change = reflected_gain * (left_derivative + mix)
    displacement = direction * bound * gain * profile
    logdet = direction * torch.log1p(slope_change)
    return torch.where(inside, displacement, 0), torch.where(inside, logdet, 0)


def large_motion_displacement(values, logits, gate, bound, max_deviation, direction, *, collar=0.1):
    count = logits.shape[-1]
    split = (count + 1) // 2
    left = logits[..., :split].mean(dim=-1, keepdim=True)
    projection = left if count == 1 else 0.5 * (left - logits[..., split:].mean(dim=-1, keepdim=True))
    gain = (max_deviation * gate * projection.tanh()).squeeze(-1)
    displacement, logdet = large_motion_transport(values, gain, direction, bound=bound, collar=collar)
    return displacement[..., None], logdet[..., None]
