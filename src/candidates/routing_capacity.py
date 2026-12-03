import torch


def rotate_channels(values, angle):
    real, imag = values.unbind(dim=-1)
    cosine, sine = angle.cos(), angle.sin()
    return torch.stack((cosine * real - sine * imag, sine * real + cosine * imag), dim=-1)


def orthogonal_channel_readout(query, key, values, carrier, *, gain=1.0, centered=True):
    if values.ndim < 2 or values.shape[-1] != 2 or query.shape != values.shape[:-1] or key.shape != query.shape:
        raise ValueError("use real query and key angles per token and two real payload channels")
    if not values.is_floating_point() or not query.is_floating_point() or not key.is_floating_point():
        raise ValueError("descriptor and payload tensors must be floating point")
    if not values.shape[-2]:
        raise ValueError("a nonempty token axis is required")
    mean = values.mean(dim=-2, keepdim=True) if centered else None
    donor = values - mean if centered else values
    mixed = carrier(rotate_channels(donor, key))
    limited = mixed * (1 + mixed.square().sum(dim=-1, keepdim=True)).rsqrt()
    response = rotate_channels(limited, query)
    if centered:
        return mean + gain * (response - response.mean(dim=-2, keepdim=True))
    return gain * response
