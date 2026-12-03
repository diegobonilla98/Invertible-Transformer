import torch
from torch import nn


DEGREE_RIDGE = 0.001
LEAF_WIDTH = 16


def matern(distance):
    return (1 + distance) * torch.exp(-distance)


def dense_generator(query, key):
    affinity = matern((query.unsqueeze(-1) - key.unsqueeze(-2)).abs())
    query_scale = (affinity.sum(-1) + DEGREE_RIDGE).rsqrt()
    key_scale = (affinity.sum(-2) + DEGREE_RIDGE).rsqrt()
    cross = affinity * query_scale.unsqueeze(-1) * key_scale.unsqueeze(-2)
    zeros = torch.zeros_like(cross)
    return torch.cat((torch.cat((zeros, cross), -1), torch.cat((-cross.mT, zeros), -1)), -2)


def dense_transport(query, key, values, numerator, denominator):
    generator = dense_generator(query, key)
    identity = torch.eye(generator.size(-1), device=values.device, dtype=values.dtype)
    left = identity - denominator * generator
    right = identity + numerator * generator
    result = torch.linalg.solve(left, right @ values)
    logdet = torch.linalg.slogdet(right).logabsdet - torch.linalg.slogdet(left).logabsdet
    return result, values.size(-1) * logdet


def gather_rows(data, indices):
    return data.gather(1, indices.unsqueeze(-1).expand(-1, -1, data.size(-1)))


class OrderedKernel:
    def __init__(self, query, key):
        batch, tokens = query.shape
        sites = torch.cat((query, key), dim=-1)
        coordinates, self.order = sites.sort(dim=-1, stable=True)
        self.inverse_order = self.order.argsort(-1)
        self.count = 2 * tokens
        self.width = 1 << (self.count - 1).bit_length()
        padding = self.width - self.count
        colors = (self.order < tokens).to(query.dtype)
        qmask = nn.functional.pad(colors, (0, padding))
        kmask = nn.functional.pad(1 - colors, (0, padding))
        coordinates = torch.cat((coordinates, coordinates[:, -1:].expand(-1, padding)), dim=-1)
        self.levels = []
        width = self.width
        while width > LEAF_WIDTH:
            nodes = coordinates.reshape(batch, -1, width)
            qs = qmask.reshape_as(nodes)
            ks = kmask.reshape_as(nodes)
            mid = width // 2
            separator = nodes[..., mid:mid + 1]
            dl = separator - nodes[..., :mid]
            dr = nodes[..., mid:] - separator
            left = torch.stack((1 + dl, torch.ones_like(dl)), -1) * torch.exp(-dl).unsqueeze(-1)
            right = torch.stack((torch.ones_like(dr), dr), -1) * torch.exp(-dr).unsqueeze(-1)
            u = torch.cat((left * qs[..., :mid, None], -left * ks[..., :mid, None]), -1)
            v = torch.cat((right * ks[..., mid:, None], right * qs[..., mid:, None]), -1)
            self.levels.append((u, v))
            width = mid
        coords = coordinates.reshape(batch, -1, width)
        qleaf = qmask.reshape_as(coords)
        kleaf = kmask.reshape_as(coords)
        orientation = qleaf.unsqueeze(-1) * kleaf.unsqueeze(-2) - kleaf.unsqueeze(-1) * qleaf.unsqueeze(-2)
        self.leaf = matern((coords.unsqueeze(-1) - coords.unsqueeze(-2)).abs()) * orientation
        ones = torch.ones_like(coordinates).unsqueeze(-1)
        degrees = self.apply(ones).squeeze(-1) * (qmask - kmask)
        scale = (degrees + DEGREE_RIDGE).rsqrt()
        leaf_scale = scale.reshape_as(coords)
        self.leaf = self.leaf * leaf_scale.unsqueeze(-1) * leaf_scale.unsqueeze(-2)
        for depth, (u, v) in enumerate(self.levels):
            left_scale, right_scale = scale.reshape(batch, u.size(1), -1, 1).chunk(2, dim=2)
            self.levels[depth] = u * left_scale, v * right_scale

    def apply(self, values):
        batch, width, channels = values.shape
        result = (self.leaf @ values.reshape(batch, self.leaf.size(1), -1, channels)).reshape_as(values)
        for u, v in self.levels:
            left, right = values.reshape(batch, u.size(1), -1, channels).chunk(2, dim=2)
            contribution = torch.cat((u @ (v.mT @ right), -v @ (u.mT @ left)), dim=2)
            result = result + contribution.reshape(batch, width, channels)
        return result

    def solve(self, rhs, gain, depth=0):
        batch, groups, width, channels = rhs.shape
        if depth == len(self.levels):
            eye = torch.eye(width, device=rhs.device, dtype=rhs.dtype)
            matrix = eye - gain * self.leaf
            return torch.linalg.solve(matrix, rhs), torch.linalg.slogdet(matrix).logabsdet
        u, v = self.levels[depth]
        bases = torch.stack((u, v), dim=2).reshape(batch, 2 * groups, width // 2, 4)
        child_rhs = rhs.reshape(batch, 2 * groups, width // 2, channels)
        solved, child_logdet = self.solve(torch.cat((child_rhs, bases), dim=-1), gain, depth + 1)
        z_left = solved[:, 0::2, :, :channels]
        z_right = solved[:, 1::2, :, :channels]
        p = gain * solved[:, 0::2, :, channels:]
        q = gain * solved[:, 1::2, :, channels:]
        h_left = u.mT @ p
        h_right = v.mT @ q
        eye = torch.eye(4, device=rhs.device, dtype=rhs.dtype)
        correction = eye + h_left @ h_right
        v_right = v.mT @ z_right
        t_left = torch.linalg.solve(correction, u.mT @ z_left + h_left @ v_right)
        t_right = v_right - h_right @ t_left
        result = torch.cat((z_left + p @ t_right, z_right - q @ t_left), dim=2)
        logdet = child_logdet.reshape(batch, groups, 2).sum(-1) + torch.linalg.slogdet(correction).logabsdet
        return result, logdet


def ordered_transport(query, key, values, numerator, denominator):
    kernel = OrderedKernel(query, key)
    ordered = nn.functional.pad(gather_rows(values, kernel.order), (0, 0, 0, kernel.width - kernel.count))
    rhs = ordered + numerator * kernel.apply(ordered)
    solved, left_logdet = kernel.solve(rhs.unsqueeze(1), denominator)
    _, right_logdet = kernel.solve(rhs[:, None, :, :0], -numerator)
    result = gather_rows(solved[:, 0, :kernel.count], kernel.inverse_order)
    return result, values.size(-1) * (right_logdet - left_logdet).squeeze(1)


class AddressedMatern(nn.Module):
    def __init__(self, width, constant_addresses=False):
        super().__init__()
        if width < 4 or width % 2:
            raise ValueError("Use an even token width of at least four.")
        self.chart = nn.Linear(width - 2, 2)
        self.address = nn.Linear(2, 2)
        self.motion = nn.Parameter(torch.tensor([0.11, 0.09, -0.07]))
        self.gains = nn.Parameter(torch.tensor([0.55, 0.85]))
        self.constant_addresses = constant_addresses

    def forward(self, x, inverse=False, ordered=False):
        raw_address, payload = x[..., :2], x[..., 2:]
        lifted = raw_address + self.chart(payload).tanh()
        first, second = lifted.unbind(-1)
        shift, scale, drift = self.motion.tanh().unbind()
        if inverse:
            logscale = scale * first.tanh()
            source_second = (second - drift * first.tanh()) * (-logscale).exp()
            source_first = first - shift * source_second.tanh()
        else:
            source_first, source_second = first, second
            first = source_first + shift * source_second.tanh()
            logscale = scale * first.tanh()
            second = source_second * logscale.exp() + drift * first.tanh()
        source = torch.stack((source_first, source_second), dim=-1)
        if self.constant_addresses:
            source_for_route = torch.zeros_like(source)
        else:
            source_for_route = source
        query, key = self.address(source_for_route).unbind(-1)
        vq, vk = payload.chunk(2, dim=-1)
        values = torch.cat((vq, vk), dim=1)
        numerator, denominator = (2 * self.gains.tanh()).unbind()
        if inverse:
            numerator, denominator = -denominator, -numerator
        transport = ordered_transport if ordered else dense_transport
        output, payload_ld = transport(query, key, values, numerator, denominator)
        left, right = output.chunk(2, dim=1)
        new_payload = torch.cat((left, right), dim=-1)
        if inverse:
            target = source
            address_ld = -logscale.sum(-1)
        else:
            target = torch.stack((first, second), dim=-1)
            address_ld = logscale.sum(-1)
        new_address = target - self.chart(new_payload).tanh()
        return torch.cat((new_address, new_payload), dim=-1), address_ld + payload_ld


def guarded_transport(query, key, values, strength, radial_gain, inverse=False, guard_radius=1.0):
    if guard_radius <= 0:
        raise ValueError("The guard radius must be positive.")
    magnitude = values.abs().amax((1, 2)).clamp_min(1)
    inverse_magnitude = magnitude.reciprocal()
    normalized_energy = (values / magnitude[:, None, None]).square().sum((1, 2))
    unit = inverse_magnitude.square()
    combined = unit + normalized_energy
    delta = 0.8 * torch.tanh(radial_gain)
    if inverse:
        r = unit / combined
        u = normalized_energy / combined
        linear = u - (1 + delta) * r
        discriminant = (linear.square() + 4 * r * u).sqrt()
        positive = linear >= 0
        first_divisor = torch.where(positive, discriminant + linear, torch.ones_like(linear))
        second_divisor = torch.where(positive, torch.ones_like(r), 2 * r)
        input_scale_squared = torch.where(positive, 2 * u / first_divisor, (discriminant - linear) / second_divisor)
    else:
        input_scale_squared = torch.ones_like(unit)
    weighted_unit = input_scale_squared * unit
    reciprocal_energy = weighted_unit / (weighted_unit + normalized_energy)
    log_scale = 0.5 * torch.log1p(delta * reciprocal_energy)
    scale = log_scale.exp()
    logdet = (values.shape[1] * values.shape[2] - 2) * log_scale + torch.log1p(delta * reciprocal_energy.square())
    guard = input_scale_squared.sqrt() * guard_radius * inverse_magnitude
    gain = strength * guard / (guard.square() + normalized_energy).sqrt()
    if inverse:
        gain = -gain
        values = values / scale[:, None, None]
    generator = dense_generator(query, key) * gain[:, None, None]
    eye = torch.eye(generator.size(-1), dtype=values.dtype, device=values.device)
    result = torch.linalg.solve(eye - generator, (eye + generator) @ values)
    if inverse:
        return result, -logdet
    return result * scale[:, None, None], logdet


class JointAddressHeads(nn.Module):
    def __init__(self, address_width, payload_width, heads):
        super().__init__()
        self.query = nn.Parameter(torch.randn(heads, address_width) / address_width**0.5)
        self.key = nn.Parameter(torch.randn(heads, address_width) / address_width**0.5)
        self.left = nn.Parameter(torch.randn(heads, payload_width) / payload_width**0.5)
        self.right = nn.Parameter(torch.randn(heads, payload_width) / payload_width**0.5)

    def forward(self, query_data, key_data, payload, numerator, denominator, inverse=False):
        query = torch.einsum("bna,ha->bhn", query_data, self.query)
        key = torch.einsum("bna,ha->bhn", key_data, self.key)
        affinity = matern((query.unsqueeze(-1) - key.unsqueeze(-2)).abs())
        normalized = affinity * (affinity.sum(-1) + DEGREE_RIDGE).rsqrt().unsqueeze(-1)
        normalized = normalized * (affinity.sum(-2) + DEGREE_RIDGE).rsqrt().unsqueeze(-2)
        block = torch.einsum("bhij,hp,hq->bipjq", normalized, self.left, self.right)
        batch, tokens, width = block.shape[:3]
        cross = block.reshape(batch, tokens * width, tokens * width)
        zeros = torch.zeros_like(cross)
        skew = torch.cat((torch.cat((zeros, cross), -1), torch.cat((-cross.mT, zeros), -1)), -2)
        eye = torch.eye(skew.size(-1), dtype=skew.dtype, device=skew.device)
        if inverse:
            numerator, denominator = -denominator, -numerator
        left, right = eye - denominator * skew, eye + numerator * skew
        output = torch.linalg.solve(left, right @ payload.reshape(batch, -1, 1))
        ld = torch.linalg.slogdet(right).logabsdet - torch.linalg.slogdet(left).logabsdet
        return output.reshape_as(payload), ld
