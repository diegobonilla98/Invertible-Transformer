import math

import torch

from src.candidates.overlap_cycle_phase import OverlapCyclePhase, _bounded_coordinates, _complex_product, cycle_stride


def _contrast(positive, negative):
    return (0.5 * (positive - negative)).tanh()


def _last_pair(positive, negative, mass, rhs_ratio):
    first_mass, last_mass = mass.unbind(dim=-1)
    first_rhs, last_rhs = rhs_ratio.unbind(dim=-1)
    positive = torch.logaddexp(*positive.unbind(dim=-1))
    negative = torch.logaddexp(*negative.unbind(dim=-1))
    coupling = torch.logaddexp(positive, negative)
    last_diagonal = torch.logaddexp(last_mass, coupling)
    transferred = coupling + last_mass - last_diagonal
    new_mass = torch.logaddexp(first_mass, torch.logaddexp(transferred, math.log(4) + positive + negative - last_diagonal))
    contrast = _contrast(positive, negative)
    first = (first_mass - new_mass).exp() * first_rhs - (transferred - new_mass).exp() * contrast * last_rhs
    last = (last_mass - last_diagonal).exp() * last_rhs - (coupling - last_diagonal).exp() * contrast * first
    return torch.stack((first, last), dim=-1)


def solve_weighted_cycle(positive, negative, mass, rhs_ratio):
    levels = []
    while positive.shape[-1] > 2:
        count = positive.shape[-1]
        positions = torch.arange(count, device=positive.device)
        previous = positions.roll(1).remainder(2) == 1
        following = positions.roll(-1).remainder(2) == 1
        coupling = torch.logaddexp(positive, negative)
        contrast = _contrast(positive, negative)
        previous_coupling = coupling.roll(1, dims=-1)
        diagonal = torch.logaddexp(mass, torch.logaddexp(coupling, previous_coupling))
        incoming = previous_coupling + (mass - diagonal).roll(1, dims=-1)
        outgoing = coupling + (mass - diagonal).roll(-1, dims=-1)
        interaction = math.log(4) + positive + negative
        prev_increment = torch.logaddexp(incoming, interaction.roll(1, dims=-1) - diagonal.roll(1, dims=-1))
        next_increment = torch.logaddexp(outgoing, interaction - diagonal.roll(-1, dims=-1))
        new_mass = torch.logaddexp(mass, torch.where(previous, prev_increment, -math.inf))
        new_mass = torch.logaddexp(new_mass, torch.where(following, next_increment, -math.inf))
        from_previous = torch.where(previous, incoming - new_mass, -math.inf).exp()
        from_following = torch.where(following, outgoing - new_mass, -math.inf).exp()
        new_rhs = ((mass - new_mass).exp() * rhs_ratio
                   - from_previous * (contrast * rhs_ratio).roll(1, dims=-1)
                   - from_following * contrast * rhs_ratio.roll(-1, dims=-1))
        odd = slice(1, None, 2)
        levels.append(((mass - diagonal).exp()[..., odd] * rhs_ratio[..., odd],
                       (previous_coupling - diagonal).exp()[..., odd] * contrast.roll(1, dims=-1)[..., odd],
                       (coupling - diagonal).exp()[..., odd] * contrast[..., odd], count))
        path_positive = torch.logaddexp(positive + negative.roll(-1, dims=-1),
                                      negative + positive.roll(-1, dims=-1)) - diagonal.roll(-1, dims=-1)
        path_negative = torch.logaddexp(positive + positive.roll(-1, dims=-1),
                                      negative + negative.roll(-1, dims=-1)) - diagonal.roll(-1, dims=-1)
        positive = torch.where(following, path_positive, positive)[..., ::2]
        negative = torch.where(following, path_negative, negative)[..., ::2]
        mass, rhs_ratio = new_mass[..., ::2], new_rhs[..., ::2]
    solution = _last_pair(positive, negative, mass, rhs_ratio)
    for rhs, before, after, count in reversed(levels):
        paired = count // 2
        left, right = solution[..., :paired], solution.roll(-1, dims=-1)[..., :paired]
        eliminated = rhs - before * left - after * right
        interleaved = torch.stack((left, eliminated), dim=-1).flatten(-2)
        solution = torch.cat((interleaved, solution[..., paired:]), dim=-1)
    return solution


class AdaptiveOverlapCyclePhase(OverlapCyclePhase):
    def _phase_lift(self, log_weight, positive, negative, log_mass, rhs_ratio):
        solution = solve_weighted_cycle(positive, negative, log_mass, rhs_ratio)
        neighbor = solution.roll(-1, dims=-1)
        return log_weight.exp() * torch.stack((solution + neighbor, solution - neighbor), dim=-1)

    def _weight_state(self, edges):
        scale = edges.detach().abs().amax(dim=-1, keepdim=True).clamp_min(self.floor)
        scaled = edges / scale
        den = scaled.square().sum(dim=-1, keepdim=True) + (self.floor / scale).square()
        log_weight = (-2 * scale.log() - den.log()).squeeze(-1)
        soft = scaled * den.rsqrt()
        log_plus, log_minus = log_weight.unbind(dim=-1)
        total = torch.logaddexp(log_plus, log_minus)
        log_harmonic = log_plus + log_minus - total
        log_mass = math.log(2) + torch.logaddexp(log_harmonic, log_harmonic.roll(1, dims=-1))
        log_diagonal = torch.logaddexp(total, total.roll(1, dims=-1))
        return soft, log_weight, 2 * log_plus - total, 2 * log_minus - total, log_mass, log_diagonal

    def _transform(self, inputs, direction):
        dtype = inputs.dtype
        x = inputs.float() if dtype in (torch.float16, torch.bfloat16) else inputs
        if x.ndim < 2 or not x.is_floating_point() or x.shape[-2] == 0 or x.shape[-1] < 2 or x.shape[-1] % 2:
            raise ValueError("expected a real nonempty sequence with positive even feature dimension")
        count = x.shape[-2] * (x.shape[-1] // 2)
        planes = x.reshape(*x.shape[:-2], count, 2)
        vertices = count // 2
        if vertices < 2:
            return inputs, x.new_zeros(x.shape[:-2])
        stride = cycle_stride(vertices) if self.geometry == "far" else 1
        if self.geometry == "banked":
            signs = 1 - 2 * (torch.arange(vertices, device=x.device) % 2).to(x.dtype)
            reflection = torch.stack((torch.ones_like(signs), signs), dim=-1)
            edges = torch.stack((planes[..., vertices:2 * vertices, :] * reflection,
                                 planes[..., :vertices, :]), dim=-2)
        else:
            edges = planes[..., :2 * vertices, :].unflatten(-2, (vertices, 2))
        if stride != 1:
            position = torch.arange(vertices, device=x.device)
            path = (stride * position).remainder(vertices)
            original = (pow(stride, -1, vertices) * position).remainder(vertices)
            edges = edges.index_select(-3, path)
        soft, log_weight, positive, negative, log_mass, log_diagonal = self._weight_state(edges)
        outgoing_plus, outgoing_minus = soft.unbind(dim=-2)
        incoming_plus = outgoing_plus.roll(1, dims=-2)
        incoming_minus = outgoing_minus.roll(1, dims=-2) * edges.new_tensor((1.0, -1.0))
        character = _complex_product(_complex_product(outgoing_plus, outgoing_minus),
                                     _complex_product(incoming_plus, incoming_minus))
        energies = _bounded_coordinates(edges, 1.0).square().sum(dim=-1)
        descriptor = torch.cat((energies, energies.roll(1, dims=-2)), dim=-1)
        if stride != 1:
            center = self._center(descriptor.index_select(-2, original)).index_select(-2, path)
        else:
            center = self._center(descriptor)
        center = direction * center
        bare_x, bare_y = _complex_product(character, center * center.new_tensor((1.0, -1.0))).unbind(dim=-1)
        log_mass_with_floor = torch.logaddexp(log_mass, torch.full_like(log_mass, math.log(self.damping)))
        log_ratio = 0.5 * (log_mass - log_diagonal) - log_mass_with_floor
        guard = (log_mass + log_ratio).exp()
        offset_x, offset_y = guard * bare_x, guard * bare_y
        den = 1 + offset_x
        tangent = offset_y / den
        near_zero = tangent.abs() < 2**-10
        safe = torch.where(near_zero, 1, tangent)
        square = tangent.square()
        series = 1 + square * (-1 / 3 + square / 5)
        atan_over_tangent = torch.where(near_zero, series, tangent.atan() / safe)
        rhs_ratio = -2 * log_ratio.exp() * bare_y * atan_over_tangent / den
        rotation = self._phase_lift(log_weight, positive, negative, log_mass, rhs_ratio)
        sine = rotation.sin()
        cosine_delta = -2 * (0.5 * rotation).sin().square()
        left, right = edges.unbind(dim=-1)
        moved = torch.stack((left + (cosine_delta * left - sine * right),
                             right + (sine * left + cosine_delta * right)), dim=-1)
        if stride != 1:
            moved = moved.index_select(-3, original)
        if self.geometry == "banked":
            moved_plus, moved_minus = moved.unbind(dim=-2)
            moved = torch.cat((moved_minus, moved_plus * reflection), dim=-2)
        else:
            moved = moved.flatten(-3, -2)
        output = torch.cat((moved, planes[..., 2 * vertices:, :]), dim=-2)
        power = offset_x.square() + offset_y.square()
        logdet = (torch.log1p(-power) - torch.log1p(2 * offset_x + power)).sum(dim=-1)
        return output.reshape_as(x).to(dtype), logdet
