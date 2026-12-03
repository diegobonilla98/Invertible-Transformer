import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from src.candidates.routing_capacity import orthogonal_channel_readout, rotate_channels


OUTPUT = Path(__file__).parent / "results" / "routing_capacity_checks.json"
RHO = 0.1
ETA = 0.35
CARRIER = 0.8
LENGTHS = (8, 13, 16, 24, 32, 63, 64, 128, 256)
DTYPE = torch.float64


def fast_walsh(x):
    length = x.shape[-1]
    padded = 1 << (length - 1).bit_length()
    state = F.pad(x, (0, padded - length))
    for level in range(padded.bit_length() - 1):
        half = 1 << level
        left, right = state.unflatten(-1, (-1, 2, half)).unbind(-2)
        state = torch.stack((left + right, left - right), dim=-2).flatten(-3)
    return state[..., :length] / math.sqrt(padded)


def dense_walsh(length):
    padded = 1 << (length - 1).bit_length()
    indices = torch.arange(length)
    bits = torch.arange(padded.bit_length() - 1)
    intersection = torch.bitwise_and(indices[:, None], indices[None, :])
    parity = torch.bitwise_and(intersection[..., None] >> bits, 1).sum(dim=-1) % 2
    return (1 - 2 * parity).to(DTYPE) / math.sqrt(padded)


def center(x):
    return x - x.mean(dim=-1, keepdim=True)


def readout(payload, query, key, *, guarded=True, walsh=fast_walsh):
    donor = center(payload)
    first, second = walsh(donor), walsh(key * donor)
    if guarded:
        first, second = first.tanh(), second.tanh()
    return payload.mean(dim=-1, keepdim=True) + CARRIER * center(first + RHO * query * second)


def transform(state, direction=1):
    energies = state.square().sum(dim=-1)
    features = energies / (1 + energies)
    query = (4 * (features[..., 0] - 0.4)).tanh()
    key = (3 * (features[..., 0] - 0.6)).tanh()
    scale = (1 + energies.sum(dim=-1)).rsqrt()
    phases = direction * ETA * scale * readout(features[..., 1] - 0.5, query, key)
    cosine, sine = phases.cos()[..., None], phases.sin()[..., None]
    first, second = state.unbind(dim=-1)
    return torch.stack((cosine * first - sine * second, sine * first + cosine * second), dim=-1)


def channel_readout(payload, query, key, *, centered=True):
    carrier = lambda values: fast_walsh(values.mT).mT
    return orthogonal_channel_readout(query, key, payload, carrier, gain=CARRIER, centered=centered)


def channel_transform(state, direction=1):
    energies = state.square().sum(dim=-1)
    encoded = energies / (1 + energies)
    control = math.pi * (encoded[..., 2] - 0.2) / 1.2
    contexts = channel_readout(encoded[..., :2] - 0.5, control, -control)
    contexts = torch.cat((contexts, contexts.mean(dim=-1, keepdim=True)), dim=-1)
    angle = direction * ETA * (1 + energies.sum(dim=-1, keepdim=True)).rsqrt() * contexts
    return rotate_channels(state, angle)


def exact_cut_geometry(length, *, unpadded_half=True):
    padded = 1 << (length - 1).bit_length()
    size = padded // (2 if unpadded_half and padded == length else 4)
    rows = torch.arange(size)
    columns = size + rows
    return rows, columns, math.sqrt(size / padded)


def strong_count(values, threshold):
    return int((values >= threshold).sum())


def carrier_checks(length, generator):
    rows, columns, scale = exact_cut_geometry(length)
    payload = torch.rand(length, dtype=DTYPE, generator=generator) * 0.6 - 0.3
    query = torch.rand(length, dtype=DTYPE, generator=generator) * 2 - 1
    key = torch.rand(length, dtype=DTYPE, generator=generator) * 2 - 1
    reference = dense_walsh(length)
    factored_error = (fast_walsh(payload) - reference @ payload).abs().max()
    assert factored_error <= 2e-15
    identity = torch.eye(length, dtype=DTYPE)
    p = center(identity)
    w = reference + RHO * query[:, None] * reference * key[None, :]
    matrix = 1 / length + CARRIER * (p @ w @ p)
    cut = matrix[rows[:, None], columns]
    linear_values = torch.linalg.svdvals(cut)
    linear_threshold = CARRIER * scale * (1 - RHO)
    assert strong_count(linear_values, linear_threshold - 2e-14) >= len(rows) - 2
    jacobian = torch.func.jacrev(readout)(payload, query, key)
    guarded_values = torch.linalg.svdvals(jacobian[rows[:, None], columns])
    saturation = fast_walsh(center(payload)).abs()
    dense_guarded = readout(payload, query, key, walsh=lambda x: reference @ x)
    assert (readout(payload, query, key) - dense_guarded).abs().max() <= 2e-15
    good = int((saturation[rows] <= 1).sum())
    guard_threshold = CARRIER * scale * (1 / math.cosh(1)**2 - RHO)
    assert strong_count(guarded_values, guard_threshold - 2e-14) >= good - 2
    positive = torch.ones_like(cut) + 2 * torch.eye(len(rows), dtype=DTYPE)
    diffuse = torch.linalg.svdvals(positive / positive.sum(dim=-1, keepdim=True))
    positive += len(rows) * torch.eye(len(rows), dtype=DTYPE)
    focused = torch.linalg.svdvals(positive / positive.sum(dim=-1, keepdim=True))
    assert strong_count(diffuse, 0.35) <= 5 and strong_count(focused, 0.35) == len(rows)
    return {
        "padded_walsh_length": 1 << (length - 1).bit_length(),
        "cut_payload_count": len(rows),
        "fast_dense_readout_max_error": float(factored_error),
        "linear_cut_count_above_proven_threshold": strong_count(linear_values, linear_threshold - 2e-14),
        "guarded_cut_count_above_proven_threshold": strong_count(guarded_values, guard_threshold - 2e-14),
        "linear_cut_threshold": linear_threshold, "guarded_cut_threshold": guard_threshold,
        "guarded_cut_least_singular_value": float(guarded_values[-1]),
        "diffuse_positive_second_singular_value": float(diffuse[1]),
        "focused_positive_second_singular_value": float(focused[1]),
    }


def adversarial_checks(length):
    walsh = dense_walsh(length)
    source, receiver = 1, 2
    payload = math.sqrt(length) * walsh[source]
    key = 0.7 * math.sqrt(length) * walsh[source ^ receiver]
    query = torch.zeros_like(payload)
    measure = torch.zeros_like(query)
    measure[receiver] = 1
    expected = CARRIER * RHO * 0.7 * math.sqrt(length) * (1 - 1 / length)
    raw_jvp = torch.func.jvp(lambda q: readout(payload, q, key, guarded=False), (query,), (measure,))[1]
    final_jvp = torch.func.jvp(lambda q: readout(payload, q, key, guarded=False).tanh(), (query,), (measure,))[1]
    safe_jvp = torch.func.jvp(lambda q: readout(payload, q, key), (query,), (measure,))[1]
    assert abs(float(raw_jvp[receiver]) - expected) < 1e-14
    assert abs(float(safe_jvp[receiver])) <= CARRIER * RHO
    return {"raw_receiver_derivative": float(raw_jvp[receiver]),
            "final_tanh_only_receiver_derivative": float(final_jvp[receiver]),
            "separate_tanh_receiver_derivative": float(safe_jvp[receiver]),
            "expected_raw_receiver_derivative": expected}


def ambient_checks(generator):
    state = torch.randn((13, 2, 2), dtype=DTYPE, generator=generator)
    state[1, 0] = 0
    state[3] = 0
    independent = torch.randn(state.shape, dtype=DTYPE, generator=generator)
    moved = transform(state)
    restored = transform(moved, -1)
    recovered = transform(transform(independent, -1))
    jacobian = torch.func.jacrev(transform)(state).reshape(state.numel(), state.numel())
    inverse = torch.func.jacrev(lambda y: transform(y, -1))(moved).reshape_as(jacobian)
    sign, logdet = torch.linalg.slogdet(jacobian)
    reverse_sign, reverse_logdet = torch.linalg.slogdet(inverse)
    product = inverse @ jacobian - torch.eye(state.numel(), dtype=DTYPE)
    assert sign == reverse_sign == 1
    assert max(restored.sub(state).abs().max(), recovered.sub(independent).abs().max(), product.abs().max(),
               logdet.abs(), reverse_logdet.abs()) < 2e-14
    return {"forward_inverse_max_error": float((restored - state).abs().max()),
            "independent_inverse_forward_max_error": float((recovered - independent).abs().max()),
            "inverse_jacobian_product_max_error": float(product.abs().max()),
            "forward_logabsdet": float(logdet), "inverse_logabsdet": float(reverse_logdet),
            "jacobian_condition": float(torch.linalg.cond(jacobian))}


def channel_checks(generator):
    length = 24
    rows, columns, scale = exact_cut_geometry(length)
    payload = torch.rand((length, 2), dtype=DTYPE, generator=generator) * 0.6 - 0.3
    query = torch.rand(length, dtype=DTYPE, generator=generator) * 2 * math.pi
    key = torch.rand(length, dtype=DTYPE, generator=generator) * 2 * math.pi
    jacobian = torch.func.jacrev(channel_readout)(payload, query, key)
    cut = jacobian[rows][:, :, columns].reshape(2 * len(rows), 2 * len(columns))
    guard_threshold = CARRIER * scale / (3 * math.sqrt(3))
    singulars = torch.linalg.svdvals(cut)
    assert strong_count(singulars, guard_threshold - 2e-14) >= 2 * len(rows) - 4
    query = torch.zeros_like(query)
    key = torch.zeros_like(key)
    key[columns[1::2]] = math.pi / 2
    plain = lambda q: torch.func.jacrev(lambda p: channel_readout(p, q, key, centered=False))(
        torch.zeros_like(payload))[rows[0], 0, columns, 0].abs()
    first = plain(query)
    query[rows[0]] = -math.pi / 2
    second = plain(query)
    weight = CARRIER / math.sqrt(1 << (length - 1).bit_length())
    assert (first[::2] - weight).abs().max() < 1e-14 and first[1::2].max() < 1e-14
    assert (second[1::2] - weight).abs().max() < 1e-14 and second[::2].max() < 1e-14
    planes = torch.randn((length, 3, 2), dtype=DTYPE, generator=generator)
    planes[1, 0] = 0
    y = channel_transform(planes)
    moved = channel_transform(y, -1)
    inverse_pass = channel_transform(channel_transform(planes, -1))
    ambient = torch.func.jacrev(channel_transform)(planes).reshape(planes.numel(), planes.numel())
    sign, logdet = torch.linalg.slogdet(ambient)
    errors = ((moved - planes).abs().max(), (inverse_pass - planes).abs().max(), logdet.abs())
    assert sign == 1 and max(errors) < 2e-14
    return {"length": length, "cut_payload_count": 2 * len(columns), "centered_cut_guard_threshold": guard_threshold,
            "centered_cut_count_above_proven_threshold": strong_count(singulars, guard_threshold - 2e-14),
            "switched_route_unsuppressed_weight": float(first[::2].min()),
            "switched_route_suppressed_maximum": float(torch.maximum(first[1::2].max(), second[::2].max())),
            "forward_inverse_max_error": float(errors[0]), "inverse_forward_max_error": float(errors[1]),
            "forward_logabsdet": float(logdet)}


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(134673)
    comparisons = {str(n): carrier_checks(n, generator) for n in LENGTHS}
    adversarial = {str(n): adversarial_checks(n) for n in (16, 64, 256, 1024, 4096)}
    fixtures = {"carrier": comparisons, "query_adversary": adversarial, "ambient": ambient_checks(generator),
                "adaptive_channels": channel_checks(generator)}
    OUTPUT.write_text(json.dumps(fixtures, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
