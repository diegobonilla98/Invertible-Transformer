import json
from pathlib import Path

import torch
from torch.func import jvp

from src.candidates.blocked_directional_attention import (
    blocked_exclusive_prefix_attention,
    blocked_ordered_remote_attention,
)
from src.candidates.coherent_phase_ordered import ordered_remote_attention


OUTPUT = Path(__file__).parent / "results" / "blocked_directional_attention_checks_v1.json"
DEVICE = "cpu"
SEED = 126331


def _dense_reference(query, key, value, order="prefix", blend=.5):
    query = query / torch.sqrt(.25 + torch.sum(query * query, dim=-1, keepdim=True))
    key = key / torch.sqrt(.25 + torch.sum(key * key, dim=-1, keepdim=True))
    raw_weights = 1 + .8 * torch.einsum("...hid,...hjd->...hij", query, key)
    positions = torch.arange(query.shape[-2], device=query.device)
    distance = positions[:, None] - positions
    earlier = torch.stack((distance, -distance))
    prefix_weights = torch.where(earlier > 0, raw_weights, 0)
    denominator = prefix_weights.sum(dim=-1, keepdim=True)
    prefix = torch.einsum("...hij,...hjv->...hiv", prefix_weights, value) / torch.where(denominator == 0, 1, denominator)
    if order == "prefix":
        return prefix
    neighbor = torch.einsum("hij,...hjv->...hiv", (earlier == 1).to(value), value)
    if order == "neighbor":
        return neighbor
    return (1 - blend) * prefix + blend * neighbor


def _tensors(batch, positions, key_width, value_width, *, dtype, device, generator):
    shapes = ((*batch, 2, key_width, positions), (*batch, 2, key_width, positions), (*batch, 2, value_width, positions))
    return tuple(torch.randn(shape, dtype=dtype, device=device, generator=generator).transpose(-2, -1) for shape in shapes)


def _maximum(error):
    return error.abs().max().item()


def _compare_case(inputs, block_size, order, blend, generator):
    query, key, value = tuple(tensor.detach().requires_grad_() for tensor in inputs)
    reference = _dense_reference(query, key, value, order, blend)
    shipped = ordered_remote_attention(query, key, value, order=order, neighbor_weight=blend)
    result = blocked_ordered_remote_attention(query, key, value, order=order, neighbor_weight=blend, block_size=block_size)
    readout = torch.randn(result.shape, dtype=result.dtype, device=result.device, generator=generator)
    gradient = []
    for output in (result, reference, shipped):
        grads = torch.autograd.grad((output * readout).sum(), (query, key, value), allow_unused=True)
        gradient.append(tuple(torch.zeros_like(x) if g is None else g for x, g in zip((query, key, value), grads)))
    forward_error = _maximum(result - reference)
    shipped_error = _maximum(result - shipped)
    dense_vjp_error = max(_maximum(a - b) for a, b in zip(gradient[0], gradient[1]))
    shipped_vjp_error = max(_maximum(a - b) for a, b in zip(gradient[0], gradient[2]))
    fp64 = query.dtype == torch.float64
    assert max(forward_error, shipped_error) < (2e-13 if fp64 else 2e-6)
    assert max(dense_vjp_error, shipped_vjp_error) < (2e-12 if fp64 else 6e-6)
    assert torch.count_nonzero(result[..., 0, 0, :]).item() == 0
    assert torch.count_nonzero(result[..., 1, -1, :]).item() == 0
    return {"q_shape": list(query.shape), "v_shape": list(value.shape), "dtype": str(query.dtype),
            "block_size": block_size, "order": order, "blend": blend,
            "dense_state_error": forward_error, "shipped_state_error": shipped_error,
            "dense_vjp_error": dense_vjp_error, "shipped_vjp_error": shipped_vjp_error}


def _check_unbatched_jvp(device, generator):
    inputs = tuple(tensor[0] for tensor in _tensors((), 17, 7, 4, dtype=torch.float64, device=device, generator=generator))
    tangents = tuple(torch.randn(tensor.shape, dtype=tensor.dtype, device=device, generator=generator) for tensor in inputs)
    dense = lambda *xs: _dense_reference(*(x.unsqueeze(0) for x in xs))[0]
    result, variation = jvp(blocked_exclusive_prefix_attention, inputs, tangents)
    reference, reference_variation = jvp(dense, inputs, tangents)
    error, derivative = _maximum(result - reference), _maximum(variation - reference_variation)
    assert max(error, derivative) < 2e-13
    return {"value_error": error, "jvp_error": derivative}


def _retained_bytes(function, inputs):
    inputs = tuple(tensor.detach().requires_grad_() for tensor in inputs)
    buffers = dict.fromkeys(tensor.untyped_storage().data_ptr() for tensor in inputs)

    def retain(tensor):
        storage = tensor.untyped_storage()
        buffers.setdefault(storage.data_ptr(), storage.nbytes())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(retain, lambda tensor: tensor):
        output = function(*inputs)
    assert output.grad_fn is not None
    return sum(size for size in buffers.values() if size is not None)


def _check_low_precision(device):
    query = torch.ones((2, 65_537, 1), dtype=torch.float16, device=device)
    key = -query
    value = 1.25 * query
    context = blocked_ordered_remote_attention(query, key, value)
    error = max(_maximum(context[0, 1:] - 1.25), _maximum(context[1, :-1] - 1.25))
    assert context.dtype == query.dtype and torch.isfinite(context).all() and error < 1e-3
    return {"positions": query.shape[-2], "dtype": str(context.dtype), "maximum_constant_context_error": error}


def run(device=DEVICE):
    torch.set_num_threads(1)
    generator = torch.Generator(device=device).manual_seed(SEED)
    variants = [((), 1, 1, 1, None), ((), 9, 1, 3, None), ((), 13, 4, 7, 1), ((3,), 13, 7, 4, None),
                ((2, 3), 17, 4, 7, 4), ((3,), 32, 8, 8, 16), ((2,), 13, 7, 4, 21), ((2,), 65, 16, 8, None)]
    cases = []
    for dtype in (torch.float64, torch.float32):
        for batch, positions, key_width, value_width, block_size in variants:
            inputs = _tensors(batch, positions, key_width, value_width, dtype=dtype, device=device, generator=generator)
            for order, blend in (("prefix", .5), ("neighbor", .5), ("prefix_neighbor", .37), ("prefix_neighbor", 1.)):
                cases.append(_compare_case(inputs, block_size, order, blend, generator))
    buffers = []
    for positions in (512, 2048):
        for width in (8, 16, 32):
            inputs = _tensors((2,), positions, width, width, dtype=torch.float32, device=device, generator=generator)
            blocked = _retained_bytes(blocked_ordered_remote_attention, inputs)
            shipped = _retained_bytes(ordered_remote_attention, inputs)
            assert blocked < shipped
            buffers.append({"positions": positions, "width": width, "batch": 2, "heads": 2,
                            "blocked_retained_bytes": blocked, "shipped_retained_bytes": shipped,
                            "shipped_to_blocked_ratio": shipped / blocked})
    return {"seed": SEED, "device": str(device), "cases": cases,
            "unbatched_forward_mode": _check_unbatched_jvp(device, generator),
            "half_precision_long_constant_case": _check_low_precision(device),
            "backward_buffers": {"metric": "Unique storage bytes saved for backward, excluding original input storages. "
                                            "Does not measure peak allocator memory or time.", "rows": buffers}}


if __name__ == "__main__":
    result = run()
    encoded = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if OUTPUT.is_file():
        if OUTPUT.read_bytes() != encoded:
            raise RuntimeError(f"replayed ordered attention audit disagrees with {OUTPUT}")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(encoded)
    print(json.dumps({key: value for key, value in result.items() if key != "cases"}, indent=2))
