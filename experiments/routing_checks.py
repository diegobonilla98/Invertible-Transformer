import json
from pathlib import Path

import torch

from src.candidates.routing import gather_tokens, sorted_routing


SEED = 20261202
CUTOFF = 0.1
OUTPUT = Path(__file__).parent / "results" / "routing_checks.json"


def _bump(distance, cutoff):
    offset = (distance / cutoff - 1).clamp(0, 1)
    interior = (offset > 0) & (offset < 1)
    safe = torch.where(interior, offset, 0.5)
    left = (-1 / safe).exp()
    right = (-1 / (1 - safe)).exp()
    return torch.where(interior, left / (left + right), (offset == 1).to(offset))


def _matrix(keys, cutoff, oracle=False):
    routing = sorted_routing(keys, cutoff)
    tokens = keys.shape[-1]
    paired = 2 * (tokens // 2)
    pair_order = routing.order[..., :paired].unflatten(-1, (paired // 2, 2))
    left, right = pair_order.unbind(-1)
    if oracle:
        distance = (keys[..., None, :] - keys[..., :, None]).abs()
        diagonal = torch.eye(tokens, dtype=torch.bool, device=keys.device)
        endpoint = torch.where(diagonal, 1, _bump(distance, cutoff)).prod(dim=-1)
        gates = endpoint.gather(-1, left) * endpoint.gather(-1, right)
    else:
        gates = routing.gate
    flattened = keys.new_zeros((*keys.shape[:-1], tokens**2))
    forward = flattened.scatter(-1, left * tokens + right, gates).unflatten(-1, (tokens, tokens))
    return forward + forward.mT


def _adjacent_tie(t):
    return torch.stack((t * 0 - 1, t * 0, 0.15 + t, 0.15 - t, t * 0 + 0.6, t * 0 + 0.9))


def _switch(t):
    return torch.stack((t * 0 - 2, t, -t, t * 0 + 2))


def _rotate(values, sign, cutoff):
    keys = values.square().sum(dim=-1)
    routing = sorted_routing(keys, cutoff)
    values = gather_tokens(values, routing.order)
    paired = 2 * routing.gate.shape[-1]
    angles = sign * 0.4 * torch.stack((routing.gate, -routing.gate), dim=-1).flatten(-2)
    xy = values[..., :paired, :]
    cos = angles.cos()[..., None]
    sin = angles.sin()[..., None]
    perpendicular = torch.stack((-xy[..., 1], xy[..., 0]), dim=-1)
    transformed = torch.cat((xy * cos + perpendicular * sin, values[..., paired:, :]), dim=-2)
    return gather_tokens(transformed, routing.undo)


def _random_oracle():
    cases = {}
    for tokens in (1, 2, 3, 5, 16, 33, 155):
        x = torch.rand(3, tokens, dtype=torch.float64, requires_grad=True)
        if tokens >= 5:
            with torch.no_grad():
                x[:, :2] = 0.38
        cutoff = 0.45 / tokens
        y = _matrix(x, cutoff)
        reference = _matrix(x, cutoff, oracle=True)
        permutation = torch.randperm(tokens)
        permuted = _matrix(x[..., permutation], cutoff)
        oracle_discrepancy = float((reference - y).abs().max().detach())
        equivariance = float((permuted - y[..., permutation, :][..., permutation]).abs().max().detach())
        derivative_discrepancy = 0.0
        if tokens > 1:
            probe = torch.randn_like(y)
            grad = torch.autograd.grad((probe * y).sum(), x)[0]
            true_grad = torch.autograd.grad((probe * reference).sum(), x)[0]
            derivative_discrepancy = float((grad - true_grad).abs().max())
        cases[str(tokens)] = {
            "gate_discrepancy": oracle_discrepancy,
            "permutation_discrepancy": equivariance,
            "gradient_discrepancy": derivative_discrepancy,
        }
        assert oracle_discrepancy < 2e-12
        assert equivariance < 2e-12
        assert derivative_discrepancy < 2e-9
    return cases


def _tie_tests():
    t = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    h = t.new_tensor(1e-6)
    fixed_pair = _matrix(_adjacent_tie(t), CUTOFF)[0, 1]
    nearby = lambda a: _matrix(_adjacent_tie(a), CUTOFF)[0, 1]
    naive = lambda a: _bump(_adjacent_tie(a).sort().values[2], CUTOFF)
    derivative = torch.autograd.grad(fixed_pair, t, create_graph=True)[0]
    curvature = torch.autograd.grad(derivative, t)[0]
    data = {
        "true_gate_at_tie": float(fixed_pair.detach()),
        "true_derivative_at_tie": float(derivative.detach()),
        "true_second_derivative_at_tie": float(curvature),
        "true_left_secant": float(((nearby(t) - nearby(t - h)) / h).detach()),
        "true_right_secant": float(((nearby(t + h) - nearby(t)) / h).detach()),
        "naive_left_secant": float(((naive(t) - naive(t - h)) / h).detach()),
        "naive_right_secant": float(((naive(t + h) - naive(t)) / h).detach()),
    }
    assert abs(data["true_derivative_at_tie"]) < 1e-12
    assert data["naive_left_secant"] > 10 and data["naive_right_secant"] < -10
    assert abs(data["true_left_secant"]) < 0.001 and abs(data["true_right_secant"]) < 0.001
    switches = {}
    for displacement in (-0.3, -0.02, 0.0, 0.02, 0.3):
        x = _switch(t.new_tensor(displacement))
        route = _matrix(x, CUTOFF)
        edges = torch.triu(route, diagonal=1).nonzero().tolist()
        switches[str(displacement)] = edges
    assert switches == {
        "-0.3": [[0, 1], [2, 3]], "-0.02": [], "0.0": [], "0.02": [], "0.3": [[0, 2], [1, 3]],
    }
    return data, switches


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    oracle = _random_oracle()
    ties, switches = _tie_tests()
    rotations = {}
    for dtype in (torch.float32, torch.float64):
        values = torch.randn(4, 33, 2, dtype=dtype)
        values[:, -1] = values[:, 0]
        y = _rotate(values, 1, 0.01)
        reconstructed = _rotate(y, -1, 0.01)
        error = float((values - reconstructed).abs().max())
        rotated = float((y - values).abs().max())
        assert rotated > 0.1 and error < 2e-6
        rotations[str(dtype)] = {"roundtrip_absolute_max": error, "forward_change_absolute_max": rotated}
    result = {"seed": SEED, "dense_oracle": oracle, "tie": ties, "edge_switch": switches, "rotation": rotations}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, ties, rotations)


if __name__ == "__main__":
    main()
