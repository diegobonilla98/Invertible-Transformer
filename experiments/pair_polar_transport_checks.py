import json
import math
from pathlib import Path

import torch
from torch import nn

from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "pair_polar_transport_checks.json"
CONFIG = {"seed": 13217, "threads": 2, "inner": [0.65, 0.65, 0.60], "outer": [1.50, 1.50, 1.50],
          "witness_eps": 0.15, "witness_correlation": 0.23, "attention_width": 6}


def pair_coordinates(blocks, outer):
    peak = blocks.detach().abs().amax(dim=-1)
    lower = (-outer[:2]).exp() / math.sqrt(blocks.shape[-1])
    observed = ((peak > lower) & (peak < outer[:2].exp())).all(dim=-1)
    canonical = torch.eye(2, blocks.shape[-1], dtype=blocks.dtype, device=blocks.device)
    safe = torch.where(observed[..., None, None], blocks, canonical)
    lengths = safe.square().sum(dim=-1).sqrt()
    log_lengths = lengths.log()
    unit_rows = safe / lengths[..., None]
    correlation = (unit_rows[..., 0, :] * unit_rows[..., 1, :]).sum(dim=-1)
    observed = observed & (log_lengths.abs() < outer[:2]).all(dim=-1) & (correlation.abs() < outer[2].tanh())
    correlation = torch.where(observed, correlation, 0)
    coords = torch.cat((log_lengths, correlation.atanh()[..., None]), dim=-1)
    return torch.where(observed[..., None], coords, 0), observed


def positive_root(t):
    a, b, c = t.unbind(-1)
    la, lb = a.exp(), b.exp()
    determinant_root = la * lb / c.cosh()
    entry_00, entry_01, entry_11 = la.square(), la * lb * c.tanh(), lb.square()
    normalization = (entry_00 + entry_11 + 2 * determinant_root).rsqrt()
    root = torch.stack((entry_00 + determinant_root, entry_01, entry_01, entry_11 + determinant_root), dim=-1)
    root = (normalization[..., None] * root).unflatten(-1, (2, 2))
    inverse = torch.stack((root[..., 1, 1], -root[..., 0, 1], -root[..., 1, 0], root[..., 0, 0]), dim=-1)
    inverse = (inverse / determinant_root[..., None]).unflatten(-1, (2, 2))
    return root, inverse


def bump_transform(t, amount, width, direction):
    knots = t.new_tensor([-1, -0.5, 0, 0.5, 1])
    values = t.new_tensor([0, 0.5, 1, 0.5, 0])
    gradients = t.new_tensor([0, 2, 0, -2, 0])
    coefficients = t.new_tensor([2, -2, -2, 2])
    original = t / width
    strength = amount / width
    yaw = knots + strength[..., None] * values
    active = original.abs() < 1
    q = torch.where(active, original, 0)
    locations = knots if direction == 1 else yaw
    index = ((q[..., None] >= locations).sum(dim=-1) - 1).clamp(0, 3)
    y0 = knots[index] + strength * values[index]
    first = 1 + strength * gradients[index]
    second = strength * coefficients[index]
    if direction == 1:
        delta = q - knots[index]
        result = y0 + first * delta + second * delta.square()
    else:
        response = q - y0
        delta = 2 * response / (first + (first.square() + 4 * second * response).sqrt())
        result = knots[index] + delta
    output = torch.where(active, result * width, t)
    logdet = direction * torch.where(active, (first + 2 * second * delta).log(), 0)
    return output, logdet.sum(dim=-1)


def log_volume(t, features):
    log_norms = t[..., :2].sum(dim=-1)
    return features * log_norms - (features - 1) * t[..., 2].cosh().log()


class ExperimentalPairPolar(nn.Module):
    def __init__(self, features, witness=False):
        super().__init__()
        self.features = features
        self.witness = witness
        self.projection = nn.Linear(2 * features + 1, 3 * CONFIG["attention_width"])
        self.readout = nn.Linear(CONFIG["attention_width"], 3)

    def gains(self, frame, guard, width):
        if self.witness:
            radial = CONFIG["witness_eps"] * guard * frame[..., 1, 0]
            return torch.stack((radial, torch.zeros_like(radial), torch.full_like(radial, CONFIG["witness_correlation"])), dim=-1)
        signature = torch.cat((guard[..., None] * frame.flatten(-2), guard[..., None]), dim=-1)
        q, k, v = self.projection(signature).tanh().chunk(3, dim=-1)
        q, k = 1 + 0.5 * q, 1 + 0.5 * k
        context = (q @ (k.mT @ v)) / (q @ k.sum(dim=-2, keepdim=True).mT)
        return 0.43 * width * self.readout(context).tanh()

    def transform(self, x, direction):
        count = x.shape[-2] // 2
        if count == 0:
            return x, x.new_zeros(x.shape[:-2])
        grouped = x[..., :2 * count, :].unflatten(-2, (count, 2))
        inner, outer = x.new_tensor(CONFIG["inner"]), x.new_tensor(CONFIG["outer"])
        t, regular = pair_coordinates(grouped, outer)
        ramp = ((outer - t.abs()) / (outer - inner)).clamp(0, 1)
        guard = (ramp.square() * (3 - 2 * ramp)).prod(dim=-1) * regular
        _, inv = positive_root(t)
        safe = torch.where(regular[..., None, None], grouped, 0)
        frame = inv @ safe
        amount = guard[..., None] * self.gains(frame, guard, inner)
        changed, logdet = bump_transform(t, amount, inner, direction)
        root, _ = positive_root(changed)
        mapped = torch.where(regular[..., None, None], root @ frame, grouped)
        out = torch.cat((mapped.flatten(-3, -2), x[..., 2 * count:, :]), dim=-2)
        ld = logdet + log_volume(changed, self.features) - log_volume(t, self.features)
        return out, ld.sum(dim=-1)

    def forward(self, x):
        return self.transform(x, 1)

    def inverse(self, y):
        return self.transform(y, -1)


def audit_cases():
    results = {}
    fixtures = {"repeated_gram": torch.eye(4, dtype=torch.float64),
                "guard_transition": torch.eye(4, dtype=torch.float64),
                "guard_inner_boundary": torch.eye(4, dtype=torch.float64),
                "guard_outer_boundary": torch.eye(4, dtype=torch.float64),
                "odd_and_singular": torch.eye(5, 4, dtype=torch.float64),
                "near_collinear": torch.eye(4, dtype=torch.float64),
                "outside_huge": torch.eye(4, dtype=torch.float64),
                "outside_tiny": torch.eye(4, dtype=torch.float64),
                "two_features": torch.eye(2, dtype=torch.float64)}
    fixtures["guard_transition"][2] *= math.exp(0.9)
    fixtures["guard_inner_boundary"][2] *= math.exp(CONFIG["inner"][0])
    fixtures["guard_outer_boundary"][2] *= math.exp(CONFIG["outer"][0])
    fixtures["odd_and_singular"][2] = 2 * fixtures["odd_and_singular"][3]
    fixtures["near_collinear"][2] = fixtures["near_collinear"][3] + 1e-10 * fixtures["near_collinear"][2]
    fixtures["outside_huge"][2, 2] *= 1e200
    fixtures["outside_tiny"][2, 2] *= 1e-230
    for label, x in fixtures.items():
        model = ExperimentalPairPolar(x.shape[-1]).double()
        with torch.no_grad():
            model.readout.bias.add_(0.4)
        y = torch.randn_like(x)
        check = examine(model, x, y)
        metrics = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                   "inverse_logdet_error", "inverse_jacobian_product_error", "condition")
        results[label] = {key: check[key] for key in metrics}
        assert max(abs(results[label][k]) for k in metrics[:-1]) < 3e-12, (label, check)
        if label == "guard_transition":
            derivatives = directional_check(model, x, 1)
            assert max(derivatives.values()) < 2e-6, derivatives
            blocks = jacobian(model, x).reshape(4, 4, 4, 4)
            results[label]["guard_cross_pair_rank"] = int(torch.linalg.matrix_rank(blocks[:2, :, 2:, :].reshape(8, 8), atol=1e-10))
            results[label]["guard_cross_pair_norm"] = float(blocks[:2, :, 2:, :].norm())
            assert results[label]["guard_cross_pair_rank"] <= 3
            assert results[label]["guard_cross_pair_norm"] > 1e-7
    return results


def audit_guard_channels():
    features = 4
    model = ExperimentalPairPolar(features).double()
    basis = torch.eye(features, dtype=torch.float64)
    results = []
    step = 1e-5
    for channel in range(3):
        coords = basis.new_zeros(3)
        coords[channel] = 0.9
        axis = torch.zeros_like(coords)
        axis[channel] = 1

        def receiver(current):
            root, _ = positive_root(current)
            original = torch.cat((basis[:2], root @ basis[2:]), dim=-2)
            return model(original)[0][:2]

        differential = torch.autograd.functional.jacobian(receiver, coords)[..., channel]
        finite = (receiver(coords + step * axis) - receiver(coords - step * axis)) / (2 * step)
        effect = float(differential.norm())
        error = float((differential - finite).norm().detach())
        assert effect > 1e-7 and error < 1e-8, (channel, effect, error)
        results.append({"chart_coordinate": channel, "remote_derivative_norm": effect, "finite_difference_error": error})
    return results


def audit_full_rank():
    feature_counts = [2, 4, 12]
    results = {}
    for features in feature_counts:
        model = ExperimentalPairPolar(features, witness=True).double()
        x = torch.eye(2, features, dtype=torch.float64)
        full = jacobian(model, x).reshape(2, features, 2, features)
        measures = torch.linalg.svdvals(full[0, :, 1, :])
        assert float(measures.min()) > 1e-4
        results[str(features)] = {"cross_token_rank": int(torch.linalg.matrix_rank(full[0, :, 1, :])),
                                  "cross_token_min_singular_value": float(measures.min())}
    return results


def main():
    torch.manual_seed(CONFIG["seed"])
    torch.set_num_threads(CONFIG["threads"])
    cases = audit_cases()
    full_rank = audit_full_rank()
    payload = {"configuration": CONFIG, "cases": cases, "witness": full_rank, "guard_channels": audit_guard_channels()}
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
