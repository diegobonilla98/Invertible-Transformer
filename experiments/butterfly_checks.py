import json
import math
from pathlib import Path

import torch

from src.architectures.hybrid import Composition
from src.candidates.edge import EdgeAttention, butterfly_schedule
from src.evaluators.mathematics import directional_check, examine, jacobian


SEED = 20261202
OUTPUT = Path(__file__).parent / "results" / "butterfly_checks.json"
AUDIT_FIELDS = (
    "inverse_forward_relative",
    "forward_inverse_independent_relative",
    "forward_logdet_error",
    "inverse_logdet_error",
    "inverse_jacobian_product_error",
    "logdet_closure",
)


def reference_order(tokens, level):
    stride = 1 << level
    order = []
    remaining = []
    for token in range(tokens):
        partner = token ^ stride
        if partner >= tokens:
            remaining.append(token)
        elif token < partner:
            order.extend((token, partner))
    return order + remaining


def reachable(tokens, levels, shift=0):
    support = [1 << token for token in range(tokens)]
    for level in levels:
        order = [(token + shift) % tokens for token in reference_order(tokens, level)]
        for left, right in zip(order[::2], order[1::2]):
            support[left] = support[right] = support[left] | support[right]
    return support


def topology_audit():
    heads = 3
    shift = -5
    checked = 0
    maximum_tokens = 257
    for tokens in range(1, maximum_tokens + 1):
        positions = torch.arange(tokens).reshape(1, tokens, 1, 1).expand(heads, tokens, 1, 1)
        schedule = butterfly_schedule(tokens)
        for level in range((tokens - 1).bit_length() + 2):
            layer = EdgeAttention(
                2 * heads, heads=heads, shift=shift, topology="butterfly", butterfly_level=level,
                relative=True, balanced=True,
            )
            order = reference_order(tokens, level)
            actual = layer._matching(positions, 1)
            for head in range(heads):
                expected = [(token + shift + head) % tokens for token in order]
                assert actual[head, :, 0, 0].tolist() == expected
            assert torch.equal(layer._matching(actual, -1), positions)
            checked += 1
        full = (1 << tokens) - 1
        assert all(mask == full for mask in reachable(tokens, schedule, shift))
        assert len(schedule) <= 2 * (tokens - 1).bit_length()
    one_pass = reachable(5, (0, 1, 2))
    assert not one_pass[3] & (1 << 4)
    return {"checked_token_lengths": maximum_tokens, "checked_length_levels": checked,
            "heads_per_order": heads, "unreachable_one_pass_example": {"length": 5, "source": 4, "receiver": 3}}


def make_stack(tokens, features, heads, kernel, partner_feature_shift, shift):
    return Composition([
        EdgeAttention(
            features, heads=heads, width=3, shift=shift, kernel=kernel, topology="butterfly",
            butterfly_level=level, partner_feature_shift=partner_feature_shift, relative=True,
            balanced=True, exclude_self=True,
        )
        for level in butterfly_schedule(tokens)
    ]).double()


def maps_audit():
    results = []
    for tokens, features, heads, kernel, roll, shift in (
        (1, 2, 1, "local", 0, 0),
        (2, 4, 2, "local", 0, -1),
        (3, 4, 1, "softmax", 1, 2),
        (5, 8, 2, "linear", 1, -3),
        (8, 4, 2, "pool", 0, 1),
        (11, 4, 1, "linear", 1, 0),
    ):
        model = make_stack(tokens, features, heads, kernel, roll, shift)
        x = torch.randn(tokens, features, dtype=torch.float64)
        x[0, :2] = 0
        independent = torch.randn_like(x)
        result = examine(model, x, independent)
        assert max(result[field] for field in AUDIT_FIELDS) < 1e-12
        assert result["forward_jacobian_sign"] == result["inverse_jacobian_sign"] == 1
        gradients = {}
        if tokens > 1:
            gradients = {
                "forward": directional_check(model, x),
                "inverse": directional_check(model, independent, -1),
            }
            assert max(max(value.values()) for value in gradients.values()) < 2e-7
        batch = torch.randn(2, 3, tokens, features, dtype=torch.float64)
        out, ld = model(batch)
        reconstructed, ild = model.inverse(out)
        assert out.shape == batch.shape and ld.shape == (2, 3)
        assert (reconstructed - batch).abs().max() < 1e-12
        assert (ld + ild).abs().max() < 1e-12
        results.append({
            "tokens": tokens, "features": features, "heads": heads, "kernel": kernel, "feature_roll": roll,
            "shift": shift, "depth": len(model.layers), "condition": result["condition"],
            "gradients": gradients, **{field: result[field] for field in AUDIT_FIELDS},
        })
    return results


def aligned_angular_audit():
    results = []
    raw_gate = 0.6
    effective_gate = 1.5 * raw_gate / math.sqrt(1 + raw_gate**2)
    nu = effective_gate / (2 * math.sqrt(2))
    kappa = nu / (1 + nu)
    for tokens in (2, 3, 5, 8, 13, 16):
        shift = 2
        schedule = butterfly_schedule(tokens)
        model = make_stack(tokens, 2, 1, "local", 0, shift)
        with torch.no_grad():
            for layer in model.layers:
                layer.output.weight.zero_()
                layer.output.bias.copy_(torch.tensor([raw_gate, 0.0], dtype=torch.float64))
        x = torch.tensor([[1.0, 0.0]] * tokens, dtype=torch.float64)
        mapped, returned_logdet = model(x)
        jf = jacobian(model, x)
        angular = jf[1::2, 1::2]
        assert torch.equal(mapped, x)
        assert torch.equal(jf[::2, ::2], torch.eye(tokens, dtype=torch.float64))
        assert not jf[::2, 1::2].count_nonzero() and not jf[1::2, ::2].count_nonzero()
        expected = torch.eye(tokens, dtype=torch.float64)
        for level in schedule:
            order = [(token + shift) % tokens for token in reference_order(tokens, level)]
            factor = torch.eye(tokens, dtype=torch.float64)
            for left, right in zip(order[::2], order[1::2]):
                factor[left, left] = factor[right, right] = 1 - kappa
                factor[left, right] = factor[right, left] = kappa
            expected = factor @ expected
        chain_error = (angular - expected).abs().max().item()
        det_error = (returned_logdet - torch.linalg.slogdet(jf)[1]).abs().item()
        assert angular.min() > 0 and chain_error < 1e-14 and det_error < 1e-12
        singular = torch.linalg.svdvals(angular)
        power_two = not (tokens & (tokens - 1))
        if power_two:
            for receiver in range(tokens):
                for source in range(tokens):
                    hamming = (((receiver - shift) % tokens) ^ ((source - shift) % tokens)).bit_count()
                    prediction = kappa**hamming * (1 - kappa)**(len(schedule) - hamming)
                    assert abs(angular[receiver, source].item() - prediction) < 1e-14
            assert abs(singular[-1].item() - (1 - 2 * kappa)**len(schedule)) < 1e-14
        results.append({
            "tokens": tokens, "schedule": schedule, "angular_minimum": angular.min().item(),
            "angular_maximum": angular.max().item(), "determinant_error": det_error,
            "max_chain_discrepancy": chain_error, "angular_condition": (singular[0] / singular[-1]).item(),
            "power_two_formula_checked": power_two,
        })
    return {"effective_gate": effective_gate, "offdiagonal_edge_weight": kappa, "cases": results}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    report = {"torch": torch.__version__, "device": "cpu", "seed": SEED,
              "topology": topology_audit(), "maps": maps_audit(), "angular_witness": aligned_angular_audit()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
