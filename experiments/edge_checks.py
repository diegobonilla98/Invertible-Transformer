import json
from pathlib import Path

import torch

from src.candidates.edge import EdgeAttention, RelativePhaseOracle
from src.evaluators.mathematics import directional_check, examine, jacobian
from src.evaluators.phase_teacher import phase_forward, phase_inverse
from src.evaluators.sorted_teacher import sorted_teacher_forward, sorted_teacher_inverse, sorted_teacher_routing
from src.evaluators.synthetic import gaussian_log_density


SEED = 20261202
OUTPUT = Path(__file__).parent / "results" / "edge_checks.json"
AUDIT_FIELDS = (
    "inverse_forward_relative",
    "forward_inverse_independent_relative",
    "forward_logdet_error",
    "inverse_logdet_error",
    "inverse_jacobian_product_error",
)


def map_audit(model, tokens, features):
    x = torch.randn(tokens, features, dtype=torch.float64)
    x[0, :2] = 0
    independent = torch.randn_like(x)
    audit = examine(model, x, independent)
    checks = {"forward": directional_check(model, x), "inverse": directional_check(model, independent, -1)}
    data = torch.randn(2, 3, tokens, features, dtype=torch.float64)
    mapped, logdet = model(data)
    recovered, inverse_logdet = model.inverse(mapped)
    assert mapped.shape == data.shape and logdet.shape == (2, 3)
    assert (recovered - data).abs().max() < 1e-12
    assert (logdet + inverse_logdet).abs().max() < 1e-12
    assert max(audit[field] for field in AUDIT_FIELDS) < 1e-12
    assert max(max(check.values()) for check in checks.values()) < 2e-7
    return {**{field: audit[field] for field in AUDIT_FIELDS},
            "permutation_error": audit["permutation_error"], "gradients": checks}


def static_audit():
    torch.manual_seed(SEED)
    cases = (
        ("softmax", 2, 2, 1, False, False, "adjacent"),
        ("linear", 3, 4, 2, False, False, "adjacent"),
        ("softmax", 6, 4, 2, True, False, "bipartite"),
        ("linear", 5, 8, 2, True, True, "bipartite"),
        ("local", 4, 4, 2, True, False, "adjacent"),
        ("pool", 4, 4, 2, True, False, "adjacent"),
    )
    results = []
    for kernel, tokens, features, heads, relative, balanced, topology in cases:
        model = EdgeAttention(
            features, heads=heads, shift=1, kernel=kernel, relative=relative, balanced=balanced,
            topology=topology, partner_feature_shift=1,
        ).double()
        results.append({"kernel": kernel, "tokens": tokens, "features": features, "heads": heads,
                        "relative": relative, "balanced": balanced, "topology": topology,
                        **map_audit(model, tokens, features)})
    return results


def phase_transfer():
    outputs = {}
    for kernel in ("softmax", "linear", "local", "pool"):
        model = EdgeAttention(2, width=1, kernel=kernel, positional=False).double()
        with torch.no_grad():
            model.project.weight.zero_()
            model.project.bias.zero_()
            model.project.bias[0] = 1
            model.project.weight[1, 3] = 1
            model.project.weight[2, 3] = 1
            model.output.weight.zero_()
            model.output.bias.zero_()
            model.output.weight[1, 4] = 1
            if kernel in ("local", "pool"):
                divisor = 3 if kernel == "local" else 4
                model.output.bias[1] = -model.project.bias[0].tanh() / divisor
        x = torch.tensor([[1., 0.]] * 6, dtype=torch.float64)
        j = jacobian(model, x)
        derivatives = [j[1, 9].item(), j[3, 9].item()]
        if kernel == "local":
            assert derivatives == [0., 0.]
        else:
            assert derivatives[0] > 0.08 and derivatives[1] < -0.08
        outputs[kernel] = {"derivatives": derivatives, "parameters": sum(p.numel() for p in model.parameters())}
    assert len({result["parameters"] for result in outputs.values()}) == 1
    return outputs


def self_exclusion():
    torch.manual_seed(SEED)
    measurements = []
    for edges in (1, 2, 7):
        x = torch.randn(4, edges, 8, dtype=torch.float64)
        mask = torch.eye(edges, dtype=torch.bool)
        for kernel in ("softmax", "linear", "local", "pool"):
            model = EdgeAttention(4, heads=2, width=3, kernel=kernel, positional=False, exclude_self=True).double()
            projection = model.project(x).unflatten(-1, (3, 2, 3))
            query, key, value = (part.transpose(-2, -3).tanh() for part in projection.unbind(dim=-3))
            if kernel == "local":
                attended = (query + key + value) / 3
            elif kernel == "pool":
                off_diagonal = (~mask).to(value) / max(edges - 1, 1)
                attended = (query + key) / 4 + off_diagonal @ value / 2
            elif edges == 1:
                attended = torch.zeros_like(value)
            else:
                scores = query @ key.mT
                if kernel == "softmax":
                    weights = (scores / 3**0.5).masked_fill(mask, -torch.inf).softmax(dim=-1)
                else:
                    weights = (1 + scores / 6).masked_fill(mask, 0)
                    weights = weights / weights.sum(dim=-1, keepdim=True)
                attended = weights @ value
            pieces = attended.transpose(-2, -3).flatten(-2)
            raw = model.output(torch.cat((x, pieces), dim=-1)).unflatten(-1, (2, 1, 2))
            expected = (model.limit * raw / (1 + raw.square().sum(dim=-1, keepdim=True)).sqrt()).transpose(-4, -3)
            actual = model._context(x)
            error = (expected - actual).abs().max().item()
            assert error < 1e-12
            measurements.append({"kernel": kernel, "edges": edges, "dense_reference_error": error})
    return measurements


def tie_audit(model):
    keys = torch.tensor([.03, .16, .29, .45, .45, .65, .79, .92], dtype=torch.float64)
    angles = torch.linspace(-1.5, 2.1, keys.numel(), dtype=torch.float64)
    base = torch.randn(keys.numel(), 8, dtype=torch.float64)

    def input_at(values):
        radii = (values / (1 - values)).sqrt()
        block = torch.stack((radii * angles.cos(), radii * angles.sin()), dim=-1)
        x = base.clone()
        x[:, :2] = block
        x[:, 4:6] = block
        return x

    step = 1e-7
    perturbation = torch.zeros_like(keys)
    perturbation[3] = step
    plus, plus_logdet = model(input_at(keys + perturbation))
    minus, minus_logdet = model(input_at(keys - perturbation))
    exact = input_at(keys)
    center, center_logdet = model(exact)
    permutation = torch.tensor([4, 3, 7, 2, 5, 0, 1, 6])
    permuted, _ = model(exact[permutation])
    results = {
        "key_step": step,
        "output_second_difference": (plus + minus - 2 * center).abs().max().item(),
        "logdet_second_difference": (plus_logdet + minus_logdet - 2 * center_logdet).abs().item(),
        "exact_tie_permutation_error": (permuted - center[permutation]).abs().max().item(),
    }
    assert max(value for name, value in results.items() if name != "key_step") < 1e-11
    return results


def sorted_audit():
    torch.manual_seed(SEED)
    results = []
    for relative, balanced, kernel in (
        (False, False, "softmax"), (True, False, "linear"), (True, True, "linear"),
    ):
        model = EdgeAttention(
            8, heads=2, width=3, topology="sorted", partner_feature_shift=1,
            relative=relative, balanced=balanced, kernel=kernel,
        ).double()
        audit = map_audit(model, 7, 8)
        assert audit["permutation_error"] < 1e-12
        results.append({"relative": relative, "balanced": balanced, "kernel": kernel,
                        **audit, "tie": tie_audit(model)})
    return results


def bipartite_relative_product(x):
    pairs = x.shape[-2] // 2
    active_start = x.shape[-2] - pairs
    block = torch.view_as_complex(x.unflatten(-1, (-1, 2)).contiguous())
    return block[..., active_start:, :] * block[..., :pairs, :].roll(1, dims=-1).conj()


def oracle_audit():
    torch.manual_seed(SEED)
    results = {"static": [], "sorted": [], "sorted_fp32_length": []}
    for tokens in (2, 5, 12, 24):
        x = torch.randn(300, tokens, 6, dtype=torch.float64)
        x[0, 0, :2] = 0
        teacher, forward_logdet = phase_forward(x)
        base, inverse_logdet = phase_inverse(teacher)
        for balanced in (False, True):
            oracle = RelativePhaseOracle(6, balanced=balanced)
            y, analytical_logdet = oracle(x)
            reconstructed, reconstruction_logdet = oracle.inverse(y)
            shifted_base, shifted_logdet = oracle.inverse(teacher)
            comparison = {
                "forward_logdet": (forward_logdet - analytical_logdet).abs().max().item(),
                "pointwise_log_density": (
                    gaussian_log_density(base) + inverse_logdet - gaussian_log_density(shifted_base) - shifted_logdet
                ).abs().max().item(),
                "reconstruction": (reconstructed - x).abs().max().item(),
                "logdet_closure": (reconstruction_logdet + analytical_logdet).abs().max().item(),
                "relative_product": (bipartite_relative_product(y) - bipartite_relative_product(teacher)).abs().max().item(),
            }
            assert (y - teacher).norm() > 1 and max(comparison.values()) < 2e-12
            split = (tokens + 1) // 2
            assert (y[:, :split] - x[:, :split]).norm() > 1
            assert (y[:, split:] - x[:, split:]).norm() > 1
            results["static"].append({"tokens": tokens, "balanced": balanced, **comparison})
    torch.manual_seed(SEED)
    for tokens, batch in ((1, 4), (2, 128), (5, 128), (12, 128), (25, 128), (64, 64), (256, 32)):
        for feature_shift in (0, 1):
            x = torch.randn(batch, tokens, 6, dtype=torch.float64)
            if tokens > 1:
                x[0, 0, :2] = x[0, 1, :2]
                x[1, 0, :2] = 0
            oracle = RelativePhaseOracle(6, topology="sorted", partner_feature_shift=feature_shift)
            teacher, forward_logdet = sorted_teacher_forward(x, partner_feature_shift=feature_shift)
            base, inverse_logdet = sorted_teacher_inverse(teacher, partner_feature_shift=feature_shift)
            y, analytical_logdet = oracle(x)
            reconstructed, reconstruction_logdet = oracle.inverse(y)
            shifted_base, shifted_logdet = oracle.inverse(teacher)
            blocks = x.unflatten(-1, (1, 3, 2)).transpose(-4, -3)
            route = oracle._routing(blocks)
            order, gate = sorted_teacher_routing(x)
            assert torch.equal(route.order.squeeze(-2), order)
            comparison = {
                "forward_logdet": (forward_logdet - analytical_logdet).abs().max().item(),
                "pointwise_log_density": (
                    gaussian_log_density(base) + inverse_logdet - gaussian_log_density(shifted_base) - shifted_logdet
                ).abs().max().item(),
                "reconstruction": (reconstructed - x).abs().max().item(),
                "logdet_closure": (reconstruction_logdet + analytical_logdet).abs().max().item(),
                "gate": (route.gate.squeeze(-2) - gate).abs().max().item() if tokens > 1 else 0.,
            }
            assert tokens == 1 or (y - teacher).norm() > 0.1
            assert max(comparison.values()) < 2e-10
            results["sorted"].append({"tokens": tokens, "feature_shift": feature_shift, **comparison})
    for tokens in (12, 64, 256, 1024, 4096):
        oracle = RelativePhaseOracle(6, topology="sorted")
        x = torch.randn(8, tokens, 6, dtype=torch.float32)
        y, logdet = oracle(x)
        reconstructed, inverse_logdet = oracle.inverse(y)
        results["sorted_fp32_length"].append({
            "tokens": tokens,
            "reconstruction_relative": ((reconstructed - x).norm() / x.norm()).item(),
            "logdet_closure_per_coordinate": ((logdet + inverse_logdet).abs().mean() / (tokens * 6)).item(),
        })
    return results


def conditioning_witnesses():
    far_source = []
    for balanced in (False, True):
        oracle = RelativePhaseOracle(2, balanced=balanced)
        for magnitude in (1., 10., 100., 1e4, 1e8):
            x = torch.tensor([[magnitude, 0.], [1., 0.]], dtype=torch.float64)
            values = torch.linalg.svdvals(jacobian(oracle, x))
            far_source.append({"balanced": balanced, "source_magnitude": magnitude,
                               "sigma_max": values[0].item(), "condition": (values[0] / values[-1]).item()})
    sorted_pair = []
    for tokens in (16, 64, 256, 1024, 4096):
        keys = torch.full((tokens,), 0.8, dtype=torch.float64)
        keys[0] = 0.2
        keys[1] = 0.2 + 1.5 * 0.25 / tokens
        radii = (keys / (1 - keys)).sqrt()
        x = torch.stack((radii, torch.zeros_like(radii)), dim=-1)
        x[1] = x[1].flip(0)
        x.requires_grad_()
        y, logdet = RelativePhaseOracle(2, topology="sorted")(x)
        gradient, = torch.autograd.grad(y[0, 1], x)
        sorted_pair.append({"tokens": tokens, "cartesian_cross_derivative": gradient[1, 1].item(),
                            "logdet": logdet.item()})
    assert far_source[4]["sigma_max"] > 1e6 and far_source[-1]["sigma_max"] < 3
    assert sorted_pair[-1]["cartesian_cross_derivative"] > 1000
    return {"far_source": far_source, "sorted_pair": sorted_pair}


def main():
    torch.set_num_threads(2)
    report = {
        "torch": torch.__version__,
        "device": "cpu",
        "seed": SEED,
        "static": static_audit(),
        "phase_transfer": phase_transfer(),
        "self_exclusion": self_exclusion(),
        "sorted": sorted_audit(),
        "oracle": oracle_audit(),
        "conditioning": conditioning_witnesses(),
    }
    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
