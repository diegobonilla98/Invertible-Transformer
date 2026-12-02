import json
from pathlib import Path

import torch

from src.evaluators.mathematics import jacobian, relative_error
from src.evaluators.sorted_teacher import sorted_teacher_forward, sorted_teacher_inverse, sorted_teacher_routing


SEED = 20261202
OUTPUT = Path(__file__).parent / "results" / "sorted_teacher_checks.json"


def _check(x, independent, shift=0):
    forward = lambda value: sorted_teacher_forward(value, partner_feature_shift=shift)
    inverse = lambda value: sorted_teacher_inverse(value, partner_feature_shift=shift)
    y, logdet = forward(x)
    reconstruction, inverse_logdet = inverse(y)
    arbitrary_origin, _ = inverse(independent)
    arbitrary_reconstruction, _ = forward(arbitrary_origin)
    jf = jacobian(forward, x)
    ji = jacobian(inverse, y)
    unit = torch.eye(x.numel(), dtype=x.dtype)
    permutation = torch.randperm(x.shape[-2])
    permuted, permuted_logdet = forward(x[permutation])
    radii_x = x.unflatten(-1, (-1, 2)).norm(dim=-1)
    radii_y = y.unflatten(-1, (-1, 2)).norm(dim=-1)
    return {
        "forward_relative_error": relative_error(reconstruction, x),
        "inverse_relative_error": relative_error(arbitrary_reconstruction, independent),
        "forward_logdet_error": float((logdet - torch.linalg.slogdet(jf)[1]).abs()),
        "inverse_logdet_error": float((inverse_logdet - torch.linalg.slogdet(ji)[1]).abs()),
        "logdet_closure": float((logdet + inverse_logdet).abs()),
        "jacobian_product_error": relative_error(ji @ jf, unit),
        "permutation_relative_error": relative_error(permuted, y[permutation]),
        "permutation_logdet_error": float((logdet - permuted_logdet).abs()),
        "radial_relative_error": relative_error(radii_y, radii_x),
    }


def _values_from_key(keys):
    radius = (keys / (1 - keys)).sqrt()
    phase = keys.new_tensor([-0.5, 0.4, 1.5, 2.5])
    return torch.stack((radius * phase.cos(), radius * phase.sin()), dim=-1)


def _switch():
    cases = {}
    for perturbation in (-0.15, -0.02, 0, 0.02, 0.15):
        x = _values_from_key(torch.tensor([0.03, 0.5 + perturbation, 0.5 - perturbation, 0.97],
                                          dtype=torch.float64))
        order, gate = sorted_teacher_routing(x)
        changed, logdet = sorted_teacher_forward(x)
        cases[str(perturbation)] = {
            "order": order.tolist(), "gate": gate.tolist(), "change_norm": float((changed - x).norm()),
            "logdet": float(logdet),
        }
    assert cases["-0.15"]["order"] == [0, 1, 2, 3]
    assert cases["0.15"]["order"] == [0, 2, 1, 3]
    assert all(cases[point]["change_norm"] > 0.05 for point in ("-0.15", "0.15"))
    assert all(cases[point]["change_norm"] < 1e-14 for point in ("-0.02", "0", "0.02"))
    return cases


def _activation():
    sizes = {12: 2048, 24: 2048, 64: 1024, 256: 128}
    density = {}
    for n, count in sizes.items():
        x = torch.randn(count, n, 6, dtype=torch.float64)
        order, gate = sorted_teacher_routing(x)
        output, logdet = sorted_teacher_forward(x)
        paired = 2 * gate.shape[-1]
        ordered_x = torch.take_along_dim(x, order[..., None], dim=-2)[..., :paired, :]
        ordered_y = torch.take_along_dim(output, order[..., None], dim=-2)[..., :paired, :]
        source = ordered_x[..., 1::2, :].unflatten(-1, (-1, 2))
        initial = ordered_x[..., ::2, :].unflatten(-1, (-1, 2))
        mapped = ordered_y[..., ::2, :].unflatten(-1, (-1, 2))
        source_direction = source / source.norm(dim=-1, keepdim=True)
        before = (source_direction * initial / initial.norm(dim=-1, keepdim=True)).sum(dim=-1)
        after = (source_direction * mapped / mapped.norm(dim=-1, keepdim=True)).sum(dim=-1)
        usable = gate > 1e-3
        density[str(n)] = {
            "samples": count,
            "positive_gate_fraction": float((gate > 0).double().mean()),
            "gate_above_1e_3_fraction": float(usable.double().mean()),
            "mean_gate": float(gate.mean()),
            "input_active_pair_alignment": float(before[usable].mean()),
            "output_active_pair_alignment": float(after[usable].mean()),
            "oracle_advantage_over_gaussian_nats_per_coordinate": float(-logdet.mean() / x[0].numel()),
        }
        assert density[str(n)]["positive_gate_fraction"] > 0.2
        assert density[str(n)]["output_active_pair_alignment"] > 0.25
        assert density[str(n)]["oracle_advantage_over_gaussian_nats_per_coordinate"] > 0.01
    return density


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    x = torch.randn(5, 4, dtype=torch.float64)
    x_tied = x.clone()
    x_tied[1, :2] = x[0, :2].flip(-1)
    points = {"normal": x, "tie": x_tied, "zero": torch.zeros_like(x), "single": x[:1], "even": x[:4]}
    results = {name: _check(values, torch.randn_like(values)) for name, values in points.items()}
    switches, activation = _switch(), _activation()
    results["feature_shift"] = _check(x, torch.randn_like(x), shift=1)
    assert all(max(result.values()) < 2e-10 for result in results.values())
    record = {"seed": SEED, "mathematics": results, "switches": switches, "activation": activation}
    OUTPUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, activation)


if __name__ == "__main__":
    main()
