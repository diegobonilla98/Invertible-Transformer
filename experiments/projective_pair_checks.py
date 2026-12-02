import json
from pathlib import Path

import torch

from experiments.radial_pair_checks import _check
from src.candidates.projective_pair import ProjectivePairAttention
from src.evaluators.mathematics import jacobian, relative_error


SEED = 20261202
OUTPUT = Path(__file__).parent / "results" / "projective_pair_checks.json"


def _controlled():
    model = ProjectivePairAttention(2, width=1, kernel="linear", positional=False).double()
    with torch.no_grad():
        model.project.weight.zero_()
        model.project.bias.zero_()
        model.project.weight[-1, 0] = 1
        model.output.weight.zero_()
        model.output.bias.zero_()
        model.output.weight[0, -1] = 1
        model.read_direction.copy_(torch.tensor([[[[0.2, -0.5, 0.8, 0.1]]]], dtype=torch.float64))
        model.write_direction.copy_(torch.tensor([[[[0.8, 0.2, 0.5, -0.3]]]], dtype=torch.float64))
    return model


def _intervention():
    model = _controlled()
    x = torch.tensor([[0.0, 0.0], [1.0, 0.1], [0.5, -0.4], [0.3, 0.5]], dtype=torch.float64)
    remote = x.clone()
    remote[2, 0] += 1.25
    partner = x.clone()
    partner[1, 0] -= 0.4
    y = model(x)[0]
    r = model(remote)[0]
    p = model(partner)[0]
    back = model.inverse(y)[0]
    jf = jacobian(model, x)
    statistics = {
        "zero_endpoint_generated_norm": float(y[0].norm().detach()),
        "zero_endpoint_inverse_absolute_max": float(back[0].abs().max().detach()),
        "remote_first_pair_change": float((r[:2] - y[:2]).norm().detach()),
        "matched_first_token_change": float((p[0] - y[0]).norm().detach()),
        "first_pair_remote_jacobian_block_norm": float(jf[:4, 4:].norm()),
    }
    assert statistics["zero_endpoint_generated_norm"] > 0.01
    assert statistics["zero_endpoint_inverse_absolute_max"] < 1e-14
    assert statistics["remote_first_pair_change"] > 1e-3
    assert statistics["matched_first_token_change"] > 1e-3
    assert statistics["first_pair_remote_jacobian_block_norm"] > 1e-3
    return statistics


def _conditioning():
    model = _controlled()
    probes = []
    for magnitude in (1, 8, 64, 512, 4096, 32768):
        x = magnitude * torch.tensor([[1.0, -0.1], [-0.5, 0.2], [0.0, 0.0], [0.0, 0.0]], dtype=torch.float64)
        x[2] = torch.tensor([0.5, 0.1], dtype=torch.float64)
        x[3] = torch.tensor([0.2, 0.3], dtype=torch.float64)
        row = {"magnitude": magnitude}
        for damping in (False, True):
            model.damp_context = damping
            jf = jacobian(model, x)
            row["damped" if damping else "undamped"] = {
                "remote_block_norm": float(jf[:4, 4:].norm()),
                "jacobian_condition": float(torch.linalg.cond(jf)),
            }
        probes.append(row)
    assert probes[-1]["undamped"]["remote_block_norm"] > 50
    assert probes[-1]["undamped"]["jacobian_condition"] > 1e4
    assert all(probe["damped"]["jacobian_condition"] < 2 for probe in probes)
    return probes


def _precision():
    model = ProjectivePairAttention(6, group_size=2, kernel="linear", topology="bipartite", partner_feature_shift=1)
    results = {}
    with torch.no_grad():
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.randn(4, 17, 6, dtype=dtype)
            y, determinant = model(x)
            recovered, inverse_det = model.inverse(y)
            results[str(dtype)] = {
                "roundtrip_relative_error": relative_error(recovered.float(), x.float()),
                "max_logdet_closure": float((determinant + inverse_det).abs().max()),
            }
            assert results[str(dtype)]["roundtrip_relative_error"] < 0.02
    return results


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    even = torch.randn(6, 4, dtype=torch.float64)
    odd = torch.randn(5, 6, dtype=torch.float64)
    odd[0, :2] = 0
    tests = {
        "even_adjacent_two_heads": _check(ProjectivePairAttention(4, heads=2), even),
        "odd_bipartite_shift": _check(ProjectivePairAttention(
            6, group_size=2, topology="bipartite", partner_feature_shift=1, shift=2, kernel="linear"
        ), odd),
        "zero": _check(ProjectivePairAttention(4), torch.zeros_like(even)),
        "singleton": _check(ProjectivePairAttention(6), odd[:1]),
        "scalar_groups": _check(ProjectivePairAttention(4, heads=4, kernel="linear"), even[:3]),
    }
    intervention = _intervention()
    conditioning = _conditioning()
    precision = _precision()
    result = {
        "seed": SEED, "exact_checks": tests, "intervention": intervention, "conditioning": conditioning,
        "precision": precision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, intervention, conditioning, precision)


if __name__ == "__main__":
    main()
