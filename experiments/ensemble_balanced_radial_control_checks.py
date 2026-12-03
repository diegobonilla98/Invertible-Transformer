import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call, jacrev, jvp

from src.candidates.edge import EdgeAttention


OUTPUT = Path(__file__).parent / "results" / "ensemble_balanced_radial_control_checks_v1.json"
TREES = (((0, 1), (2, 1)), ((0, 1), (0, 2), (0, 3)),
         ((0, 1), (2, 1), (2, 3), (4, 3)),
         ((0, 1), (2, 1), (2, 3), (2, 4), (5, 4), (5, 6)))


def _incidence(edges):
    basis = torch.eye(len(edges) + 1, dtype=torch.float64)
    return torch.stack([basis[i] - basis[j] for i, j in edges], dim=-1)


def _edge_action(damped):
    module = EdgeAttention(2, heads=1, width=2, limit=1.5, positional=False, relative=True,
                           balanced=True, damp_partner=damped).double()
    with torch.no_grad():
        module.output.weight.zero_()
    return module


def _tangent_multipliers(module, radii, incidence, edge, i, j, reverse=False):
    zero = radii.new_zeros(2)
    tangent = radii.new_tensor((0, (-1 if reverse else 1) / module.limit))
    indices = [j, i] if reverse else [i, j]
    pair = torch.stack((radii[indices], zero), dim=-1)
    _, (dstate, _) = jvp(lambda b: functional_call(module, {"output.bias": b}, (pair,)), (zero,), (tangent,))
    quotient = .5 * (dstate[:, 1] / radii[indices]) @ incidence[indices]
    return quotient[edge] * quotient.sum()


def _analytic_features(x, edges, incidence, include_damped):
    left = torch.tensor([i for i, _ in edges])
    right = torch.tensor([j for _, j in edges])
    gram = incidence.mT @ (x[:, None] * incidence)
    carrier = gram.sum(0) / gram.diagonal()
    common = (1 - x[left].square()) * (1 - x[right].square()) * carrier
    plus, minus = x[left].square() * common, x[right].square() * common
    if include_damped:
        return torch.cat((plus, minus, (plus[0] * x[right[0]].square()).view(1)))
    return torch.cat((plus, minus))


def _test_radial_recovery(undamped, damped, edges, generator):
    incidence = _incidence(edges)
    size = len(edges)
    differential_errors = []
    recovery_errors = []
    anchor = edges[0][1]
    selector = torch.eye(size + 1, dtype=torch.float64)[anchor:anchor + 1]
    reconstruction = torch.cat((incidence.mT, selector), dim=0)
    for x in (.12 + .8 * torch.rand((12, size + 1), dtype=torch.float64, generator=generator)):
        radii = (x.reciprocal().square() - 1).sqrt()
        plus = torch.stack([_tangent_multipliers(undamped, radii, incidence, e, i, j)
                            for e, (i, j) in enumerate(edges)])
        minus = torch.stack([_tangent_multipliers(undamped, radii, incidence, e, i, j, reverse=True)
                             for e, (i, j) in enumerate(edges)])
        i, j = edges[0]
        extra = _tangent_multipliers(damped, radii, incidence, 0, i, j)
        analytic = _analytic_features(x, edges, incidence, True)
        differential_errors.append((torch.cat((plus, minus, extra[None])) - analytic).abs().max().item())
        observations = .5 * torch.cat(((plus / minus).log(), (extra / plus[0]).log()[None]))
        estimate = torch.linalg.solve(reconstruction, observations).exp()
        recovery_errors.append((estimate - x).abs().max().item())
    critical = torch.full((size + 1,), 1 / math.sqrt(3), dtype=torch.float64)
    ranks = [torch.linalg.svdvals(jacrev(lambda x: _analytic_features(x, edges, incidence, damp))(critical))[-1].item()
             for damp in (False, True)]
    assert max(differential_errors + recovery_errors) < 1e-14
    assert ranks[0] < 2e-15 and ranks[1] > 1e-3
    return {"vertices": size + 1, "edges": edges, "draws": 12,
            "max_tangent_feature_error": max(differential_errors), "max_recovered_invnorm_error": max(recovery_errors),
            "critical_min_singular_value_undamped": ranks[0], "critical_min_singular_value_damped": ranks[1]}


def _stack(module, damped, x, phases, edges, use_damped):
    radius = (x.reciprocal().square() - 1).sqrt()
    values = radius[:, None] * phases
    ld = values.new_zeros(())
    for index, (i, j) in enumerate((*edges, *reversed(edges))):
        order = [i, j] if index % 2 == 0 else [j, i]
        amp = values.new_tensor((.3 - .04 * index, (-1)**index * .6))
        bias = amp / (module.limit**2 - amp.square().sum()).sqrt()
        current = damped if index == 0 and use_damped else module
        mapped, update_ld = functional_call(current, {"output.bias": bias}, (values[order],))
        values = values.index_copy(0, torch.tensor(order), mapped)
        ld = ld + update_ld
    return values / radius[:, None], ld


def _collision_checks(undamped, damped):
    edges = TREES[0]
    positions = torch.tensor((.1, 1.15, -.75), dtype=torch.float64)
    phasors = torch.stack((positions.cos(), positions.sin()), dim=-1)
    construction = lambda x, toggle: _stack(undamped, damped, x, phasors, edges, toggle)
    equal_radii = (1., math.sqrt(2 + math.sqrt(5)))
    cases = [("equal", tuple(torch.full((3,), 1 / math.hypot(1, r), dtype=torch.float64) for r in equal_radii))]
    squared_scale = .25
    feature = squared_scale * (1 - squared_scale) * (1 - squared_scale / 3)
    other_scale = next(float(z.real) for z in np.roots((1 / 3, -4 / 3, 1, -feature))
                       if abs(z.imag) < 1e-13 and squared_scale + .1 < z.real < 1)
    ray = torch.tensor((1., 1 / math.sqrt(3), 1.), dtype=torch.float64)
    cases.append(("bipartition_unequal", (math.sqrt(squared_scale) * ray, math.sqrt(other_scale) * ray)))
    checked = []
    for name, (x, y) in cases:
        before, before_ld = construction(x, False)
        after, after_ld = construction(y, False)
        damped_separation = (construction(x, True)[0] - construction(y, True)[0]).abs().max().item()
        phase_error = (before - after).abs().max().item()
        ld_error = (before_ld - after_ld).abs().item()
        assert max(phase_error, ld_error) < 5e-14 and damped_separation > 1e-3
        checked.append({"ray": name, "undamped_phase_error": phase_error, "undamped_logdet_error": ld_error,
                        "damped_phase_separation": damped_separation})
    critical = torch.full((3,), 1 / math.sqrt(3), dtype=torch.float64)
    _, derivative = jvp(lambda x: construction(x, False), (critical,), (critical,))
    maximum_critical_derivative = max(t.abs().max().item() for t in derivative)
    assert maximum_critical_derivative < 5e-14
    return {"collisions": checked, "critical_undamped_scale_derivative": maximum_critical_derivative}


def run():
    torch.manual_seed(2491)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(2491)
    undamped, damped = _edge_action(False), _edge_action(True)
    return {"radial_recovery": [_test_radial_recovery(undamped, damped, edges, generator) for edges in TREES],
            "production_collisions": _collision_checks(undamped, damped)}


if __name__ == "__main__":
    result = run()
    encoded = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode("utf-8")
    if OUTPUT.is_file():
        if OUTPUT.read_bytes() != encoded:
            raise RuntimeError(f"replayed audit disagrees with {OUTPUT}")
    else:
        with OUTPUT.open("xb") as stream:
            stream.write(encoded)
    print(result)
