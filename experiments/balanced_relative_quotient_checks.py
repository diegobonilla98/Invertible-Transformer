import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from experiments.joint_phase_controllability_checks import add, bracket, dot, product, unit
from src.candidates.edge import EdgeAttention


OUTPUT = Path(__file__).parent / "results" / "balanced_relative_quotient_checks_v1.json"
TREES = (((0, 1), (1, 2)), ((1, 0), (1, 2), (3, 2), (3, 4)),
         ((0, 1), (2, 0), (0, 3), (4, 0)), ((0, 1), (2, 1), (3, 1), (3, 4), (5, 3)))


def _gram_checks(edges):
    vertex_count = len(edges) + 1
    size = len(edges)
    inverse_weights = tuple(Fraction(3 * i + 1, 7 * i + 8) for i in range(vertex_count))
    vertices = [add(unit(vertex_count, i), product(-1, unit(vertex_count, j))) for i, j in edges]
    gram = tuple(tuple(dot(u, tuple(w * x for w, x in zip(inverse_weights, v))) for u in vertices) for v in vertices)
    axes = tuple(unit(size, i) for i in range(size))
    adjacent, propagated = 0, 0
    for i, yi in enumerate(gram):
        reached = {i}
        for j, yj in enumerate(gram):
            c, q = gram[i][j], gram[j][j]
            assert i == j or abs(c) < q
            if i == j or not c:
                continue
            minus_j = product(-1, axes[j])
            actual = bracket(bracket((axes[i], yi), (axes[j], yj)), (minus_j, yj))
            assert actual == (axes[i], product(c, add(product(c + q, yi), product(-2 * q, yj))))
            reached.add(j)
            adjacent += 1
        while len(reached) < size:
            previous_size = len(reached)
            for j in sorted(reached - {i}):
                yj = gram[j]
                c, q = gram[i][j], gram[j][j]
                for k, yk in enumerate(gram):
                    if k in reached or not gram[j][k]:
                        continue
                    actual = bracket(bracket((axes[i], yj), (axes[j], yk)), (product(-1, axes[j]), yj))
                    coefficient = gram[i][k] * (c + 2 * q) - q * gram[j][k]
                    expected = add(product(coefficient, yj), product(-q * (c + q), yk))
                    assert actual == (axes[i], expected)
                    reached.add(k)
                    propagated += 1
            assert len(reached) > previous_size
    return {"vertices": vertex_count, "edges": edges, "adjacent_exact_identities": adjacent,
            "propagated_exact_identities": propagated}


def _poisson_checks():
    theta = 2 * np.pi * np.arange(16384) / 16384
    unit_phasor = np.exp(1j * theta)
    worst = 0.
    for c in (.25, -.55j, .7 + .25j):
        target = (1 - abs(c)**2) / np.abs(1 - np.conjugate(c) * unit_phasor**2)**2
        entropy = np.mean(target * np.log(target))
        worst = max(worst, abs(target.mean() - 1), abs(entropy + np.log1p(-abs(c)**2)),
                    abs(np.mean(target * unit_phasor)), abs(np.mean(target * unit_phasor**2) - c))
        for b in (0., .1, .2 - .3j, .5j, -.44 + .55j, .9, -.97j):
            model = (1 - abs(b)**2) / np.abs(1 - np.conjugate(b) * unit_phasor)**2
            predicted = np.log1p(-abs(b)**2) - np.log(np.abs(1 - c * np.conjugate(b)**2))
            assert predicted <= 0
            worst = max(worst, abs(np.mean(target * np.log(model)) - predicted))
    assert worst < 2e-13
    return worst


def _layer(shift, center):
    layer = EdgeAttention(2, heads=1, width=2, shift=shift, limit=1.5, positional=False, relative=True,
                          balanced=True).double()
    with torch.no_grad():
        layer.output.weight.zero_()
        layer.output.bias.copy_(torch.tensor(center, dtype=torch.float64) /
                                math.sqrt(layer.limit**2 - sum(v*v for v in center)))
    return layer


def _source_checks():
    torch.manual_seed(101741)
    torch.set_num_threads(1)
    weight_error, symmetry_error = 0., 0.
    layers = (_layer(0, (.3, -.4)), _layer(1, (.45, .2)), _layer(0, (.15, .55)))
    with torch.no_grad():
        for length in (3, 5, 6, 8):
            radius = .2 + 2 * torch.rand((12, length), dtype=torch.float64)
            theta = 2 * math.pi * torch.rand((12, length), dtype=torch.float64)
            phase = torch.stack((theta.cos(), theta.sin()), dim=-1)
            state = radius[..., None] * phase
            lift_displacement = torch.zeros_like(radius)
            for layer in layers:
                output, _ = layer(state)
                cross = state[..., 0] * output[..., 1] - state[..., 1] * output[..., 0]
                lift_displacement += torch.atan2(cross, (state * output).sum(-1))
                state = output
            weight_error = max(weight_error, ((1 + radius.square()).sqrt() * lift_displacement).sum(-1).abs().max().item())
            if length % 2:
                continue
            before, rotated = phase, phase.roll(2, dims=-2)
            for layer in layers:
                before, logdet = layer(before)
                rotated, rotated_ld = layer(rotated)
                symmetry_error = max(symmetry_error, (rotated - before.roll(2, dims=-2)).abs().max().item(),
                                     (logdet - rotated_ld).abs().max().item())
    assert max(weight_error, symmetry_error) < 2e-13
    return {"weighted_lift_error": weight_error, "equal_radii_cycle_rot2_symmetry_error": symmetry_error}


def run():
    return {"exact_gram_brackets": [_gram_checks(tree) for tree in TREES],
            "max_poisson_quadrature_error": _poisson_checks(), "production_edge_checks": _source_checks()}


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
