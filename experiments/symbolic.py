import json
from pathlib import Path

import sympy as sp


def main():
    a, b, c, d, m, t, u, alpha = sp.symbols("a b c d m t u alpha", real=True)
    x = sp.Matrix([[a, b], [c, d]])
    skew = sp.Matrix([[0, -m], [m, 0]])
    score = x * skew * x.T
    vector_field = score * x
    variables = [a, b, c, d]
    divergence = sp.expand(sum(sp.diff(field, value) for field, value in zip(vector_field, variables)))
    jacobian = sp.Matrix(4, 1, list(vector_field)).jacobian(variables)
    gram_rate = x.T * vector_field + vector_field.T * x
    score_rate = vector_field * skew * x.T + x * skew * vector_field.T
    q = (sp.eye(2) - t * score / 2).inv() * (sp.eye(2) + t * score / 2)
    invariant = x.det()
    momentum = sp.symbols("momentum", real=True)
    rotation = q.subs(a * d - b * c, momentum).applyfunc(sp.factor)
    derivative = rotation.T * rotation.diff(momentum) * x
    correction = sum(sp.diff(invariant, coordinate) * entry for coordinate, entry in zip(variables, derivative))
    det_jacobian = sp.factor(rotation.det()**2 * (1 + correction))
    relative_squared_radius = u * (1 + alpha * u) / (1 + u)
    radial_rate = sp.factor(sp.diff(relative_squared_radius, u))
    result = {
        "seed_vector_field": str(vector_field.applyfunc(sp.expand)),
        "seed_vector_field_jacobian": str(jacobian.applyfunc(sp.expand)),
        "seed_divergence": str(divergence),
        "gram_derivative": str(gram_rate.applyfunc(sp.expand)),
        "score_derivative": str(score_rate.applyfunc(sp.expand)),
        "unbounded_seed_at_rank_one": str((sp.eye(4) + t * jacobian.subs({b: 0, c: 0, d: 0})).applyfunc(sp.factor)),
        "cayley_full_jacobian_determinant": str(det_jacobian),
        "scalar_squared_radius_derivative": str(radial_rate),
    }
    assert divergence == 0 and det_jacobian == 1
    assert gram_rate.applyfunc(sp.expand) == sp.zeros(2) and score_rate.applyfunc(sp.expand) == sp.zeros(2)
    output = Path(__file__).parent / "results" / "stage_a_symbolic.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output.name, result["cayley_full_jacobian_determinant"])


if __name__ == "__main__":
    main()
