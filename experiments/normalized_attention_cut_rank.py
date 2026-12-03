import json
from pathlib import Path

import sympy as sp
import torch


OUTPUT = Path(__file__).parent / "results" / "normalized_attention_cut_rank.json"
CASES = ((1, 3, 5, "mixed"), (2, 4, 3, "mixed"), (4, 5, 2, "adjacent"), (2, 4, 3, "constant"),
         (3, 4, 2, "independent"), (4, 5, 1, "partial"))


def positive_rows(count, width):
    rows = sp.ones(count, width)
    for i in range(count):
        rows[i, i] += sp.Rational(1, 4)
    return rows


def exact_case(rank, width, values, layout):
    initial = positive_rows(rank, width)
    queries = initial
    if layout == "mixed":
        queries = initial.col_join(sp.ones(1, rank) * initial / rank)
    if layout == "adjacent":
        queries = initial.col_join(sp.Matrix.vstack(*[(initial.row(i) + initial.row(i + 1)) / 2 for i in range(rank - 1)]))
    if layout == "partial":
        queries = initial.col_join((initial.row(0) + initial.row(1)) / 2)
    count = queries.rows
    keys = positive_rows(width, width)
    moment = keys.T * sp.ones(width, 1) / width
    rows = initial * moment
    if layout == "constant":
        target = sp.ones(rank, values) / 2000
    elif layout in ("adjacent", "partial"):
        target = sp.Matrix(rank, values, lambda i, col: sp.Rational(i, 2000) if col == 0 else 0)
    else:
        target = sp.Matrix(rank, values, lambda i, col: sp.Rational(1, 2000) if i == col else 0)
    projected = initial.T * (initial * initial.T).inv() * sp.diag(*rows) * target
    payload = width * keys.T.inv() * projected
    assert max(map(abs, payload)) < 1 and queries.rank() == rank
    denominator = queries * moment
    contexts = sp.diag(*[1 / term for term in denominator]) * queries * projected
    basis = sp.Matrix.hstack(*queries.columnspace())
    orthogonal = queries.T.nullspace()
    complement = sp.Matrix.vstack(*[value.T for value in orthogonal]) if orthogonal else sp.zeros(0, count)
    restrictions = sp.Matrix.vstack(*[complement * sp.diag(*contexts[:, col]) * basis for col in range(values)])
    homogeneous_null = rank - restrictions.rank()
    assert homogeneous_null >= 1
    expected = rank * (values + 1) - homogeneous_null
    assert expected == (rank * values if layout in ("constant", "independent")
                        else min(count * values, rank * (values + 1) - 1))
    return queries, keys, payload, expected, homogeneous_null


def numeric_case(queries, keys, payload):
    q, k, v = (torch.tensor(m.tolist(), dtype=torch.float64) for m in (queries, keys, payload))
    n = len(k)

    def ratio(key, value):
        numerator = q @ (key.mT @ value / n)
        normalization = q @ key.mean(dim=0)
        return (numerator / normalization[:, None]).flatten()

    a, b = torch.autograd.functional.jacobian(ratio, (k, v))
    direct = torch.cat((a.flatten(start_dim=1), b.flatten(start_dim=1)), dim=-1)
    random = torch.Generator().manual_seed(85271)
    dk = torch.randn(k.shape, dtype=torch.float64, generator=random)
    dv = torch.randn(v.shape, dtype=torch.float64, generator=random)
    d = q @ k.mean(dim=0)
    changed = (q @ ((dk.mT @ v + k.mT @ dv) / n) - (q @ dk.mean(dim=0))[:, None] *
               ratio(k, v).unflatten(0, (len(q), v.shape[-1]))) / d[:, None]
    product = direct @ torch.cat((dk.flatten(), dv.flatten()))
    assert torch.allclose(changed.flatten(), product, rtol=1e-12, atol=1e-13)
    spectrum = torch.linalg.svdvals(direct)
    return int((spectrum > 1e-10).sum()), float(spectrum[0]), float((changed.flatten() - product).abs().max())


def donor_moment_checks():
    random = torch.Generator().manual_seed(85279)
    results = []
    for donors, width, values, active_keys, active_values in ((1, 4, 3, 1, 0), (3, 4, 3, 2, 1), (6, 4, 3, 2, 3)):
        keys = torch.randn((donors, active_keys), dtype=torch.float64, generator=random) @ torch.randn(
            (active_keys, width), dtype=torch.float64, generator=random)
        payload = torch.randn((donors, active_values), dtype=torch.float64, generator=random) @ torch.randn(
            (active_values, values), dtype=torch.float64, generator=random)
        ones = keys.new_ones((donors, 1))

        def moment(k, v):
            return (k.mT @ torch.cat((v, ones), dim=-1)).flatten()

        by_key, by_value = torch.autograd.functional.jacobian(moment, (keys, payload))
        observed = int(torch.linalg.matrix_rank(torch.cat((by_key.flatten(start_dim=1), by_value.flatten(start_dim=1)), dim=-1)))
        a = int(torch.linalg.matrix_rank(keys))
        h = int(torch.linalg.matrix_rank(torch.cat((payload, ones), dim=-1)))
        expected = width * h + a * (values + 1 - h)
        assert observed == expected
        results.append({"donors": donors, "projected_key_width": width, "value_width": values,
                        "key_rank": a, "augmented_value_rank": h, "formula_rank": expected, "ad_rank": observed})
    return results


def main():
    torch.set_num_threads(2)
    rows = []
    for rank, width, values, layout in CASES:
        queries, keys, payload, exact, null = exact_case(rank, width, values, layout)
        numerical, largest, gap = numeric_case(queries, keys, payload)
        assert exact == numerical
        rows.append({"query_rank": rank, "key_width": width, "value_width": values, "rows": queries.rows,
                     "layout": layout, "exact_projected_kernel_dimension": null, "moment_rank": exact,
                     "key_value_ad_rank": numerical, "largest_singular": largest, "analytic_jvp_max_abs": gap})
    result = {"scope": "exact rational projected moment rank and independent key/value derivative with fixed queries",
              "cases": rows, "donor_moment_cases": donor_moment_checks()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
