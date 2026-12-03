import math
from pathlib import Path

import torch

from experiments.stage_e_noaa_wind import write
from src.candidates.multi_companion_anchor import MultiCompanionAnchorTransport
from src.candidates.orthogonal_anchor_transport import OrthogonalAnchorTransport, algebra_left_table
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "orthogonal_anchor_checks.json"


def algebra_check(dimension, generator):
    indices, signs = algebra_left_table(dimension)
    mixed = torch.randn((400, dimension), dtype=torch.float64, generator=generator)
    unit = mixed / mixed.norm(dim=-1, keepdim=True)
    left = unit[..., indices] * signs
    gram_error = float((left.mT @ left - torch.eye(dimension)).abs().max())
    aligned_error = float((left[..., 0] - unit).abs().max())
    det_error = float((left.det() - 1).abs().max())
    units = torch.eye(dimension, dtype=torch.float64)
    basis = units[..., indices] * signs
    clifford = basis[:, None].mT @ basis[None, :] + basis[None, :].mT @ basis[:, None]
    target = 2 * units[..., None, None] * units
    assert torch.equal(clifford, target)
    assert aligned_error == 0 and max(gram_error, det_error) < 3e-15
    return {"gram_max_abs": gram_error, "aligned_column_max_abs": aligned_error, "det_max_abs": det_error,
            "basis_clifford_identity_exact": True}


def from_chart(anchor, partner):
    return torch.stack((anchor - partner, anchor + partner), dim=-2).flatten(-3, -2) * math.sqrt(0.5)


def fixture(dimension, kind, generator):
    anchor = torch.randn((3, dimension), generator=generator, dtype=torch.float64) + 0.3
    partner = 0.8 * torch.randn((3, dimension), generator=generator, dtype=torch.float64)
    if kind == "zero_anchor":
        anchor[0] = 0
    if kind == "parallel_rows":
        partner[1] = 0.7 * anchor[1]
    if kind == "tapers":
        anchor[0] = torch.nn.functional.normalize(anchor[0], dim=0) * math.sqrt(dimension) * math.exp(-1.6)
        partner[1] = torch.nn.functional.normalize(partner[1], dim=0) * 3.8
    if kind == "huge_partner":
        partner[1] *= 1e100
    if kind == "huge_anchor":
        anchor[1] *= 1e85
    state = from_chart(anchor, partner)
    if kind == "odd":
        state = torch.cat((state, state[:1] * 0.7), dim=-2)
    return state


def pullback(model, state):
    _, pairs = model._layout(state)
    return model._chart(pairs)


def audit_chart(dimension, generator):
    rows = {}
    for kind in ("regular", "zero_anchor", "parallel_rows", "tapers", "huge_partner", "huge_anchor", "odd"):
        model = OrthogonalAnchorTransport(dimension, bands=1, heads=2, width=6, bins=6,
                                         shift=1 if kind == "odd" else 0).double()
        with torch.no_grad():
            model.projection.weight.normal_(0, 0.7, generator=generator)
            model.readout.weight.normal_(0, 0.55, generator=generator)
            model.base_table.normal_(0, 0.22, generator=generator)
        source = fixture(dimension, kind, generator)
        target = fixture(dimension, "odd" if kind == "odd" else "regular", generator)
        metrics = examine(model, source, target)
        row = {key: metrics[key] for key in ("inverse_forward_relative", "forward_inverse_independent_relative",
                                             "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                                             "inverse_jacobian_product_error")}
        state, _ = model(source)
        initial = pullback(model, source)
        after = pullback(model, state)
        row["gate_max_abs"] = float((initial[-2] - after[-2]).abs().max().detach())
        row["signature_max_abs"] = float((initial[-1] - after[-1]).abs().max().detach())
        row["independent_inverse_logdet_error"] = float(
            (jacobian(model.inverse, target).slogdet()[1] - model.inverse(target)[1]).abs().detach())
        assert max(row.values()) < 2e-10, (dimension, kind, row)
        if kind == "regular":
            row["forward_derivative"] = directional_check(model, source)
            row["inverse_derivative"] = directional_check(model, target, -1)
            assert max(*row["forward_derivative"].values(), *row["inverse_derivative"].values()) < 3e-6
        if kind == "parallel_rows":
            assert float((state[2:4] - source[2:4]).abs().max().detach()) > 1e-4
        rows[kind] = row
    return rows


def sign_crossing():
    model = OrthogonalAnchorTransport(4, bands=1, heads=1, width=4, bins=6, positional=False).double()
    with torch.no_grad():
        model.base_table[0, 2, 0] = 1.0
    units = torch.eye(4, dtype=torch.float64)
    anchor = (2 * units[0])[None, :]
    companion = (0.25 * units[0] - 0.01 * units[1])[None, :]
    source = from_chart(anchor, companion)
    entered, logdet = model(source)
    recovered, opposite = model.inverse(entered)
    _, _, before, _, _ = pullback(model, source)
    _, _, after, _, _ = pullback(model, entered)
    values = {"before": float(before[..., 2].item()), "after": float(after[..., 2].item()),
              "state_closure": float((recovered - source).abs().max().detach()),
              "logdet_closure": float((logdet + opposite).abs().detach())}
    assert values["before"] < 0 < values["after"] and max(values["state_closure"], values["logdet_closure"]) < 1e-13
    return values


def remote_cut(dimension):
    head_width = dimension + 1
    model = OrthogonalAnchorTransport(dimension, bands=1, heads=1, width=head_width, positional=False).double()
    with torch.no_grad():
        model.projection.weight.zero_()
        model.projection.bias.zero_()
        for axis in range(dimension):
            model.projection.weight[2 * head_width + axis, axis] = 0.8
        model.projection.weight[3 * head_width - 1, 2 * dimension] = 0.8
        for axis in range(head_width):
            model.readout.weight[axis * (model.bins - 1), axis] = 0.85
    basis = torch.eye(dimension, dtype=torch.float64)
    taper = math.exp(-1.65) * math.sqrt(dimension)
    anchors = torch.stack((taper * basis[0], -taper * basis[0], math.sqrt(dimension) * basis[0]))
    source = from_chart(anchors, torch.zeros_like(anchors))
    before = jacobian(model.forward, source)
    cutoff = 4 * dimension
    singulars = torch.linalg.svdvals(before[cutoff:, :cutoff])
    assert float(singulars[head_width - 1].detach()) > 1e-4
    assert float(singulars[head_width].detach()) < 2e-14
    return {"stable_rank_count": head_width, "threshold": 1e-4,
            "smallest_nonzero": float(singulars[head_width - 1].detach()),
            "largest_null": float(singulars[head_width].detach()), "singular_values": singulars.detach().tolist()}


def audit_multi_companion(generator):
    results = {}
    for kind in ("regular", "collinear", "one_large_companion", "extreme_sibling", "zero_anchor"):
        model = MultiCompanionAnchorTransport(4, bands=1, heads=2, width=5, bins=5).double()
        with torch.no_grad():
            model.projection.weight.normal_(0, 0.6, generator=generator)
            model.readout.weight.normal_(0, 0.45, generator=generator)
            model.base_table.normal_(0, 0.3, generator=generator)
        separated = torch.randn((2, 4, 4), dtype=torch.float64, generator=generator)
        target = torch.randn((8, 4), dtype=torch.float64, generator=generator)
        separated[0, 0, 0] += 1
        if kind == "collinear":
            separated[0, 1:] = 0.25 * separated[0, :1]
        if kind == "one_large_companion":
            separated[0, 2] *= 9
        if kind == "extreme_sibling":
            separated[0, 2] *= 1e90
        if kind == "zero_anchor":
            separated[0, 0] = 0
        state = (model.token_basis.mT @ separated).flatten(0, 1)
        check = examine(model, state, target)
        row = {key: check[key] for key in ("inverse_forward_relative", "forward_inverse_independent_relative",
                                         "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                                         "inverse_jacobian_product_error")}
        mapped = model(state)[0]
        _, _, _, initial_gate, initial_signature = pullback(model, state)
        _, _, _, mapped_gate, mapped_signature = pullback(model, mapped)
        row["gate_max_abs"] = float((initial_gate - mapped_gate).abs().max().detach())
        row["signature_max_abs"] = float((initial_signature - mapped_signature).abs().max().detach())
        assert max(row.values()) < 2e-10
        occupation = initial_gate[0, 0].tolist()
        if kind == "one_large_companion":
            assert occupation[0] > 0 and min(occupation[1:5]) > 0 and max(occupation[5:9]) == 0
        if kind in ("extreme_sibling", "zero_anchor"):
            assert occupation == [0] * model.table_width
        row["gates_first_group"] = occupation
        results[kind] = row
    return results


def main():
    torch.manual_seed(94153)
    torch.set_num_threads(2)
    generator = torch.Generator(device="cpu").manual_seed(94157)
    widths = (2, 4, 8)
    result = {"algebra": {width: algebra_check(width, generator) for width in widths},
              "chart": {width: audit_chart(width, generator) for width in widths},
              "remote_cut": {width: remote_cut(width) for width in widths},
              "rank_stratum_crossing": sign_crossing(), "multi_companion": audit_multi_companion(generator)}
    write(OUTPUT, result)
    print("Verified three aligned frames and guarded nonlinear transports", flush=True)


if __name__ == "__main__":
    main()
