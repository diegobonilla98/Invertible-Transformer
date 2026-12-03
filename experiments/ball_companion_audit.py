import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from src.candidates.ball_companion_transport import BallCompanionTransport, spherical_ball_displacement
from src.evaluators.mathematics import directional_check, examine, parameter_search


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "experiments" / "results" / "ball_companion_audit.json"
MODES = ("angular", "rotation", "coordinate")


def build(mode, dimension=4, depth=1):
    models = [BallCompanionTransport(dimension, mode=mode, bands=1, heads=2, width=3, shift=step % 2).double()
              for step in range(depth)]
    with torch.no_grad():
        for model in models:
            model.projection.weight.normal_(0, 0.9)
            model.readout.weight.normal_(0, 0.8)
            model.base_table.normal_(0, 0.35)
    return models


class Composition(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, state):
        logdet = state.new_zeros(state.shape[:-2])
        for layer in self.models:
            state, contribution = layer(state)
            logdet = logdet + contribution
        return state, logdet

    def inverse(self, state):
        logdet = state.new_zeros(state.shape[:-2])
        for layer in reversed(self.models):
            state, contribution = layer.inverse(state)
            logdet = logdet + contribution
        return state, logdet


def check_seams():
    model = build("angular")[0]
    with torch.no_grad():
        model.base_table.zero_()
        model.readout.weight[:, :].normal_(0, 0.7)
        model.readout.weight[:model.scalar_channels].zero_()
    direction = torch.tensor([1.0, -2.0, 3.0, 4.0], dtype=torch.float64)
    direction = direction / direction.norm()
    anchor = torch.tensor([2.0, 0, 0, 0], dtype=torch.float64)
    other = torch.tensor([[0.7, -0.5, 0, 0.4], [0.8, 0.2, 0, -0.1]], dtype=torch.float64)
    cases = {}
    for label, base, companion in (
        ("ball_origin", anchor, 0 * direction),
        ("ball_boundary", anchor, model.companion[0] * direction),
        ("ball_boundary_one_axis", anchor, model.companion[0] * model.unit),
        ("zero_anchor", 0 * anchor, direction),
        ("inner_radial_boundary", anchor * math.exp(-model.radial[0]), 0.7 * direction),
        ("outer_radial_boundary", anchor * math.exp(-model.radial[1]), 0.7 * direction),
        ("remote_tail", anchor, 5 * direction),
    ):
        state = torch.cat((torch.stack(((base - companion) / math.sqrt(2),
                                       (base + companion) / math.sqrt(2))), other), dim=0)
        cases[label] = examine(model, state, -state)
    return cases


def angular_geometry():
    geom = {}
    for dimension in (2, 4, 8, 32):
        rng = torch.Generator().manual_seed(32547 + dimension)
        axis = torch.randn(4000, dimension, dtype=torch.float64, generator=rng)
        radius = torch.linspace(0, 1.5, len(axis), dtype=axis.dtype)
        values = axis / axis.norm(dim=-1, keepdim=True) * radius[:, None]
        parameters = 10 * torch.randn(values.shape, dtype=axis.dtype, generator=rng)
        ones = torch.ones_like(radius)
        change, logdet = spherical_ball_displacement(values, parameters, ones, 1)
        moved = values + change
        back, reverse = spherical_ball_displacement(moved, parameters, ones, -1)
        interior = radius < 1
        geom[str(dimension)] = {
            "radius_max_error": float((moved.norm(dim=-1) - radius).abs().max()),
            "state_max_error": float((moved + back - values).abs().max()),
            "determinant_max_closure": float((logdet + reverse).abs().max()),
            "outside_max_change": float(change[~interior].abs().max()),
            "maximum_motion": float(change.norm(dim=-1).max()),
            "max_nonzero_logdet": float(logdet.abs().max()),
        }
    return geom


@torch.no_grad()
def dtype_sweep(models):
    rows = []
    rng = torch.Generator().manual_seed(32533)
    template = torch.randn(24, 49, 4, generator=rng, dtype=torch.float64)
    other = torch.randn(template.shape, generator=rng, dtype=torch.float64)
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        for depth in (1, 4, 12):
            flow = Composition(models[:depth])
            for value in (1e-4, 0.1, 1, 10, 1e4):
                source, query = (value * data.to(dtype) for data in (template, other))
                y, d = flow(source)
                u, di = flow.inverse(y)
                x, e = flow.inverse(query)
                w, ei = flow(x)
                l2 = max(float(((u.double() - source.double()).norm() / source.double().norm())),
                         float(((w.double() - query.double()).norm() / query.double().norm())))
                rows.append({"dtype": str(dtype), "depth": depth, "input_scale": value, "relative_state": l2,
                             "abs_det_closure": float(torch.maximum((d + di).abs(), (e + ei).abs()).max())})
    return rows


def validate(records):
    metrics = ("inverse_forward_relative", "forward_inverse_independent_relative",
               "forward_logdet_error", "inverse_logdet_error", "logdet_closure", "inverse_jacobian_product_error")
    for name in ("full", "seams"):
        for key, row in records[name].items():
            assert row["forward_jacobian_sign"] == row["inverse_jacobian_sign"] == 1, (name, key, row)
            assert max(row[metric] for metric in metrics) < 1e-10, (name, key, row)
    for row in records["gradients"].values():
        assert max(row.values()) < 2e-7, row
    for row in records["isolated_spheres"].values():
        assert max(row[name] for name in ("radius_max_error", "state_max_error", "determinant_max_closure")) < 1e-12


def main():
    torch.manual_seed(32519)
    torch.set_num_threads(2)
    with sdpa_kernel(SDPBackend.MATH):
        records = {"full": {}, "gradients": {}, "seams": check_seams(), "isolated_spheres": angular_geometry()}
        configurations = tuple((mode, 4) for mode in MODES) + (("angular", 2), ("angular", 8))
        for mode, dimension in configurations:
            flow = Composition(build(mode, dimension, 2))
            state = torch.randn(5, dimension, dtype=torch.float64) * 0.8
            query = torch.randn_like(state)
            name = f"{mode}_{dimension}"
            records["full"][name] = examine(flow, state, query)
            for direction in (1, -1):
                records["gradients"][f"{name}_{direction}"] = directional_check(flow, state, direction)
        flow = build("angular")[0]
        starts = [torch.randn(4, 4, dtype=torch.float64) for _ in range(3)]
        records["optimized_condition"] = parameter_search(flow, starts, 40, True)
        records["dtype_scale_depth"] = dtype_sweep(build("angular", depth=12))
        validate(records)
    OUTPUT.write_text(json.dumps(records, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
