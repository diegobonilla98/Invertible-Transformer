import torch

from experiments import stage_d_sparse_banded_fit as study
from experiments import stage_d_triangular_banded_fit as frames
from experiments.banded_pair_polar_checks import repeated_frames
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from experiments.sparse_banded_rank_diagnostics import run as rank_diagnostic
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.orthogonal_triangular_banded import DenseContextTriangularTransport, OrthogonalChannelTriangularTransport
from src.evaluators.mathematics import directional_check, examine


OUTPUT = study.OUTPUT.parent / "stage_d_rotating_carrier_fit_v1"
PROTOCOL = study.ROOT / "research" / "rotating_carrier_image_protocol.md"
CONTROLS = ("triangular_full", "dense_coupling")
CANDIDATES = ("rotating_carrier", "dense_chart_t1", "dense_chart_t4")
MODELS = (CONTROLS[0], *CANDIDATES, CONTROLS[1])
COMPARISONS = tuple((name, "triangular_full") for name in CANDIDATES) + (
    ("dense_chart_t4", "dense_chart_t1"), ("rotating_carrier", "dense_chart_t4"),
) + tuple((name, "dense_coupling") for name in MODELS[:-1])


def build(name, backend, dense_limit=64):
    if name in CONTROLS:
        return frames.build(name, backend)
    if name not in CANDIDATES:
        raise ValueError(f"unknown rotating carrier arm {name}")
    model = frames.build("triangular_full", backend)
    for level in model.layers:
        original = level.mixer.fibre.fibre
        src = original.flow
        limits = {"bands": original.bands, "heads": src.heads, "width": src.width, "bins": src.bins,
                  "inner": src.inner.tolist(), "outer": src.outer.tolist(), "max_deviation": src.max_deviation,
                  "positional": src.positional, "shift": src.shift}
        if name == "rotating_carrier":
            made = OrthogonalChannelTriangularTransport(original.features, dense_limit=dense_limit, **limits)
        else:
            made = DenseContextTriangularTransport(original.features, 4 if name == "dense_chart_t4" else 1, **limits)
        made.load_state_dict(original.state_dict())
        if backend == "fused":
            made.flow.spline_builder = fused_quadratic_spline
        level.mixer.fibre.fibre = made
    return model


def readiness():
    checks = []
    rng = torch.Generator(device=study.DEVICE).manual_seed(85261)
    cpu_rng = torch.Generator(device="cpu").manual_seed(85271)
    torch.manual_seed(85283)
    for arm in CANDIDATES:
        anchor = build(arm, "native", dense_limit=0)
        with torch.no_grad():
            study.sparse.activate(anchor)
        fixture_chart = anchor.layers[2].mixer.fibre.fibre.double()
        state = repeated_frames(2, 8)
        state = torch.cat((state[:1], state), dim=0)
        state = state + 0.13 * torch.randn(state.shape, generator=cpu_rng, dtype=state.dtype)
        target = state + 0.23 * torch.randn(state.shape, generator=cpu_rng, dtype=state.dtype)
        observed = examine(fixture_chart, state, target)
        quantities = ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "logdet_closure", "inverse_jacobian_product_error")
        ambient = {quantity: observed[quantity] for quantity in quantities}
        deriv = {"forward_vjp": directional_check(fixture_chart, state),
                 "inverse_vjp": directional_check(fixture_chart, target, -1)}
        assert max(ambient.values()) < 2e-10
        assert max(gap for audit in deriv.values() for gap in audit.values()) < 3e-6
        expected = anchor.float().cuda()
        tested = build(arm, "fused").cuda()
        tested.load_state_dict(expected.state_dict())
        fixture = torch.randn((4, 49, 16), device=study.DEVICE, generator=rng)
        fixture[1, 2::9] = 0
        fixture[2, ::7] *= 1e4
        probe = torch.randn(fixture.shape, device=study.DEVICE, generator=rng) / study.DIMENSION
        lp = torch.randn(len(fixture), device=study.DEVICE, generator=rng) / study.DIMENSION
        replay = []
        for inverse in (False, True):
            before = signatures(expected, fixture, inverse, probe, lp)
            after = signatures(tested, fixture, inverse, probe, lp)
            gaps = [difference(a, b) for a, b in zip(before, after, strict=True)]
            assert max(gaps[:2]) < 3e-5 and max(gaps[2:]) < 1e-4, (arm, inverse, gaps)
            replay.append({"inverse": inverse, "state": gaps[0], "logdet": gaps[1],
                           "input_vjp": gaps[2], "parameter_vjp": max(gaps[3:])})
        checks.append({"arm": arm, "ambient": ambient, **deriv, "replay": replay})
    return {"selected_pair_backend": "fused", "checks": checks}


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)
    if (OUTPUT / "summary.json").exists() and not (OUTPUT / "rank_diagnostics.json").exists():
        rank_diagnostic(OUTPUT, MODELS[:-1], build)


if __name__ == "__main__":
    main()
