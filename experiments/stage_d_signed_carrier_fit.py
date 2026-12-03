import torch

from experiments import stage_d_sparse_banded_fit as study
from experiments import stage_d_triangular_banded_fit as frames
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from experiments.sparse_banded_rank_diagnostics import run as rank_diagnostic
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.carrier_triangular_banded import CarrierTriangularBandedTransport


OUTPUT = study.OUTPUT.parent / "stage_d_signed_carrier_fit_v1"
PROTOCOL = study.ROOT / "research" / "signed_carrier_image_protocol.md"
CONTROLS = ("triangular_full", "dense_coupling")
CANDIDATES = ("factor_balanced", "carrier_static", "carrier_adaptive", "carrier_hybrid")
MODELS = (CONTROLS[0], *CANDIDATES, CONTROLS[1])
COMPARISONS = tuple((name, "triangular_full") for name in CANDIDATES) + (
    ("carrier_adaptive", "carrier_static"), ("carrier_hybrid", "carrier_adaptive"),
) + tuple((name, "dense_coupling") for name in MODELS[:-1])


def build(name, backend, dense_limit=64):
    if name in CONTROLS:
        return frames.build(name, backend)
    if name not in CANDIDATES:
        raise ValueError(f"unknown signed-carrier arm {name}")
    model = frames.build("triangular_full", backend)
    for level in model.layers:
        original = level.mixer.fibre.fibre
        src = original.flow
        made = CarrierTriangularBandedTransport(
            original.features, name, dense_limit=dense_limit, bands=original.bands, heads=src.heads, width=src.width,
            bins=src.bins, inner=src.inner.tolist(), outer=src.outer.tolist(), max_deviation=src.max_deviation,
            positional=src.positional, shift=src.shift,
        )
        made.load_state_dict(original.state_dict())
        if backend == "fused":
            made.flow.spline_builder = fused_quadratic_spline
        level.mixer.fibre.fibre = made
    return model


def readiness():
    checks = []
    rng = torch.Generator(device=study.DEVICE).manual_seed(85219)
    torch.manual_seed(85223)
    for arm in CANDIDATES:
        anchor = build(arm, "native", dense_limit=0)
        with torch.no_grad():
            study.sparse.activate(anchor)
        expected = anchor.cuda()
        observed = build(arm, "fused").cuda()
        observed.load_state_dict(expected.state_dict())
        fixture = torch.randn((4, 49, 16), device=study.DEVICE, generator=rng)
        fixture[1, 2::9] = 0
        fixture[2, ::7] *= 1e4
        probe = torch.randn(fixture.shape, device=study.DEVICE, generator=rng) / study.DIMENSION
        lp = torch.randn(len(fixture), device=study.DEVICE, generator=rng) / study.DIMENSION
        for inverse in (False, True):
            before = signatures(expected, fixture, inverse, probe, lp)
            after = signatures(observed, fixture, inverse, probe, lp)
            gaps = [difference(a, b) for a, b in zip(before, after, strict=True)]
            assert max(gaps[:2]) < 3e-5 and max(gaps[2:]) < 1e-4, (arm, inverse, gaps)
            checks.append({"arm": arm, "inverse": inverse, "state": gaps[0], "logdet": gaps[1],
                           "input_vjp": gaps[2], "parameter_vjp": max(gaps[3:])})
    return {"selected_pair_backend": "fused", "native_carrier": "butterfly", "fused_carrier": "short dense matmul",
            "checks": checks}


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)
    result = OUTPUT / "rank_diagnostics.json"
    if (OUTPUT / "summary.json").exists() and not result.exists():
        rank_diagnostic(OUTPUT, MODELS[:-1], build)


if __name__ == "__main__":
    main()
