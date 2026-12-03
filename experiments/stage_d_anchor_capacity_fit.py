import torch

from experiments import stage_d_rotating_carrier_fit as previous
from experiments import stage_d_sparse_banded_fit as study
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from experiments.stage_d_banded_pair_polar import RescaledBandChart
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.orthogonal_anchor_transport import OrthogonalAnchorTransport
from src.candidates.orthogonal_triangular_banded import DenseContextTriangularTransport


OUTPUT = study.OUTPUT.parent / "stage_d_anchor_capacity_fit_v1"
PROTOCOL = study.ROOT / "research" / "anchor_capacity_image_protocol.md"
CONTROLS = ("dense_chart_t1", "dense_coupling")
CANDIDATES = ("gram_four_band", "anchor_three_masked", "anchor_three_matched", "anchor_full")
MODELS = (CONTROLS[0], *CANDIDATES, CONTROLS[1])
COMPARISONS = tuple((name, "dense_chart_t1") for name in CANDIDATES) + (
    ("anchor_full", "anchor_three_masked"), ("anchor_full", "anchor_three_matched"),
    ("anchor_full", "gram_four_band"), ("anchor_full", "dense_coupling"),
)


def build(name, backend):
    if name in CONTROLS:
        return previous.build(name, backend)
    if name not in CANDIDATES:
        raise ValueError(f"unknown anchor capacity arm {name}")
    model = previous.build("dense_chart_t1", backend)
    for block in model.layers:
        old = block.mixer.fibre.fibre
        if name == "gram_four_band":
            primitive = DenseContextTriangularTransport(
                old.features, 1, bands=4, heads=2, width=8, bins=old.flow.bins,
                inner=old.flow.inner.tolist(), outer=old.flow.outer.tolist(), max_deviation=old.flow.max_deviation,
                positional=old.flow.positional, shift=old.flow.shift,
            )
            if backend == "fused":
                primitive.flow.spline_builder = fused_quadratic_spline
            scale_bands = 4
        else:
            compact = name == "anchor_three_matched"
            arguments = {"spline_builder": fused_quadratic_spline} if backend == "fused" else {}
            primitive = OrthogonalAnchorTransport(
                old.features, bands=4, heads=2, width=8 if compact else 6, bins=old.flow.bins,
                positional=old.flow.positional, shift=old.flow.shift, companion_coordinates=4 if name == "anchor_full" else 2,
                compact_tables=compact, **arguments,
            )
            scale_bands = 1
        block.mixer.fibre = RescaledBandChart(primitive, scale_bands)
    return model


def activate(model):
    with torch.no_grad():
        for depth, block in enumerate(model.layers):
            generator = torch.Generator(device="cpu").manual_seed(94127 + depth)
            part = block.mixer.fibre.fibre
            controller = part.flow if hasattr(part, "flow") else part
            controller.projection.weight.normal_(0, 0.6, generator=generator)
            controller.readout.weight.normal_(0, 0.35, generator=generator)
            controller.base_table.normal_(0, 0.2, generator=generator)


def readiness(factory=build, arms=CANDIDATES):
    torch.manual_seed(94109)
    rng = torch.Generator(device=study.DEVICE).manual_seed(94119)
    results = []
    for arm in arms:
        initial = factory(arm, "native")
        activate(initial)
        reference = initial.cuda()
        tested = factory(arm, "fused").cuda()
        tested.load_state_dict(reference.state_dict())
        state = torch.randn((4, 49, 16), device=study.DEVICE, generator=rng)
        state[1, 0::7] = 0
        state[2, ::5] *= 20
        state[3, 1:9:2] = state[3, :8:2]
        probe = torch.randn(state.shape, device=study.DEVICE, generator=rng) / study.DIMENSION
        density_probe = torch.randn(len(state), device=study.DEVICE, generator=rng) / study.DIMENSION
        for inverse in (False, True):
            before = signatures(reference, state, inverse, probe, density_probe)
            after = signatures(tested, state, inverse, probe, density_probe)
            gaps = [difference(a, b) for a, b in zip(before, after, strict=True)]
            assert max(gaps[:2]) < 3e-5 and max(gaps[2:]) < 1e-4, (arm, inverse, gaps)
            results.append({"arm": arm, "inverse": inverse, "state": gaps[0], "logdet": gaps[1],
                            "input_vjp": gaps[2], "parameter_vjp": max(gaps[3:])})
    return {"selected_pair_backend": "fused", "checks": results}


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
