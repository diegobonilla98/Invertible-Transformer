import torch

from experiments import stage_d_anchor_capacity_fit as pairs
from experiments import stage_d_sparse_banded_fit as study
from experiments.stage_d_banded_pair_polar import RescaledBandChart
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.single_gain_anchor_transport import SingleGainAnchorTransport
from src.candidates.unclipped_quadratic_inverse import unclipped_quadratic_displacement
from src.evaluators.mathematics import directional_check, examine


OUTPUT = study.OUTPUT.parent / "stage_d_anchor_motion_fit_v1"
PROTOCOL = study.ROOT / "research" / "anchor_motion_image_protocol.md"
CONTROLS = ("anchor_full", "dense_coupling")
CANDIDATES = ("single_gain_quadratic", "single_gain_wide")
MODELS = (CONTROLS[0], *CANDIDATES, CONTROLS[1])
COMPARISONS = (("single_gain_wide", "single_gain_quadratic"), ("single_gain_wide", "anchor_full"),
               ("single_gain_wide", "dense_coupling"), ("single_gain_quadratic", "anchor_full"))


def build(name, backend):
    if name in CONTROLS:
        return pairs.build(name, backend)
    if name not in CANDIDATES:
        raise ValueError(f"unknown scalar-motion arm {name}")
    model = pairs.build("anchor_full", backend)
    for block in model.layers:
        old = block.mixer.fibre.fibre
        primitive = SingleGainAnchorTransport(
            old.features, "wide" if name == "single_gain_wide" else "quadratic", bands=old.bands,
            heads=2, width=10, bins=6, radial=old.radial, companion=old.companion,
            positional=old.positional, shift=old.shift,
            spline_builder=fused_quadratic_spline if backend == "fused" else unclipped_quadratic_displacement,
        )
        block.mixer.fibre = RescaledBandChart(primitive, 1)
    return model


def readiness():
    random = torch.Generator(device="cpu").manual_seed(94207)
    checks = {}
    for mode in ("quadratic", "wide"):
        chart = SingleGainAnchorTransport(8, mode, bands=2, heads=2, width=6, positional=True).double()
        with torch.no_grad():
            chart.projection.weight.normal_(0, 0.6, generator=random)
            chart.readout.weight.normal_(0, 0.45, generator=random)
            chart.base_table.normal_(0, 0.3, generator=random)
        source = torch.randn((5, 8), dtype=torch.float64, generator=random)
        target = torch.randn((5, 8), dtype=torch.float64, generator=random)
        checked = examine(chart, source, target)
        quantities = ("inverse_forward_relative", "forward_inverse_independent_relative",
                      "forward_logdet_error", "inverse_logdet_error", "logdet_closure", "inverse_jacobian_product_error")
        artifact = {key: checked[key] for key in quantities}
        derivatives = {"forward_vjp": directional_check(chart, source), "inverse_vjp": directional_check(chart, target, -1)}
        assert max(artifact.values()) < 2e-10
        assert max(gap for audit in derivatives.values() for gap in audit.values()) < 3e-6
        checks[mode] = artifact | derivatives
    return pairs.readiness(build, CANDIDATES) | {"cpu_ambient": checks}


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
