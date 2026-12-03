import json

import torch

from experiments import stage_d_sparse_banded_fit as study
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.triangular_banded_pair import TriangularBandedPairTransport


OUTPUT = study.OUTPUT.parent / "stage_d_triangular_banded_fit_v1"
PROTOCOL = study.ROOT / "research" / "triangular_image_protocol.md"
MODELS = ("symmetric_full", "triangular_full", "triangular_centered", "dense_coupling")
COMPARISONS = (("triangular_full", "symmetric_full"), ("triangular_centered", "triangular_full"),
               ("triangular_centered", "symmetric_full"), ("triangular_full", "dense_coupling"),
               ("triangular_centered", "dense_coupling"))


def build(name, backend):
    if name not in MODELS:
        raise ValueError(f"unknown frame variant {name}")
    model = study.build("dense_coupling" if name == "dense_coupling" else "sparse_bands_early", backend)
    if name.startswith("triangular"):
        for layer in model.layers:
            original = layer.mixer.fibre.fibre
            src = original.flow
            made = TriangularBandedPairTransport(original.features, centered=name == "triangular_centered",
                                                 bands=original.bands, heads=src.heads, width=src.width,
                                                 bins=src.bins, inner=src.inner.tolist(), outer=src.outer.tolist(),
                                                 max_deviation=src.max_deviation, positional=src.positional, shift=src.shift)
            made.load_state_dict(original.state_dict())
            if backend == "fused":
                made.flow.spline_builder = fused_quadratic_spline
            layer.mixer.fibre.fibre = made
    return model


def readiness():
    prior = json.loads((study.OUTPUT / "backend_parity.json").read_text(encoding="utf-8"))
    checks = []
    rng = torch.Generator(device=study.DEVICE).manual_seed(85063)
    torch.manual_seed(85069)
    for arm in ("triangular_full", "triangular_centered"):
        native = build(arm, "native")
        with torch.no_grad():
            study.sparse.activate(native)
        expected = native.cuda()
        observed = build(arm, "fused").cuda()
        observed.load_state_dict(expected.state_dict())
        fixture = torch.randn((4, 49, 16), device=study.DEVICE, generator=rng)
        fixture[1, 2::9] = 0
        fixture[2, ::7] *= 1e4
        probe = torch.randn_like(fixture) / study.DIMENSION
        lp = torch.randn(len(fixture), device=study.DEVICE, generator=rng) / study.DIMENSION
        for inverse in (False, True):
            before = signatures(expected, fixture, inverse, probe, lp)
            after = signatures(observed, fixture, inverse, probe, lp)
            gaps = [difference(a, b) for a, b in zip(before, after, strict=True)]
            assert max(gaps[:2]) < 3e-5 and max(gaps[2:]) < 1e-4, (arm, inverse, gaps)
            checks.append({"arm": arm, "inverse": inverse, "state": gaps[0], "logdet": gaps[1],
                           "input_vjp": gaps[2], "parameter_vjp": max(gaps[3:])})
    assert prior["selected_pair_backend"] == "fused"
    return {"selected_pair_backend": "fused", "checks": checks}


def main():
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
