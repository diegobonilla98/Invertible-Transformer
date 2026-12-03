import json

import torch

from experiments.benchmark_fused_knots import use_fused_knots
from experiments.stage_d_banded_pair_polar import CONFIG as PREVIOUS
from experiments.stage_d_banded_pair_polar import RescaledBandChart
from experiments.stage_d_feature_backend import use_fused_feature_evaluator
from experiments.stage_d_grouped_fibre import LatticeGroupedFibre
from src.architectures.fit import SequenceFlow
from src.architectures.fused_feature_rqs import fused_feature_rqs
from src.architectures.positional_spline import PositionalSplineFeatureTransport
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport


SCHEDULES = {
    "uniform_bands_width": ((2, 10), (2, 10), (2, 10), (2, 10)),
    "sparse_bands_early": ((1, 10), (4, 10), (2, 10), (1, 10)),
    "sparse_bands_late": ((1, 10), (1, 10), (2, 10), (4, 10)),
    "sparse_width_control": ((2, 5), (2, 25), (2, 5), (2, 5)),
    "sparse_bands_and_width": ((2, 5), (4, 20), (2, 5), (2, 5)),
}
ARCHITECTURE_KEYS = ("patch_size", "depth", "bins", "bound", "reference_tokens", "pair_inner", "pair_outer",
                     "pair_positional", "pair_lattice_size", "pair_bins", "pair_max_deviation")
CONFIG = {
    **{key: PREVIOUS[key] for key in ARCHITECTURE_KEYS},
    "heads": 2,
    "models": tuple(SCHEDULES),
    "schedule_order": "forward latent-to-observation layer order",
    "schedule_entries": "feature band count, then projection width per head",
    "band_guard_rescale": "square-root band count conjugation in both directions",
    "feature_backend": "fused knots and fused feature RQS on CUDA with CPU fallbacks",
    "pair_backend": "native quadratic displacement",
}
COMPARISONS = {
    "bands_only": {
        "reference": "uniform_bands_width",
        "alternatives": ("sparse_bands_early", "sparse_bands_late"),
        "held_constant": "total and feature parameters, width per layer, sum of band counts, and depth",
        "change": "redistribute bands across depth while holding all head widths at ten",
    },
    "width_only": {
        "reference": "uniform_bands_width",
        "alternatives": ("sparse_width_control",),
        "held_constant": "total and feature parameters, band count per layer, sum of head widths, and depth",
        "change": "redistribute head width across depth while holding band count at two",
    },
    "matched_high_layer": {
        "reference": "sparse_width_control",
        "alternatives": ("sparse_bands_and_width",),
        "held_constant": "parameter count at every depth, feature shell, and other three mixers",
        "change": "trade head width 25 for width 20 and increase from two to four chart bands in layer 1",
    },
    "placement": {
        "reference": "sparse_bands_early",
        "alternatives": ("sparse_bands_late",),
        "held_constant": "multiset of layers, exact parameter count, and transposed lattice orientation of the highest-band layer",
        "change": "exchange high and low band charts between forward positions 1 and 3, which also changes pairing shift",
    },
}
CONFOUNDS = (
    "Band count controls the number of scalar charts. Effective contextual rank depends on learned weights and is capped by the number of token pairs.",
    "Square-root guard rescaling preserves a norm convention. Smaller bands can still change correlation, guard occupancy, and chart activity.",
    "Complete feature fusion is shared here. The archived banded study used knots-only feature fusion, so historic wall times cannot isolate schedule effects.",
    "Equal trainable parameter counts need not give equal pair-spline work, attention work, activation memory, or optimizer time.",
)


def build_model(name):
    schedule = SCHEDULES[name]
    features = CONFIG["patch_size"] ** 2
    stages = iter(enumerate(schedule))

    def mixer_factory():
        level, (bands, width) = next(stages)
        with torch.random.fork_rng(devices=[]):
            polar = BandedPairPolarTransport(
                features, bands=bands, heads=CONFIG["heads"], width=width, bins=CONFIG["pair_bins"],
                inner=CONFIG["pair_inner"], outer=CONFIG["pair_outer"],
                max_deviation=CONFIG["pair_max_deviation"], positional=CONFIG["pair_positional"], shift=level // 2,
            )
        return LatticeGroupedFibre(RescaledBandChart(polar, bands), CONFIG["pair_lattice_size"],
                                   transpose_lattice=level % 2 == 1)

    def feature_factory(width):
        return PositionalSplineFeatureTransport(width, bins=CONFIG["bins"], bound=CONFIG["bound"],
                                                reference_tokens=CONFIG["reference_tokens"])

    model = SequenceFlow(features, mixer_factory, CONFIG["depth"], feature_factory=feature_factory)
    return use_fused_feature_evaluator(use_fused_knots(model))


def mixer_parameters(bands, width):
    features = CONFIG["patch_size"] ** 2
    signature = 2 * features + bands + 4 * int(CONFIG["pair_positional"])
    outputs = 3 * bands * (CONFIG["pair_bins"] - 1)
    return CONFIG["heads"] * width * (3 * (signature + 1) + outputs) + outputs


def activate(model):
    for level, layer in enumerate(model.layers):
        generator = torch.Generator(device="cpu").manual_seed(68391 + level)
        feature = layer.features
        primitive = layer.mixer.fibre.fibre.flow
        feature.raw.normal_(0, 0.02, generator=generator)
        feature.position_affine.normal_(0, 0.01, generator=generator)
        feature.spline.log_heights.normal_(0, 0.06, generator=generator)
        primitive.base_table.normal_(0, 0.15, generator=generator)
        primitive.readout.weight.normal_(0, 0.16, generator=generator)


def measure_pair_activity(model, state):
    activity = []
    for layer in model.layers:
        conditioned, _ = layer.features(state)
        lattice = layer.mixer
        chart = lattice.fibre
        guard, active = chart.fibre.pair_guards(lattice._chart(conditioned) * chart.factor)
        state, increment = lattice(conditioned)
        movement = float((state - conditioned).abs().max())
        assert movement > 1e-4 and float(guard.max()) > 0
        activity.append({"max_pair_state_change": movement, "max_pair_logdet": float(increment.abs().max()),
                         "nonzero_guard_fraction": float((guard > 0).double().mean()),
                         "inner_chart_coordinate_fraction": float(active.double().mean())})
    return activity


@torch.no_grad()
def dry_run():
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(65371)
    generator = torch.Generator(device="cpu").manual_seed(68947)
    shape = (2, CONFIG["reference_tokens"], CONFIG["patch_size"] ** 2)
    input_x = torch.randn(shape, dtype=torch.float64, generator=generator)
    input_y = torch.randn(shape, dtype=torch.float64, generator=generator)
    rows = {}
    for name, schedule in SCHEDULES.items():
        model = build_model(name).double().eval()
        assert len(model.layers) == CONFIG["depth"] == len(schedule)
        assert all(layer.features.spline.evaluator is fused_feature_rqs for layer in model.layers)
        actual_parameters = [sum(parameter.numel() for parameter in layer.mixer.parameters()) for layer in model.layers]
        assert actual_parameters == [mixer_parameters(*entry) for entry in schedule]
        total = sum(parameter.numel() for parameter in model.parameters())
        assert total == 15_144
        activate(model)
        activity = measure_pair_activity(model, input_x)
        checks = {}
        for dtype, tolerance in ((torch.float64, 1e-10), (torch.float32, 2e-4)):
            model = model.to(dtype=dtype)
            source, target = input_x.to(dtype=dtype), input_y.to(dtype=dtype)
            y, first = model(source)
            closed_x, second = model.inverse(y)
            z, third = model.inverse(target)
            closed_y, fourth = model(z)
            state_error = max(float((closed_x - source).abs().max()), float((closed_y - target).abs().max()))
            logdet_error = max(float((first + second).abs().max()), float((third + fourth).abs().max()))
            assert state_error < tolerance and logdet_error < tolerance, (name, dtype, state_error, logdet_error)
            assert float((y - source).abs().max()) > 1e-3 and float(first.abs().max()) > 1e-3
            checks[str(dtype)] = {"state_error_max": state_error, "logdet_closure_max": logdet_error}
        rows[name] = {
            "mixer_parameters_by_depth": actual_parameters,
            "feature_parameters": total - sum(actual_parameters),
            "parameters": total,
            "scalar_charts_per_pair_summed_over_depth": 3 * sum(bands for bands, _ in schedule),
            "invented_input_pair_activity": activity,
            "cpu_checks": checks,
        }
    assert rows["sparse_width_control"]["mixer_parameters_by_depth"] == rows["sparse_bands_and_width"]["mixer_parameters_by_depth"]
    return {"architecture": CONFIG, "schedules": SCHEDULES, "comparisons": COMPARISONS, "confounds": CONFOUNDS, "results": rows}


if __name__ == "__main__":
    print(json.dumps(dry_run(), indent=2, allow_nan=False))
