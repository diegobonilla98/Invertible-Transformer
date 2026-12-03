import json
from pathlib import Path

import torch

from experiments.jena_post_odds_exact_haar import build_spline, stack_calls
from experiments.jena_wind_dependency_decomposition import load_development
from experiments.stage_e_jena_temporal import fixed_noise
from experiments.stage_e_jena_wind import SpectralPreprocessor
from src.architectures.circulant_whitening import CirculantWhitening, PositionWhitening
from src.architectures.scale_mixture_base import IsotropicScaleMixture
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.candidates.haar_energy_calibration import HaarConjugate, inverse_packed_haar, packed_haar
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "haar_post_odds_radial_refit_checks.json"
RESULTS = OUTPUT.parent


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def squared_norm(state):
    return state.square().sum(dim=(-2, -1))


def maximum(first, second):
    return float((first - second).abs().max())


def posterior(state, prior):
    dimension = state.shape[-2] * state.shape[-1]
    score = -0.5 * (dimension * prior.variances.log() + squared_norm(state)[:, None] / prior.variances)
    return (score + prior.log_weights).softmax(dim=-1)


@torch.no_grad()
def refit_comparison():
    windows = load_development()
    training = windows["train"][0]
    validation = windows["validation"][0]
    initial = SpectralPreprocessor(training)
    training = fixed_noise(training, initial, 7783).double()
    validation = fixed_noise(validation, initial, 7783).double()
    position = PositionWhitening(training, floor=0.005)
    training, _ = position(training)
    validation, lp = position(validation)
    lag = CirculantWhitening(training, lag=16, floor=0.005, periodic=True)
    training, _ = lag(training)
    validation, ll = lag(validation)
    correction = initial.logdet + lp + ll
    previous = load(RESULTS / "stage_e_jena_odds_transformer_v1" / "calibration.json")
    haar_record = load(RESULTS / "jena_post_odds_exact_haar.json")
    target = next(row for row in haar_record["arms"] if row["name"] == "haar_odds")
    first = EnergyOddsTree(2, group_size=128).double().set_strengths(tuple(previous["strengths"]))
    second = HaarConjugate(EnergyOddsTree(2, group_size=128).double().set_strengths(tuple(target["strengths"])))
    intermediates = stack_calls(first, training)[0]
    outputs = stack_calls(second, intermediates)[0]
    stages = {"before": training, "after_first_odds": intermediates, "after_both_odds": outputs}
    models = {key: IsotropicScaleMixture.fit(value, components=16, updates=200) for key, value in stages.items()}
    original = models["before"]
    white, first_ld = stack_calls(first, validation)
    encoded, second_ld = stack_calls(second, white)
    dimension = encoded.shape[-2] * encoded.shape[-1]
    frozen_scores = -(original.log_density(encoded) + correction + first_ld + second_ld) / dimension
    reference = encoded.new_tensor(target["window_losses"])
    assert maximum(frozen_scores, reference) < 2e-6
    reports = {}
    for key, result in stages.items():
        prior = models[key]
        refit_scores = -(prior.log_density(encoded) + correction + first_ld + second_ld) / dimension
        norm_error = float(((squared_norm(result) - squared_norm(training)).abs() / squared_norm(training)).max())
        row = {"train_relative_squared_norm_error": norm_error,
               "mixture_weight_max_abs": maximum(prior.log_weights.exp(), original.log_weights.exp()),
               "mixture_variance_max_abs": maximum(prior.variances, original.variances),
               "development_posterior_max_abs": maximum(posterior(encoded, prior), posterior(encoded, original)),
               "development_nll": float(refit_scores.mean()),
               "development_per_window_nll_max_abs": maximum(refit_scores, frozen_scores)}
        assert row["train_relative_squared_norm_error"] < 1e-12 and row["development_per_window_nll_max_abs"] < 1e-11
        reports[key] = row
    return {"training_count": len(training), "development_count": len(validation),
            "existing_frozen_scores_max_abs": maximum(reference, frozen_scores), "refits": reports}


def with_share(left_fraction):
    value = torch.tensor([[1.0, 0.6], [0.8, -0.9], [0.8, -0.5], [0.8, 1.5]], dtype=torch.float64)
    left, right = value.chunk(2, dim=-2)
    left = left * (8 * left_fraction / left.square().sum()).sqrt()
    right = right * (8 * (1 - left_fraction) / right.square().sum()).sqrt()
    return torch.cat((left, right))


def smoothness_comparison():
    rng = torch.Generator().manual_seed(98119)
    state = torch.randn((256, 4, 2), dtype=torch.float64, generator=rng)
    state[:, 0] *= 2
    state[:, 2] *= 0.35
    inner, _ = build_spline(state.numpy(), "parent", False)
    model = HaarConjugate(inner)
    code = with_share(0.37)
    probes = {}
    for label, point in (("zero_group", 0.0), ("outer_lower", inner.root_outer[0]), ("inner_lower", inner.root_inner[0]),
                         ("inner_upper", inner.root_inner[1]), ("outer_upper", inner.root_outer[1])):
        profiles = []
        for step in (1e-3, 1e-4, 1e-5):
            left = inverse_packed_haar(code * (point - step))
            right = inverse_packed_haar(code * (point + step))
            profiles.append(maximum(jacobian(model, left), jacobian(model, right)))
        probes[label] = profiles
    for label, point in (("zero_subtree_collar", inner.share_guard), ("lower_split_boundary", inner.share_cutoff),
                         ("upper_split_boundary", 1 - inner.share_cutoff)):
        profiles = []
        for step in (1e-3, 1e-4, 1e-5):
            left = inverse_packed_haar(with_share(point - step))
            right = inverse_packed_haar(with_share(point + step))
            profiles.append(maximum(jacobian(model, left), jacobian(model, right)))
        probes[label] = profiles
    assert all(row[-1] < max(1e-8, row[0] / 30) for row in probes.values()), probes
    zero_subtree = inverse_packed_haar(with_share(0))
    moved, ld = model(zero_subtree)
    restored, opposite = model.inverse(moved)
    assert (packed_haar(moved)[:2].abs().max() < 1e-14 and torch.isfinite(jacobian(model, zero_subtree)).all())
    assert maximum(restored, zero_subtree) < 1e-12 and (ld + opposite).abs() < 1e-12
    large = torch.full((2, 1), 1e308, dtype=torch.float64)
    factor = 2**-0.5
    safe_average = factor * large[0] + factor * large[1]
    assert torch.isfinite(safe_average).all() and not torch.isfinite(packed_haar(large)).all()
    return {"steps": [1e-3, 1e-4, 1e-5], "one_sided_jacobian_differences": probes,
            "zero_subtree_roundtrip": maximum(restored, zero_subtree), "zero_subtree_logdet_closure": float((ld + opposite).abs()),
            "representable_haar_sum_intermediate_overflow": True, "safe_reassociated_coefficient": float(safe_average[0])}


def main():
    torch.set_num_threads(2)
    report = {"radial_refit": refit_comparison(), "boundary_audit": smoothness_comparison()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
