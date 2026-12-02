import json
import math
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from experiments.jena_wind_dependency_decomposition import (
    THREADS, VALIDATION_JITTER_SEED, VARIANCE_COMPONENTS, fit_circulant_spectrum,
    fit_variance_mixture, fit_whitening, load_development, scaled_likelihood,
    spectral_whiten, square_radius, whiten,
)
from experiments.stage_e_jena_wind import SpectralPreprocessor, jitter
from src.candidates.energy_odds_tree import EnergyOddsTree
from src.evaluators.energy_odds_dilation import transform as numpy_transform
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "energy_odds_tree_checks_v1.json"
NUMPY_RESULT = OUTPUT.with_name("jena_wind_energy_odds_dilation_v1.json")


def maximum_error(a, b):
    return float((a - b).abs().max().detach())


def relative_maximum_error(a, b):
    return float(((a - b).abs() / b.detach().abs().clamp_min(1)).max().detach())


def check_jacobians(model, x, independent, gradients=False):
    encoded, direct = model(x)
    restored, reverse = model.inverse(encoded)
    decoded, inverse = model.inverse(independent)
    recovered, closed = model(decoded)
    first = jacobian(model, x)
    second = jacobian(model.inverse, encoded.detach())
    independent_inverse = jacobian(model.inverse, independent)
    known = [torch.linalg.slogdet(matrix) for matrix in (first, second, independent_inverse)]
    assert all(item.sign == 1 for item in known)
    rows = {"x_roundtrip_relative_max": relative_maximum_error(restored, x),
            "y_roundtrip_relative_max": relative_maximum_error(recovered, independent),
            "logdet_closure_max": max(maximum_error(direct, -reverse), maximum_error(inverse, -closed)),
            "autodiff_logdet_max": max(maximum_error(logdet, item.logabsdet)
                                      for logdet, item in zip((direct, reverse, inverse), known)),
            "inverse_jacobian_product_max": maximum_error(second @ first, torch.eye(x.numel(), dtype=x.dtype))}
    assert max(rows.values()) < 2e-10, rows
    if gradients:
        rows["forward_gradient"] = directional_check(model, x)
        rows["inverse_gradient"] = directional_check(model, independent, -1)
        assert max(*rows["forward_gradient"].values(), *rows["inverse_gradient"].values()) < 2e-7
    return rows


def mathematical_audit():
    rows = {}
    configs = ((2, 4, (0, 1), "adjacent", 0), (4, 4, (0,), "interleaved", 2),
               (6, 8, (0, 2), "adjacent", 1))
    for features, size, depths, layout, heads in configs:
        model = EnergyOddsTree(features, size, depths, layout=layout, heads=heads,
                               width=3, readout_scale=1.5, positional=True, shift=1).double()
        model.set_strengths((1.2, -0.75)[:len(depths)])
        if heads:
            with torch.no_grad():
                model.readout.weight.uniform_(-0.65, 0.65)
        x, y = torch.randn(2, 2 * size + 1, features, dtype=torch.float64)
        rows[f"{features}_{size}_{layout}_{heads}"] = check_jacobians(model, x, y, True)
        values, logdet = model(x.expand(2, 3, *x.shape))
        target, known = model(x)
        assert max(maximum_error(values, target), maximum_error(logdet, known)) < 2e-12
        assert torch.equal(target.roll(-1, dims=-2)[-1], x.roll(-1, dims=-2)[-1])
        assert torch.equal(model(x[:1])[0], x[:1])

    model = EnergyOddsTree(2, 4).double().set_strengths((1.4, -0.9))
    ties = torch.tensor([[1., 0.], [0., 1.], [0., -1.], [-1., 0.]], dtype=torch.float64)
    zeros = torch.tensor([[0., 0.], [0., 0.], [0.4, -0.6], [0., 0.]], dtype=torch.float64)
    rows["equal_subtree_energy_and_zero_branches"] = check_jacobians(model, ties, zeros)
    rows["zero_parent"] = check_jacobians(model, zeros, torch.zeros_like(zeros))
    extreme = torch.tensor([[1e180, -1e180], [1e-190, 2e-190], [0., 0.],
                            [0.4, -0.6], [0.5, 0.2], [-0.3, 0.7], [0., 0.], [0., 0.]], dtype=torch.float64)
    rows["mixed_extreme_or_zero_parent_energy"] = check_jacobians(model, extreme, extreme.roll(1, dims=-2))
    return rows


def numpy_audit():
    model = EnergyOddsTree(2, 8).double().set_strengths((0.94, -1.24, 2.67))
    x, y = torch.randn(2, 5, 8, 2, dtype=torch.float64)
    rows = {}
    for name, state, inverse in (("forward", x, False), ("inverse", y, True)):
        expected, expected_ld, _ = numpy_transform(state.numpy(), (0.94, -1.24, 2.67), inverse=inverse)
        output, logdet = model.inverse(state) if inverse else model(state)
        rows[name] = {"state_error": maximum_error(output, torch.from_numpy(expected)),
                      "logdet_error": maximum_error(logdet, torch.from_numpy(expected_ld))}
        assert max(rows[name].values()) < 2e-12
    return rows


def context_audit():
    model = EnergyOddsTree(2, 4, (0,), heads=2, width=2, readout_scale=2, positional=True).double()
    model.set_strengths((0.9,))
    rng = torch.Generator().manual_seed(7742)
    inputs = torch.randn((12, 2), dtype=torch.float64, generator=rng)
    with torch.no_grad():
        model.project.weight.zero_()
        model.project.bias.zero_()
        model.project.weight[:4, 0] = 0.8
        model.project.weight[4:8, 0] = 1.0
        model.project.weight[8:, 0] = 1.5
        model.project.weight[0, 1] = 0.3
        model.readout.weight.fill_(1.0)
    donor = inputs.clone()
    donor[-4:] *= 2
    initial, _ = model(inputs)
    model_value, _ = model(donor)
    static = EnergyOddsTree(2, 4, (0,)).double().set_strengths((0.9,))
    static_displacement = maximum_error(static(inputs)[0][:4], static(donor)[0][:4])
    contextual_displacement = maximum_error(initial[:4], model_value[:4])
    powers = inputs.unflatten(0, (3, 4)).square().sum(dim=(-2, -1))
    mapped_powers = initial.unflatten(0, (3, 4)).square().sum(dim=(-2, -1))
    remote = jacobian(model, inputs)[:8, -8:]
    perturbed = jacobian(model, donor)[:8, -8:]
    derivative = float(remote.norm().detach())
    derivative_change = float((remote - perturbed).norm().detach())
    assert contextual_displacement > 1e-4 and static_displacement == 0, (contextual_displacement, static_displacement)
    assert min(derivative, derivative_change) > 1e-4 and maximum_error(powers, mapped_powers) < 1e-12, (derivative, derivative_change)
    return {"recipient_distant_donor_change": contextual_displacement, "static_donor_effect": static_displacement,
            "cross_group_jacobian_norm": derivative, "cross_group_derivative_change": derivative_change,
            "group_energy_error": maximum_error(powers, mapped_powers)}


def precision_audit():
    model = EnergyOddsTree(4, 128).set_strengths((2.3, 1.8, 1.1, 0.7, 0.4, 0.16, -0.0007))
    results = {}
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        state = torch.randn((3, 512, 4)).to(dtype)
        encoded, direct = model(state)
        recovered, inverse = model.inverse(encoded)
        relative = relative_maximum_error(recovered, state)
        logdet = maximum_error(direct, -inverse)
        assert relative < 0.06 and logdet < 5
        results[str(dtype)] = {"state_max_scaled_error": relative, "logdet_closure_max": logdet}
    return results


@torch.no_grad()
def jena_reproduction():
    expected = json.loads(NUMPY_RESULT.read_text(encoding="utf-8"))["records"]["spectral_circulant"]["layouts"]["chronological"]
    windows = load_development()
    preprocessor = SpectralPreprocessor(windows["train"][0])
    states = []
    for period in ("train", "validation"):
        generator = torch.Generator().manual_seed(VALIDATION_JITTER_SEED)
        states.append(preprocessor.forward(jitter(windows[period][0], generator)).double().numpy())
    train, validation = states
    dimension = math.prod(validation.shape[1:])
    whitening = fit_whitening(train, "position_channel")
    white_train = whiten(train, whitening).reshape(train.shape)
    white_validation = whiten(validation, whitening).reshape(validation.shape)
    rotation = fit_circulant_spectrum(white_train, 16)
    x = spectral_whiten(white_train, rotation).reshape(len(train), -1)
    y = spectral_whiten(white_validation, rotation)
    weight, variance = fit_variance_mixture(square_radius(x), dimension, VARIANCE_COMPONENTS)
    frozen_logdet = float(preprocessor.logdet) + whitening[2] + rotation[1]
    fitted = EnergyOddsTree(2, 128).double().set_strengths(expected["parameters_by_depth"])
    sample = torch.from_numpy(y)
    encoded, logdet = fitted(sample)
    recovered, inverse = fitted.inverse(encoded)
    nll = scaled_likelihood(square_radius(encoded.numpy().reshape(len(validation), -1)),
                            dimension, weight, variance, frozen_logdet) - logdet.numpy() / dimension
    absolute = float(np.max(np.abs(nll - np.array(expected["window_nll_nats_per_coordinate"]))))
    assert absolute < 1e-12
    return {"development_windows": len(validation), "nll_nats_per_coordinate": float(nll.mean()),
            "numpy_per_window_nll_max_error": absolute, "state_roundtrip_max_abs_error": maximum_error(recovered, sample),
            "logdet_closure_max_abs_error": maximum_error(logdet, -inverse)}


def main():
    torch.manual_seed(82829)
    torch.set_num_threads(THREADS)
    with threadpool_limits(limits=THREADS):
        result = {"autodiff": mathematical_audit(), "numpy": numpy_audit(), "context": context_audit(),
                  "precision": precision_audit(), "development_reproduction": jena_reproduction()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["context"], result["precision"], result["development_reproduction"], flush=True)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
