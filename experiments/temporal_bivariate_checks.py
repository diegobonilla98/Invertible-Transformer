import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import solve_triangular
from torch import nn
from torch.func import functional_call, jacrev

from src.architectures.spline_transport import spline_derivatives, spline_knots
from src.baselines.temporal_bivariate import CalibratedTemporalBivariateFlow, FittedTrajectoryWhitening, TemporalBivariateCoupling


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "temporal_bivariate_checks.json"


def initialized(model):
    generator = torch.Generator(device="cpu").manual_seed(410619)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.45 * torch.randn(parameter.shape, dtype=parameter.dtype, generator=generator))
    return model


def calibration_check():
    generator = torch.Generator(device="cpu").manual_seed(4903)
    trajectories = torch.randn((256, 16, 2), dtype=DTYPE, generator=generator)
    trajectories = trajectories.cumsum(dim=-2) / 3 + torch.linspace(-1, 1, 16, dtype=DTYPE)[None, :, None]
    fitted = FittedTrajectoryWhitening.fit(trajectories, shrinkage=.1, ridge=5e-4)
    samples = trajectories.numpy().reshape(256, -1)
    centered = samples - samples.mean(axis=0)
    covariance = centered.T @ centered / len(samples)
    regularized = .9 * covariance + .1 * np.diag(covariance.diagonal()) + 5e-4 * covariance.diagonal().mean() * np.eye(32)
    root = np.linalg.cholesky(regularized)
    point = trajectories[48]
    mapped, ld = fitted.inverse(point)
    expected = solve_triangular(root, centered[48], lower=True)
    assert np.abs(mapped.reshape(-1).numpy() - expected).max() < 1e-13
    j = jacrev(lambda v: fitted.inverse(v.reshape_as(point))[0].flatten())(point.flatten())
    sign, exact_ld = torch.linalg.slogdet(j)
    assert sign == 1 and (ld - exact_ld).abs() < 2e-14
    constant = torch.full((3, 16, 2), 3., dtype=DTYPE)
    rank_deficient = FittedTrajectoryWhitening.fit(constant)
    assert rank_deficient.inverse(constant)[0].eq(0).all()
    return fitted, {"regularized_covariance_error": float(np.abs(fitted.root.numpy() - root).max()),
                    "independent_whitening_error": float(np.abs(mapped.reshape(-1).numpy() - expected).max()),
                    "complete_logdet_error": float((ld - exact_ld).abs()), "all_constant_fit_reconstructible": True}


def reference_scalar(value, controls, bins, bound, direction):
    if abs(float(value)) >= bound:
        return value
    raw_width, raw_height, raw_slope = controls.split((bins, bins, bins - 1), dim=-1)
    x = spline_knots(raw_width, bound)
    y = spline_knots(raw_height, bound)
    slopes = spline_derivatives(raw_slope)

    def evaluate(point):
        i = int(torch.searchsorted(x, point).clamp(1, bins)) - 1
        width, height = x[i + 1] - x[i], y[i + 1] - y[i]
        slope = height / width
        fraction = (point - x[i]) / width
        product = fraction * (1 - fraction)
        numerator = slope * fraction.square() + slopes[i] * product
        denominator = slope + (slopes[i] + slopes[i + 1] - 2 * slope) * product
        return y[i] + height * numerator / denominator

    if direction == 1:
        return evaluate(value)
    low, high = x[0], x[-1]
    for _ in range(60):
        center = (low + high) / 2
        if evaluate(center) > value:
            high = center
        else:
            low = center
    return (low + high) / 2


def independent_active(point, parameters, layer, direction):
    affine = parameters[:6].tanh()
    shift, log_scales = 2 * affine[:2], .8 * affine[2:4]
    shear, angle = .9 * affine[4], math.pi * affine[5]
    rotation = torch.stack((torch.stack((angle.cos(), -angle.sin())), torch.stack((angle.sin(), angle.cos()))))
    lower = torch.diag(log_scales.exp())
    lower[1, 0] = shear * lower[0, 0]
    linear = rotation @ lower
    controls = parameters[6:].unflatten(-1, (-1, layer.spline_size))
    inputs = point if direction == 1 else torch.linalg.solve(linear, point - shift)
    first = reference_scalar(inputs[0], controls[0], layer.bins, layer.bound, direction)
    observed = first if direction == 1 else inputs[0]
    second_controls = controls[1] + (observed / 2).tanh() * controls[2] if layer.within_token else controls[1]
    second = reference_scalar(inputs[1], second_controls, layer.bins, layer.bound, direction)
    coordinates = torch.stack((first, second))
    return linear @ coordinates + shift if direction == 1 else coordinates


def active_check():
    result = {}
    generator = torch.Generator(device="cpu").manual_seed(326651)
    for within in (True, False):
        layer = TemporalBivariateCoupling(within_token=within).double()
        controls = .8 * torch.randn((layer.readout.out_features,), dtype=DTYPE, generator=generator)
        tests = (torch.tensor([.42, -.52], dtype=DTYPE), torch.tensor([-1.01, .62], dtype=DTYPE),
                 torch.tensor([3.5, -3.5], dtype=DTYPE), torch.tensor([12., -7.], dtype=DTYPE))
        maximum = 0.
        for direction in (1, -1):
            for point in tests:
                mapped, _ = layer._active_update(point, controls, direction)
                expected = independent_active(point, controls, layer, direction)
                maximum = max(maximum, float((mapped - expected).abs().max()))
        assert maximum < 3e-14
        result[str(within)] = maximum
    return result


def ambient_check(fitted):
    generator = torch.Generator(device="cpu").manual_seed(6061)
    variants = [
        ("single_parity_0", TemporalBivariateCoupling(parity=0, width=8).double(), 5),
        ("single_parity_1", TemporalBivariateCoupling(parity=1, width=8, kernel="linear").double(), 5),
        ("local_parallel_splines", CalibratedTemporalBivariateFlow(width=8, within_token=False).double(), 6),
        ("calibrated_all_16", CalibratedTemporalBivariateFlow(width=8, calibration=fitted).double(), 16),
    ]
    results = {}
    for label, model, length in variants:
        initialized(model)
        errors = []
        for direction in (1, -1):
            point = .8 * torch.randn((length, 2), dtype=DTYPE, generator=generator)
            apply, reverse = (model, model.inverse) if direction == 1 else (model.inverse, model)
            transformed, ld = apply(point)
            recovered, inverse_ld = reverse(transformed)
            jacobian = jacrev(lambda p: apply(p.reshape_as(point))[0].flatten())(point.flatten())
            inverse_jacobian = jacrev(lambda p: reverse(p.reshape_as(point))[0].flatten())(transformed.flatten())
            sign, exact_ld = torch.linalg.slogdet(jacobian)
            assert sign == 1
            errors.append(torch.stack(((point - recovered).abs().max(), (ld + inverse_ld).abs(),
                                       (ld - exact_ld).abs(),
                                       (inverse_jacobian @ jacobian - torch.eye(point.numel(), dtype=DTYPE)).abs().max())))
        errors = torch.stack(errors).amax(dim=0).detach()
        tolerance = 1e-9 if label == "calibrated_all_16" else 1e-11
        assert errors.max() < tolerance, (label, errors.tolist())
        labels = ("both_reconstruction", "both_logdet_closures", "full_ad_error", "jacobian_product")
        results[label] = {key: float(value) for key, value in zip(labels, errors)}
    return results


class Directed(nn.Module):
    def __init__(self, layer, direction):
        super().__init__()
        self.layer, self.direction = layer, direction

    def forward(self, sample):
        return self.layer(sample) if self.direction == 1 else self.layer.inverse(sample)


def gradient_and_dependency():
    generator = torch.Generator(device="cpu").manual_seed(11219)
    point = torch.randn((8, 2), dtype=DTYPE, generator=generator)
    layer = initialized(TemporalBivariateCoupling().double())
    copy = layer(point)[0]
    assert torch.equal(copy[::2], point[::2])
    jacobian = jacrev(lambda x: layer(x)[0])(point)
    remote = jacobian[1, :, 6, :]
    assert remote.abs().max() > 1e-4
    joint = initialized(CalibratedTemporalBivariateFlow().double())
    moved = joint(point)[0]
    assert ((moved - point).abs().amax(dim=-1) > 1e-3).all()
    unit = torch.randn(layer.readout.bias.shape, dtype=DTYPE, generator=generator)
    unit /= unit.norm()
    base = layer.readout.bias.detach()
    maximums = {}
    for direction in (1, -1):
        wrapper = Directed(layer, direction)

        def observable(alpha):
            mapped, ld = functional_call(wrapper, {"layer.readout.bias": base + alpha * unit}, point)
            return torch.cat((mapped.flatten(), ld.reshape(1)))

        derivative = jacrev(observable)(base.new_zeros(()))
        epsilon = base.new_tensor(1e-5)
        finite = (observable(epsilon) - observable(-epsilon)) / (2 * epsilon)
        error = (derivative - finite).abs().max()
        assert error < 1e-8 and derivative.norm() > .01
        maximums[str(direction)] = float(error.detach())
    return {"readout_parameter_fd_error": maximums, "remote_recipient_jacobian": remote.detach().tolist(),
            "minimum_token_move_two_masks": float((moved - point).abs().amax(dim=-1).min().detach())}


def timing():
    generator = torch.Generator(device="cpu").manual_seed(91214)
    state = torch.randn((32, 16, 2), generator=generator)
    results = {}
    for kernel in ("softmax", "linear"):
        for within in (True, False):
            layer = initialized(CalibratedTemporalBivariateFlow(kernel=kernel, within_token=within))
            for _ in range(8):
                layer(state)
                layer.inverse(state)
            observed = {}
            for label, operation in (("forward", layer), ("inverse", layer.inverse)):
                with torch.no_grad():
                    start = time.perf_counter()
                    for _ in range(80):
                        operation(state)
                    observed[label] = (time.perf_counter() - start) * 1000 / 80
            results[f"{kernel},within_token={within}"] = {"ms_batch32_n16": observed,
                                                         "parameters": sum(p.numel() for p in layer.parameters())}
    return results


def main():
    torch.set_num_threads(1)
    fitted, white = calibration_check()
    result = {"calibration": white, "independent_active_state_errors": active_check(), "ambient": ambient_check(fitted),
              "input_and_parameter_gradients": gradient_and_dependency(), "descriptive_cpu_timing": timing()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
