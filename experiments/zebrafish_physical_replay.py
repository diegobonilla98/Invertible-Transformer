import math

import numpy as np
import torch
from torch import nn


CPU_BATCH = 113


class CholeskyReplay:
    def __init__(self, mean, cholesky):
        mean = torch.as_tensor(mean, dtype=torch.float64, device="cpu").reshape(-1)
        cholesky = torch.as_tensor(cholesky, dtype=torch.float64, device="cpu")
        if cholesky.shape != (mean.numel(), mean.numel()) or not torch.equal(cholesky, torch.tril(cholesky)):
            raise ValueError("the independent velocity chart requires a lower-triangular Cholesky factor")
        if not (torch.isfinite(mean).all() and torch.isfinite(cholesky).all() and (cholesky.diagonal() > 0).all()):
            raise ValueError("the physical velocity chart is nonfinite or singular")
        self.mean = mean
        self.factor = cholesky
        self.logdet = -cholesky.diagonal().log().sum()

    def forward(self, physical):
        center = physical.flatten(-2) - self.mean
        standard = torch.linalg.solve_triangular(self.factor, center[..., None], upper=False).squeeze(-1)
        return standard.reshape(physical.shape), self.logdet.expand(physical.shape[:-2])

    def inverse(self, standardized):
        physical = standardized.flatten(-2) @ self.factor.mT + self.mean
        return physical.reshape(standardized.shape), -self.logdet.expand(standardized.shape[:-2])


class RawVelocityReplay(nn.Module):
    def __init__(self, chart, common, correction, scale, before, common_inverse=False):
        super().__init__()
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("physical conjugacy requires a finite positive scale")
        self.chart = chart
        self.common = common
        self.correction = correction
        self.scale = scale
        self.before = before
        self.common_inverse = common_inverse

    def forward(self, observed):
        correction_ld = observed.new_zeros(observed.shape[:-2])
        if self.correction is not None and self.before:
            observed, correction_ld = self.correction(observed / self.scale)
            observed = observed * self.scale
        state, chart_ld = self.chart.forward(observed)
        if self.correction is not None and not self.before:
            state, correction_ld = self.correction(state)
        ordered = self.common.inverse if self.common_inverse else self.common
        latent, common_ld = ordered(state)
        return latent, chart_ld + common_ld + correction_ld

    def inverse(self, latent):
        ordered = self.common if self.common_inverse else self.common.inverse
        state, common_ld = ordered(latent)
        correction_ld = state.new_zeros(state.shape[:-2])
        if self.correction is not None and not self.before:
            state, correction_ld = self.correction.inverse(state)
        observed, chart_ld = self.chart.inverse(state)
        if self.correction is not None and self.before:
            observed, correction_ld = self.correction.inverse(observed / self.scale)
            observed = observed * self.scale
        return observed, chart_ld + common_ld + correction_ld


def _base_parameters(mixture):
    weights = mixture["log_weights"].to(dtype=torch.float64, device="cpu")
    variance = mixture["variances"].to(dtype=torch.float64, device="cpu")
    if weights.ndim != 1 or variance.shape != weights.shape or weights.numel() == 0:
        raise ValueError("the frozen velocity base is expected to be an isotropic scalar-mixture distribution")
    if not (torch.isfinite(weights).all() and torch.isfinite(variance).all() and (variance > 0).all()):
        raise ValueError("the frozen distribution has invalid weights or variances")
    log_mass = float(weights.logsumexp(dim=0).abs())
    if log_mass >= 2e-6:
        raise ValueError("frozen weights do not sum to one")
    return weights, variance


def physical_losses(model, raw_velocity, mixture):
    log_weights, variance = _base_parameters(mixture)
    window_vectors = raw_velocity.shape[-2]
    dimension = window_vectors * raw_velocity.shape[-1]
    logs = []
    for data in raw_velocity.split(CPU_BATCH):
        latent, increment = model(data)
        energy = latent.square().sum(dim=(-2, -1))
        normalizer = dimension * (math.log(2 * math.pi) + variance.log())
        density = torch.logsumexp(log_weights - 0.5 * (normalizer + energy[..., None] / variance), dim=-1)
        logs.append(-(density + increment) / window_vectors)
    loss = torch.cat(logs).detach().numpy()
    if not np.isfinite(loss).all():
        raise FloatingPointError("an independently evaluated raw velocity score is nonfinite")
    return loss


def _maximum(value):
    return float(value.abs().amax())


def compare_directions(replay, production, physical, mixture):
    weights, variance = _base_parameters(mixture)
    rng = torch.Generator(device="cpu").manual_seed(751263)
    groups = torch.multinomial(weights.exp(), len(physical), replacement=True, generator=rng)
    draw = torch.randn(physical.shape, dtype=torch.float64, generator=rng) * variance[groups].sqrt()[:, None, None]
    outputs = {}
    for name, model in (("independent", replay), ("production", production)):
        base, score_ld = model(physical)
        x, sample_ld = model.inverse(base)
        generated, gen_ld = model.inverse(draw)
        recovered, gen_score_ld = model(generated)
        closure = {"data_state_m_s": _maximum(x - physical), "latent_state": _maximum(recovered - draw),
                   "data_logdet": _maximum(score_ld + sample_ld), "latent_logdet": _maximum(gen_ld + gen_score_ld)}
        outputs[name] = ((base, score_ld, generated, gen_ld), closure)
    expected, ref = outputs["independent"]
    actual, prod = outputs["production"]
    keys = ("score_latent", "score_logdet", "sample_velocity_m_s", "sample_logdet")
    parity = {key: _maximum(left - right) for key, left, right in zip(keys, expected, actual, strict=True)}
    if max(*ref.values(), *prod.values(), *parity.values()) >= 5e-8:
        raise FloatingPointError((ref, prod, parity))
    return {"scoring_and_sampling_parity": parity, "independent_closure": ref, "production_closure": prod}


class _AffineFixture(nn.Module):
    def __init__(self, log_scale, bias):
        super().__init__()
        self.register_buffer("log_scale", torch.tensor(log_scale, dtype=torch.float64))
        self.register_buffer("bias", torch.tensor(bias, dtype=torch.float64))

    def forward(self, state):
        ld = state.shape[-2] * self.log_scale.sum()
        return state * self.log_scale.exp() + self.bias, ld.expand(state.shape[:-2])

    def inverse(self, state):
        ld = -state.shape[-2] * self.log_scale.sum()
        return (state - self.bias) * (-self.log_scale).exp(), ld.expand(state.shape[:-2])


def synthetic_fixture():
    factor = torch.tensor([[2., 0, 0, 0], [1., 3., 0, 0], [-.3, .7, 4., 0], [-.2, 1.2, -.4, 5.]], dtype=torch.float64)
    mean = torch.tensor([.1, -.4, .5, -.11], dtype=torch.float64)
    chart = CholeskyReplay(mean, factor)
    correction = _AffineFixture([.7, -.1], [.2, -.55])
    common = _AffineFixture([.2, .4], [.18, .07])
    data = torch.tensor([[[.3, -.9], [.3, .2]], [[.7, -.6], [.1, -.24]]], dtype=torch.float64)
    mixture = {"log_weights": torch.zeros(1, dtype=torch.float64), "variances": torch.ones(1, dtype=torch.float64)}
    matrix = torch.linalg.inv(factor)
    expected_chart_ld = torch.linalg.slogdet(matrix).logabsdet
    scale = 2.75
    output = {}
    for before in (True, False):
        model = RawVelocityReplay(chart, common, correction, scale, before)
        x = data
        if before:
            x = x * correction.log_scale.exp() + scale * correction.bias
        x = ((x.flatten(-2) - mean) @ matrix.mT).reshape(x.shape)
        if not before:
            x = x * correction.log_scale.exp() + correction.bias
        expected = x * common.log_scale.exp() + common.bias
        trained_logdet = expected_chart_ld + 2 * (correction.log_scale.sum() + common.log_scale.sum())
        actual, ld = model(data)
        decoded, inverse_ld = model.inverse(actual)
        nll = physical_losses(model, data, mixture)
        analytical = .25 * expected.square().sum(dim=(-2, -1)) + math.log(2 * math.pi) - .5 * trained_logdet
        torch.testing.assert_close(actual, expected, rtol=2e-15, atol=2e-15)
        torch.testing.assert_close(decoded, data, rtol=2e-15, atol=2e-15)
        torch.testing.assert_close(ld, trained_logdet.expand(ld.shape), rtol=2e-15, atol=2e-15)
        torch.testing.assert_close(ld + inverse_ld, torch.zeros_like(ld), rtol=2e-15, atol=2e-15)
        np.testing.assert_allclose(nll, analytical.detach().numpy(), rtol=2e-15, atol=2e-15)
        output["pre" if before else "post"] = {"full_logdet": float(trained_logdet),
                                              "nats_per_two_coordinate_velocity": nll.tolist()}
    return output


if __name__ == "__main__":
    print(synthetic_fixture(), flush=True)
