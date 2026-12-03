import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import quad
from scipy.special import roots_laguerre
from torch import nn

from src.evaluators.radial_angle_joint_teacher import AMPLITUDE_CAP, BETA_CAP, DONOR_SOFTENING, MEAN_SHAPE, TARGET_AMPLITUDE, TARGET_BETA, log_ratio, teacher_reference, transport


OUTPUT = Path(__file__).parent / "results" / "radial_angle_joint_teacher_checks.json"
SEEDS = (187301, 187307, 187339)
TRAIN_COUNT = 8192
HELD_COUNT = 16384
EPOCHS = 9
BATCH = 256
MODES = ("mixed", "radial_only", "angular_only", "blind_joint")


class RestrictedDensity(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        if mode != "angular_only":
            self.scale_parameter = nn.Parameter(torch.tensor(0.0))
        else:
            self.descriptor_parameter = nn.Parameter(torch.tensor(0.0))
        if mode != "radial_only":
            self.amplitude_parameter = nn.Parameter(torch.tensor(0.14))
            self.phase_parameter = nn.Parameter(torch.tensor(0.0))

    def readouts(self):
        beta = 0. if self.mode == "angular_only" else BETA_CAP * self.scale_parameter.tanh()
        angle_beta = BETA_CAP * self.descriptor_parameter.tanh() if self.mode == "angular_only" else None
        amplitude = 0. if self.mode == "radial_only" else AMPLITUDE_CAP * self.amplitude_parameter.tanh()
        phase = 0. if self.mode == "radial_only" else self.phase_parameter
        return beta, amplitude, {"angle_beta": angle_beta, "phase": phase, "signed": self.mode != "blind_joint"}

    def forward(self, state):
        beta, amplitude, settings = self.readouts()
        return sum(log_ratio(state, beta, amplitude, **settings))


def draw(count, seed):
    base = torch.randn(count, 4, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return transport(base)[0]


def mean_se(vector):
    return float(vector.mean()), float(vector.std() / math.sqrt(len(vector)))


def fit(train, held, reference, seed, mode):
    model = RestrictedDensity(mode)
    optimizer = torch.optim.Adam(model.parameters(), lr=.025)
    generator = torch.Generator().manual_seed(seed + 50000)
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 3:
            optimizer.param_groups[0]["lr"] *= .2
        for indices in torch.randperm(len(train), generator=generator).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = -model(train[indices]).mean()
            loss.backward()
            optimizer.step()
    model = model.double().eval()
    with torch.no_grad():
        beta, amplitude, settings = model.readouts()
        model_score = model(held)
        excess = mean_se(reference - model_score)
        initial, reverse = transport(held, beta, amplitude, inverse=True, **settings)
        replay, delta = transport(initial, beta, amplitude, **settings)
        gaussian_improvement = reverse + 0.5 * (held.square() - initial.square()).sum(dim=-1)
        partition = settings["angle_beta"]
        return {"excess_nats_se": excess, "beta": float(beta), "descriptor_beta": None if partition is None else float(partition),
                "signed_readout": settings["signed"], "amplitude": float(amplitude), "phase": float(settings["phase"]),
                "parameters": sum(p.numel() for p in model.parameters()),
                "held_state_closure_max": float((replay - held).abs().max()),
                "held_logdet_closure_max": float((reverse + delta).abs().max()),
                "held_inverse_minus_likelihood_max": float((model_score - gaussian_improvement).abs().max())}


def trial(seed):
    train = draw(TRAIN_COUNT, seed).float()
    held = draw(HELD_COUNT, seed + 100000)
    radial, angular = teacher_reference(held)
    fits = {mode: fit(train, held, radial + angular, seed, mode) for mode in MODES}
    for row in fits.values():
        assert max(row[key] for key in ("held_state_closure_max", "held_logdet_closure_max",
                                        "held_inverse_minus_likelihood_max")) < 2e-12
    return {"seed": seed, "held_seed": seed + 100000, "radial_oracle_excess_nats_se": mean_se(angular),
            "angular_oracle_excess_nats_se": mean_se(radial), "gaussian_oracle_excess_nats_se": mean_se(radial + angular),
            "fitted": fits}


def quadrature(order):
    energy, weight = roots_laguerre(order)
    x, w = np.polynomial.legendre.leggauss(order)
    uniform, uniform_weight = (1 + x) / 2, w / 2
    alpha = 1 - MEAN_SHAPE * TARGET_BETA
    slope = alpha + TARGET_BETA / (1 + energy)**2
    radial = -(weight * np.log(slope)).sum()
    donor_effect = 2 * energy / (DONOR_SOFTENING**2 + 2 * energy)
    angular_power = TARGET_AMPLITUDE**2 * donor_effect[:, None] * np.sin(math.pi * uniform)[None, :]**4
    angular = -(weight[:, None] * uniform_weight[None, :] * np.log1p(-angular_power)).sum()
    source = energy / 2
    donor_effect = 2 * source / (DONOR_SOFTENING**2 + 2 * source)
    angular_power = (TARGET_AMPLITUDE**2 * donor_effect[:, None]
                     * np.sin(math.pi * (-np.expm1(-source[None, :])))**4)
    augmented = (1 + angular_power) / (1 - angular_power) / (alpha + TARGET_BETA / (1 + source[None, :])**2)
    gaussian_l2 = (4 * math.pi)**-2
    target_l2 = gaussian_l2 * ((weight[:, None] * weight[None, :]) * augmented).sum()
    target_max = (2 * math.pi)**-2 * (1 + TARGET_AMPLITUDE) / ((1 - TARGET_AMPLITUDE) * (alpha + TARGET_BETA))
    gaussian_max = (2 * math.pi)**-2
    volume_bound = (target_l2 - gaussian_l2)**2 / (2 * (target_max + gaussian_max)**2)
    return {"radius_preserving_kl_nats": float(radial), "radial_only_or_sign_blind_kl_nats": float(angular),
            "standard_gaussian_kl_nats": float(radial + angular), "target_density_l2_squared": float(target_l2),
            "gaussian_density_l2_squared": gaussian_l2, "volume_preserving_kl_lower_nats": float(volume_bound)}


def global_radius_floor():
    alpha = 1 - MEAN_SHAPE * TARGET_BETA

    def mapped(e):
        return e * (alpha + TARGET_BETA / (1 + e))

    def inverse(s):
        b = alpha + TARGET_BETA - s
        d = math.sqrt(b * b + 4 * alpha * s)
        return 2 * s / (b + d) if b >= 0 else (d - b) / (2 * alpha)

    def radial_kl_integrand(s):
        if s == 0:
            return 0.
        source_bound = inverse(s)
        density = quad(lambda e: math.exp(mapped(e) - e - s), 0, source_bound, epsabs=1e-13)[0]
        return density * (math.log(density / s) + s) if density > 0 else 0.

    coarse = quad(radial_kl_integrand, 0, 60, epsabs=1e-11)[0]
    fine = quad(radial_kl_integrand, 0, 90, epsabs=1e-12)[0]
    coefficient = .5 * quad(lambda e: math.exp(-e - mapped(e)), 0, np.inf, epsabs=1e-12)[0]
    return {"preserved_total_energy_kl_nats": float(fine), "quadrature_disagreement": abs(coarse - fine),
            "bounded_laplace_certificate_nats": 2 * (coefficient - .25)**2}


def calibration():
    count = 223
    theta = 2 * math.pi * torch.arange(count, dtype=torch.float64) / count
    quantiles = (torch.arange(count, dtype=torch.float64) + .5) / count
    e = -torch.log1p(-quantiles)
    alpha = 1 - MEAN_SHAPE * TARGET_BETA
    radius = (2 * e * (alpha + TARGET_BETA / (1 + e))).sqrt()
    target_theta = torch.stack((theta.cos(), theta.sin()), dim=-1)
    receivers = radius[:, None, None] * target_theta[None]
    donor = torch.tensor([.81, -.44], dtype=theta.dtype).expand_as(receivers)
    full_grid = torch.cat((donor, receivers), dim=-1)
    ratios = teacher_reference(full_grid)[1].exp()
    normalization = float((ratios.mean(dim=-1) - 1).abs().max())
    pooled_phase = float((ratios.mean(dim=0) - 1).abs().max())
    donor_ring = target_theta[:, None] * torch.linalg.vector_norm(donor[0, 0])
    fixed_receiver = receivers[44, :].unsqueeze(0).expand(count, -1, -1)
    other_grid = torch.cat((donor_ring.expand_as(fixed_receiver), fixed_receiver), dim=-1)
    blind_phase = float((teacher_reference(other_grid)[1].exp().mean(dim=0) - 1).abs().max())
    assert max(normalization, pooled_phase, blind_phase) < 2e-12
    return {"angular_conditional_norm_error": normalization, "angular_marginal_given_donor_error": pooled_phase,
            "angular_marginal_given_both_radii_error": blind_phase}


def dense_audit():
    random = torch.Generator().manual_seed(76713)
    tests = torch.randn(20, 4, generator=random, dtype=torch.float64)
    limits = torch.tensor([[0, 0, 0, 0], [1., -1., 0, 0], [0, 0, 1., -1.], [1., -2., 1e-12, 1e-12],
                           [1e-11, -1e-11, 1., -1.], [2., 1., 40., -.2]], dtype=tests.dtype)
    tests = torch.cat((tests, limits))
    deviations = []
    for state in tests:
        for inverse in (False, True):
            mapped, det = transport(state, inverse=inverse)
            closed, reverse = transport(mapped, inverse=not inverse)
            j1 = torch.func.jacfwd(lambda value: transport(value, inverse=inverse)[0])(state)
            j2 = torch.func.jacfwd(lambda value: transport(value, inverse=not inverse)[0])(mapped)
            sign, determinant = torch.linalg.slogdet(j1)
            assert sign == 1
            sample = state if inverse else mapped
            score = sum(teacher_reference(sample))
            transport_score = (det + 0.5 * (state.square() - mapped.square()).sum()) if inverse else (
                -det + 0.5 * (mapped.square() - state.square()).sum())
            deviations.append([float((closed - state).abs().max()), float((reverse + det).abs()),
                               float((determinant - det).abs()), float((j2 @ j1 - torch.eye(4)).abs().max()),
                               float((score - transport_score).abs())])
    maxima = np.max(deviations, axis=0)
    assert max(maxima) < 3e-12
    return dict(zip(("max_state_closure", "max_logdet_closure", "max_full_logdet_error", "max_inverse_jacobian_error",
                     "max_independent_density_error"), maxima.tolist()))


def run():
    torch.set_num_threads(2)
    first, refined = quadrature(96), quadrature(192)
    result = {"device": "cpu", "dtype_audit": "float64", "dtype_training": "float32", "training": TRAIN_COUNT,
              "held": HELD_COUNT, "epochs": EPOCHS, "batch": BATCH, "analytic_floors": refined,
              "floor_refinement_abs_change": {key: abs(value - first[key]) for key, value in refined.items()},
              "global_radius_floor": global_radius_floor(), "calibration": calibration(), "dense_audit": dense_audit(),
              "fits": []}
    for seed in SEEDS:
        result["fits"].append(trial(seed))
        print(f"Finished radius-angle teacher seed {seed}", flush=True)
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(encoded):
            raise AssertionError(f"radius-angle replay disagrees with {OUTPUT}")
        print("Radius-angle study exactly matches the archive.")
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
