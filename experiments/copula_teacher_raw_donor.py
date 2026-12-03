import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from torch import nn

from experiments.copula_teacher_checks import TRAINING_COUNT, HELD_COUNT, draw, radial_nodes, circle_relative_kl
from src.evaluators.copula_teacher import ORDER, TAU, TRUE_CENTER, apply_teacher, conditional_log_ratio, radial_taper


OUTPUT = Path(__file__).parent / "results" / "copula_teacher_raw_donor.json"
SEEDS = (93289, 93299, 93307)
WIDTH = 16
CAP = 0.70
EPOCHS = 12
BATCH_SIZE = 256
LEARNING_RATE = 0.004


class RawDonorCenter(nn.Module):
    def __init__(self, nonlinear):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, WIDTH), nn.Tanh(), nn.Linear(WIDTH, WIDTH), nn.Tanh(),
                                 nn.Linear(WIDTH, 2)) if nonlinear else nn.Linear(1, 2)

    def forward(self, donor):
        center = self.net(donor[..., None])
        return CAP * center * (1 + center.square().sum(dim=-1, keepdim=True)).rsqrt()


def receiver_features(states):
    real, imaginary = states[..., 1:].unbind(dim=-1)
    power = real.square() + imaginary.square()
    softened = torch.complex(real, imaginary) * (TAU**2 + power).rsqrt()
    factor = softened.pow(ORDER) * radial_taper(power)
    return torch.stack((factor.real, factor.imag), dim=-1)


def score(center, features):
    radius = features.square().sum(dim=-1)
    norm = center.square().sum(dim=-1) * radius
    cross = (center * features).sum(dim=-1)
    return torch.log1p(-norm) - torch.log1p(-2 * cross + norm)


def population_kl(model, donors, radii):
    donor, probability = np.polynomial.hermite.hermgauss(donors)
    donor *= math.sqrt(2)
    probability /= math.sqrt(math.pi)
    radial, radial_weight = radial_nodes(radii)
    with torch.no_grad():
        predicted = model(torch.from_numpy(donor)).numpy()
    estimated = predicted[:, 0] + 1j * predicted[:, 1]
    target = complex(*TRUE_CENTER) * np.exp(2j * math.pi * ndtr(donor))
    divergence = circle_relative_kl(target[:, None] * radial, estimated[:, None] * radial)
    return float((probability[:, None] * radial_weight * divergence).sum())


def run_fit(train, held, seed, nonlinear):
    torch.manual_seed(seed + 50000)
    model = RawDonorCenter(nonlinear)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    training = train.float()
    features = receiver_features(training)
    generator = torch.Generator().manual_seed(seed + 200000)
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 3:
            opt.param_groups[0]["lr"] *= 0.4
        order = torch.randperm(len(training), generator=generator)
        for indices in order.split(BATCH_SIZE):
            opt.zero_grad(set_to_none=True)
            loss = -score(model(training[indices, 0]), features[indices]).mean()
            loss.backward()
            opt.step()
    with torch.no_grad():
        model = model.double().eval()
        held_center = model(held[:, 0])
        fitted = score(held_center, receiver_features(held))
        target = conditional_log_ratio(held)
        gap = target - fitted
        expected = np.asarray(TRUE_CENTER[0] + 1j * TRUE_CENTER[1]) * np.exp(2j * math.pi * ndtr(held[:, 0].numpy()))
        error = torch.linalg.vector_norm(held_center - torch.from_numpy(
            np.stack((expected.real, expected.imag), axis=-1)
        ), dim=-1)
    first, refined = population_kl(model, 64, 48), population_kl(model, 128, 80)
    return {"readout": "raw_donor_mlp" if nonlinear else "raw_donor_affine",
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
            "held_joint_nll_excess_nats": float(gap.mean()),
            "held_joint_nll_excess_se": float(gap.std() / math.sqrt(len(held))),
            "population_joint_nll_excess_quadrature_nats": refined,
            "quadrature_disagreement_nats": abs(refined - first),
            "held_center_rmse": float(error.square().mean().sqrt())}


def trial(seed):
    train, _ = apply_teacher(draw(TRAINING_COUNT, seed))
    held, _ = apply_teacher(draw(HELD_COUNT, seed + 100000))
    truth = conditional_log_ratio(held)
    full, affine = (run_fit(train, held, seed, nonlinear) for nonlinear in (True, False))
    return {"seed": seed, "held_seed": seed + 100000, "context_free_gaussian_excess_nats": float(truth.mean()),
            "context_free_gaussian_excess_se": float(truth.std() / math.sqrt(len(held))),
            "raw_donor_results": [full, affine]}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing raw-donor evidence at {OUTPUT}")
    torch.set_num_threads(2)
    results = []
    for seed in SEEDS:
        results.append(trial(seed))
        print(f"Finished raw-donor fit for {seed}", flush=True)
    data = {"device": "cpu", "scope": "raw Gaussian donor scalar, fixed sixth-harmonic order and radial envelope",
            "width": WIDTH, "epochs": EPOCHS, "batch": BATCH_SIZE, "initial_learning_rate": LEARNING_RATE,
            "optimizer": "Adam", "training_count": TRAINING_COUNT, "held_count": HELD_COUNT, "models": results}
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
