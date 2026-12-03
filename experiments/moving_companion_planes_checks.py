import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.mixed_harmonic_teacher_checks import CAP, RawDonorCenter, draw, model_log_ratio
from experiments.mixed_plane_recovery_checks import radial_strength
from src.evaluators.mixed_harmonic_teacher import angular_features
from src.evaluators.mixed_plane_recovery import QUARTIC_MULTIPLICITY, exact_quartic, plane_error
from src.evaluators.moving_companion_planes import angle_frame, apply_teacher, conjugate, givens, teacher_angles, teacher_center, teacher_log_ratio


OUTPUT = Path(__file__).parent / "results" / "moving_companion_planes_checks.json"
SEEDS = (176089, 176107, 176117)
TRAIN_COUNT = 16384
VALIDATION_COUNT = 4096
HELD_COUNT = 16384
EPOCHS = 15
BATCH = 384
ARMS = ("static", "moving", "known_moving")
RESTARTS = {"static": 3, "moving": 2, "known_moving": 1}
DONOR_STRESS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)


class ChartReadout(nn.Module):
    def __init__(self, mode, start):
        super().__init__()
        self.mode = mode
        self.center = RawDonorCenter("mixed")
        if mode == "static":
            self.base = nn.Parameter(0.35 * torch.randn(6) if start else torch.zeros(6))
        elif mode == "moving":
            self.base = nn.Parameter(0.20 * torch.randn(6) if start else torch.zeros(6))
            self.weights = nn.Parameter(torch.zeros(2, 6))

    def angles(self, donor):
        if self.mode == "known_moving":
            return teacher_angles(donor)
        if self.mode == "static":
            return self.base.expand(donor.shape + (6,))
        descriptor = torch.stack((donor.tanh(), (2 * donor).tanh()), dim=-1)
        return self.base + descriptor @ self.weights

    def readouts(self, donor):
        return self.center(donor), self.angles(donor)

    def forward(self, state):
        center, angles = self.readouts(state[..., 0])
        canonical = torch.cat((state[..., :1], givens(state[..., 1:], angles)), dim=-1)
        features = torch.view_as_real(angular_features(canonical, "mixed"))
        return model_log_ratio(center, features)


def mean_se(vector):
    return float(vector.mean()), float(vector.std() / math.sqrt(len(vector)))


def fit(train, validation, seed, mode, start):
    torch.manual_seed(seed + 50000 + 631 * start)
    model = ChartReadout(mode, start)
    frame = [p for name, p in model.named_parameters() if not name.startswith("center.")]
    optim = torch.optim.Adam([{"params": model.center.parameters(), "lr": .004}] +
                             ([{"params": frame, "lr": .007}] if frame else []))
    random = torch.Generator().manual_seed(seed + 200000 + 631 * start)
    for epoch in range(EPOCHS):
        if epoch == EPOCHS - 4:
            for options in optim.param_groups:
                options["lr"] *= .4
        for indices in torch.randperm(len(train), generator=random).split(BATCH):
            optim.zero_grad(set_to_none=True)
            loss = -model(train[indices]).mean()
            loss.backward()
            optim.step()
    model = model.double().eval()
    with torch.no_grad():
        value = float(model(validation).mean())
    return model, value


def held_readout(model, held, truth):
    with torch.no_grad():
        excess = truth - model(held)
        gap, error = mean_se(excess)
        center, angles = model.readouts(held[:, 0])
        center = torch.view_as_complex(center)
        base, inverse_logdet = conjugate(held, center, angles, inverse=True)
        closure, forward_logdet = conjugate(base, center, angles)
        donor = held.new_tensor(DONOR_STRESS)
        fitted = angle_frame(model.angles(donor)).numpy()
        true = angle_frame(teacher_angles(donor)).numpy()
        distances = [plane_error(guess, target) for guess, target in zip(fitted, true, strict=True)]
        boundaries = (-math.inf, -1., -.25, .25, 1., math.inf)
        bins = [excess[(held[:, 0] >= a) & (held[:, 0] < b)] for a, b in zip(boundaries[:-1], boundaries[1:], strict=True)]
        result = {"held_excess_nats": gap, "held_excess_nats_se": error, "chart_error_degrees": distances,
                  "bin_excess_nats": [mean_se(value) for value in bins], "bin_counts": [len(x) for x in bins],
                  "held_inverse_minus_likelihood_max": float((inverse_logdet - model(held)).abs().max()),
                  "held_state_closure_max": float((closure - held).abs().max()),
                  "held_logdet_closure_max": float((forward_logdet + inverse_logdet).abs().max()),
                  "parameters": sum(p.numel() for p in model.parameters())}
    if max(result[k] for k in ("held_inverse_minus_likelihood_max", "held_state_closure_max", "held_logdet_closure_max")) > 2e-12:
        raise ValueError(f"fitted moving chart failed closure: {result}")
    return result


def trial(seed):
    train = apply_teacher(draw(TRAIN_COUNT, seed))[0].float()
    val = apply_teacher(draw(VALIDATION_COUNT, seed + 100000))[0]
    held = apply_teacher(draw(HELD_COUNT, seed + 200000))[0]
    truth = teacher_log_ratio(held)
    results = {}
    for mode in ARMS:
        fits = [fit(train, val, seed, mode, start) for start in range(RESTARTS[mode])]
        scores = [value for _, value in fits]
        selected = int(np.argmax(scores))
        results[mode] = held_readout(fits[selected][0], held, truth) | {
            "selected_restart": selected, "validation_log_ratio_means": scores}
    return {"seed": seed, "validation_seed": seed + 100000, "held_seed": seed + 200000,
            "gaussian_held_excess_nats_se": mean_se(truth), "fits": results}


def certificate(resolution):
    nodes, weights = np.polynomial.hermite.hermgauss(resolution)
    donor = torch.from_numpy(nodes * math.sqrt(2))
    centers = teacher_center(donor).numpy()
    frames = angle_frame(teacher_angles(donor)).numpy()
    radial = radial_strength(resolution)[0]
    polynomials = np.stack([exact_quartic(frame, .75 * radial * center.conjugate())
                            for frame, center in zip(frames, centers, strict=True)])
    vectors = polynomials / np.sqrt(QUARTIC_MULTIPLICITY)
    weighted = vectors * np.sqrt(weights / math.sqrt(math.pi))[:, None]
    spectrum = np.linalg.svd(weighted, compute_uv=False)**2
    uncaptured = spectrum[2:].sum()
    density_cap = (1 + CAP) / (1 - CAP)
    return {"quartic_spectrum_first_ten": spectrum[:10].tolist(),
            "uncaptured_quartic_tensor_energy": float(uncaptured),
            "static_population_kl_floor_quadrature_nats": float(uncaptured / (48 * density_cap))}


def audit():
    cases = torch.cat((draw(16, 85991), torch.tensor([[0, 0, 0, 0, 0], [-4, 10, 4, -1, 0.12],
                                                    [4, -1e-10, 0, 0, -1e-10]], dtype=torch.float64)))
    errors = []
    for case in cases:
        for inverse in (False, True):
            target, logdet = apply_teacher(case, inverse)
            restored, reverse = apply_teacher(target, not inverse)
            first = torch.func.jacfwd(lambda value: apply_teacher(value, inverse)[0])(case)
            second = torch.func.jacfwd(lambda value: apply_teacher(value, not inverse)[0])(target)
            sign, determinant = torch.linalg.slogdet(first)
            assert sign == 1
            independent = teacher_log_ratio(case if inverse else target)
            errors.append([float((restored - case).abs().max()), float((reverse + logdet).abs()),
                           float((logdet - determinant).abs()), float((second @ first - torch.eye(5)).abs().max()),
                           float((independent + (-1 if inverse else 1) * logdet).abs())])
    maxima = np.max(errors, axis=0)
    assert max(maxima) < 2e-13
    return dict(zip(("max_state_closure", "max_logdet_closure", "max_full_logdet_error", "max_inverse_jacobian_error",
                     "max_cartesian_density_crosscheck"), maxima.tolist()))


def run():
    torch.set_num_threads(2)
    first, refined = certificate(80), certificate(144)
    refined["quadrature_disagreement"] = abs(first["static_population_kl_floor_quadrature_nats"] -
                                            refined["static_population_kl_floor_quadrature_nats"])
    result = {"device": "cpu", "dtype_audit": "float64", "dtype_training": "float32", "training": TRAIN_COUNT,
              "validation": VALIDATION_COUNT, "held": HELD_COUNT, "epochs": EPOCHS, "batch": BATCH,
              "restarts": RESTARTS, "donor_geometry_locations": DONOR_STRESS, "closure_audit": audit(),
              "independent_static_floor": refined, "rows": []}
    result["donor_geometry_locations"] = list(result["donor_geometry_locations"])
    for seed in SEEDS:
        result["rows"].append(trial(seed))
        print(f"Finished moving plane teacher seed {seed}", flush=True)
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(json.dumps(result, allow_nan=False)):
            raise AssertionError(f"moving plane replay disagrees with {OUTPUT}")
        print("Moving plane study exactly matches the archive.")
    else:
        OUTPUT.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
