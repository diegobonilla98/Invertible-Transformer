import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.chart_capacity_diagnostics import ARMS, load_models, oracle


OUTPUT = Path(__file__).parent / "results" / "chart_capacity_diagnostics_teacher.json"
RHO = 0.55
BETA = 1.5
TAU = 0.7
SEED = 88369
SAMPLES = 32768


def angular_teacher(state, direction=1):
    pair = state[..., 2:, :2]
    first = pair[..., 0, :]
    radial = (TAU**2 + first.square().sum(dim=-1)).rsqrt()
    amplitude = direction * RHO * (BETA * state[..., 0, 0]).tanh() * radial
    real, imaginary = (first * amplitude[..., None]).unbind(dim=-1)
    delta = -2 * torch.atan2(imaginary, 1 + real)
    cosine, sine = delta.cos()[..., None], delta.sin()[..., None]
    left, right = pair.unbind(dim=-1)
    changed = torch.stack((left * cosine - right * sine, left * sine + right * cosine), dim=-1)
    receiver = torch.cat((changed, state[..., 2:, 2:]), dim=-1)
    power = real.square() + imaginary.square()
    logdet = torch.log1p(-power) - torch.log1p(2 * real + power)
    return torch.cat((state[..., :2, :], receiver), dim=-2), logdet


def arrangement_probability(nodes):
    locations, weights = np.polynomial.legendre.leggauss(nodes)
    points = 4 * (locations + 1)
    integration = 4 * weights
    half_normal = integration * math.sqrt(2 / math.pi) * np.exp(-0.5 * points**2)
    rayleigh = integration * points * np.exp(-0.5 * points**2)
    direction = np.tanh(BETA * points)[:, None]
    radius = points / np.sqrt(TAU**2 + points**2)
    main = np.arctan(RHO * direction * radius[None, :])
    return float(0.5 + 2 / math.pi * (main * half_normal[:, None] * rayleigh[None, :]).sum())


def held_teacher(generator):
    latent = torch.randn((SAMPLES, 4, 4), dtype=torch.float64, generator=generator)
    sample, determinant = angular_teacher(latent)
    closed, backward = angular_teacher(sample, -1)
    latent_gram = latent[..., 2:, :] @ latent[..., 2:, :].mT
    sample_gram = sample[..., 2:, :] @ sample[..., 2:, :].mT
    alignment = ((sample[:, 0, 0] > 0) == (sample[:, 2, 0] > 0)).double().mean()
    balance = (sample[:, 2, 0] > 0).double().mean()
    predicted = arrangement_probability(64)
    approximate = arrangement_probability(32)
    assert abs(float(alignment) - predicted) < 0.01 and abs(float(balance) - 0.5) < 0.01
    assert abs(approximate - predicted) < 1e-10
    assert max(float((closed - latent).abs().max()), float((backward + determinant).abs().max())) < 1e-13
    return {
        "predicted_alignment": predicted,
        "alignment_quadrature_disagreement": abs(approximate - predicted),
        "exact_invariant_descent_formula_nats": math.log(2) + predicted * math.log(predicted)
        + (1 - predicted) * math.log1p(-predicted),
        "observed_alignment": float(alignment), "observed_receiver_sign_positive": float(balance),
        "ambient_gram_error_max": float((latent_gram - sample_gram).abs().max()),
        "state_round_trip_max": float((closed - latent).abs().max()),
        "logdet_closure_max": float((backward + determinant).abs().max()),
    }


def check_jacobians(generator):
    regular = torch.randn((4, 4), generator=generator, dtype=torch.float64)
    zero = regular.clone()
    zero[2, :2] = 0
    results = []
    for data in (regular, zero):
        mapped, ld = angular_teacher(data)
        jacobian = torch.autograd.functional.jacobian(lambda val: angular_teacher(val)[0], data).reshape(16, 16)
        inverse = torch.autograd.functional.jacobian(lambda val: angular_teacher(val, -1)[0], mapped).reshape(16, 16)
        _, ild = angular_teacher(mapped, -1)
        result = {
            "zero_plane": bool(torch.equal(data[2, :2], torch.zeros(2, dtype=data.dtype))),
            "forward_logdet_error": float((torch.linalg.slogdet(jacobian).logabsdet - ld).abs()),
            "inverse_logdet_error": float((torch.linalg.slogdet(inverse).logabsdet - ild).abs()),
            "inverse_jacobian_product_error": float((inverse @ jacobian - torch.eye(16, dtype=data.dtype)).abs().max()),
        }
        assert max(value for name, value in result.items() if name != "zero_plane") < 1e-14
        results.append(result)
    return results


def oracle_validation(generator):
    models, _ = load_models(8123)
    direct = models[ARMS[0]][0].double()
    state = torch.randn((8, 49, 16), generator=generator, dtype=torch.float64)
    conforming = []
    with torch.no_grad():
        for layer in direct.layers:
            local = layer.features(state)[0]
            updated = layer.mixer(local)[0]
            measures = oracle(layer.mixer, local, updated)
            assert max(value for label, value in measures.items() if label != "target_displacement_energy") < 1e-10
            conforming.append(measures)
            state = updated
    return conforming


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing chart teacher evidence at {OUTPUT}")
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(SEED)
    evidence = {"device": "cpu", "seed": SEED, "parameters": [RHO, BETA, TAU], "sample_count": SAMPLES,
                "gram_preserving_angular_teacher": held_teacher(generator), "ambient_ad": check_jacobians(generator),
                "reachability_oracle_self_target": oracle_validation(generator)}
    OUTPUT.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
