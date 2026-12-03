import json
import math
import time
from pathlib import Path

import torch

from src.architectures.fit import SequenceFlow
from src.architectures.spline_transport import SplineFeatureTransport
from src.baselines.coupling import AttentionSplineCoupling
from src.baselines.temporal_bivariate import CalibratedTemporalBivariateFlow, FittedTrajectoryWhitening


OUTPUT = Path(__file__).parent / "results" / "temporal_bivariate_synthetic.json"
TOKENS = 16
UPDATES = 160
BATCH_SIZE = 64
SEEDS = (38017, 51031, 62047)


def oracle(count, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    latent = torch.randn((count, TOKENS, 2), generator=generator)
    donor, noise = latent[:, ::2], latent[:, 1::2]
    right = torch.cat((donor[:, 1:], torch.zeros_like(donor[:, :1])), dim=1)
    global_context = donor[..., 1].mean(dim=-1, keepdim=True)
    context = (1.2 * donor[..., 0] + .55 * right[..., 1] + .9 * global_context).tanh()
    x, y = noise.unbind(dim=-1)
    shape = .50 * (context + .6 * x).tanh()
    nonlinear = y + shape * y.tanh()
    local_ld = (1 + shape * (1 - y.tanh().square())).log()
    log_1, log_2 = .24 + .48 * context, -.24 - .40 * context
    first, second = log_1.exp() * x, log_2.exp() * nonlinear
    second = second + .55 * context * first
    angle = 1.05 * context
    active = torch.stack((angle.cos() * first - angle.sin() * second + .75 * context,
                          angle.sin() * first + angle.cos() * second - .45 * context), dim=-1)
    result = torch.stack((donor, active), dim=-2).flatten(-3, -2)
    exact_nll = latent.square().sum(dim=(-2, -1)) / 2 + TOKENS * math.log(2 * math.pi)
    return result, exact_nll + (local_ld + log_1 + log_2).sum(dim=-1)


def model(kind):
    if kind == "bivariate":
        return CalibratedTemporalBivariateFlow()
    return SequenceFlow(2, lambda: AttentionSplineCoupling(2, width=24, heads=2, positional=True, bins=8),
                        2, lambda features: SplineFeatureTransport(features, bins=8))


def nll(transport, inputs):
    latent, logdet = transport.inverse(inputs)
    return latent.square().sum(dim=(-2, -1)) / 2 + TOKENS * math.log(2 * math.pi) - logdet


def fit(kind, training, held, held_ld, truth, seed):
    torch.manual_seed(seed)
    transport = model(kind)
    generator = torch.Generator(device="cpu").manual_seed(seed + 5003)
    batch_indices = torch.randint(len(training), (UPDATES, BATCH_SIZE), generator=generator)
    optimizer = torch.optim.Adam(transport.parameters(), lr=.0025)
    start = time.perf_counter()
    for indices in batch_indices:
        loss = nll(transport, training[indices]).mean() / (2 * TOKENS)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    elapsed = time.perf_counter() - start
    with torch.no_grad():
        scores = torch.cat([nll(transport, batch) for batch in held.split(128)]) - held_ld
        difference = (scores - truth) / (2 * TOKENS)
        base_point = held[:32]
        latent, ld = transport.inverse(base_point)
        restored, back_ld = transport(latent)
        independent = torch.randn(base_point.shape, generator=generator)
        generated, forward_ld = transport(independent)
        recovered, inverse_ld = transport.inverse(generated)
        closure = torch.maximum((restored - base_point).abs().max(), (recovered - independent).abs().max())
        inverse_closure = torch.maximum((ld + back_ld).abs().max(), (forward_ld + inverse_ld).abs().max())
        assert scores.isfinite().all() and closure < 3e-4 and inverse_closure < 3e-4
    return {"architecture": kind, "seed": seed, "parameters": sum(p.numel() for p in transport.parameters()),
            "nll_nats_per_coordinate": float(scores.mean() / (2 * TOKENS)),
            "excess_over_oracle": float(difference.mean()),
            "excess_standard_error": float(difference.std() / math.sqrt(len(difference))),
            "cpu_fit_seconds": elapsed, "held_fp32_state_closure_max": float(closure),
            "held_fp32_logdet_closure_max": float(inverse_closure)}


def main():
    torch.set_num_threads(1)
    training, _ = oracle(4096, 370591)
    held, truth = oracle(4096, 137841)
    calibration = FittedTrajectoryWhitening.fit(training)
    transformed_train, _ = calibration.inverse(training)
    transformed_held, held_ld = calibration.inverse(held)
    static_score = (transformed_held.square().sum(dim=(-2, -1)) / 2
                    + TOKENS * math.log(2 * math.pi) - held_ld)
    runs = [fit(kind, transformed_train, transformed_held, held_ld, truth, seed)
            for seed in SEEDS for kind in ("bivariate", "feature_spline_attention")]
    report = {"updates": UPDATES, "batch": BATCH_SIZE, "tokens": TOKENS, "train_windows": len(training),
              "held_windows": len(held), "oracle_nll_per_coordinate": float(truth.mean() / (2 * TOKENS)),
              "frozen_gaussian_nll_per_coordinate": float(static_score.mean() / (2 * TOKENS)), "runs": runs}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
