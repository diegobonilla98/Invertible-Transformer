import json
import time
from pathlib import Path

import torch
from torch import nn

from src.candidates.isolated_pair import isolated_pair_transport


CENTERS = torch.arange(-21, 22, 6, dtype=torch.float32)
ADDRESS = 6
WIDTH = 8
SEEDS = (31, 47, 59)
LENGTHS = (4, 8)
TEST_SIZE = 512
STEPS = 240
BATCH = 32
RATE = 0.01
OUTPUT = Path(__file__).with_name("isolation_learning_results.json")


def frame(generator):
    q, r = torch.linalg.qr(torch.randn(ADDRESS, ADDRESS, generator=generator))
    return q * r.diagonal().sign()


def sample(generator, size, n, frames):
    qids, kids = (torch.rand(size, ADDRESS, len(CENTERS), generator=generator).argsort(2)[:, :, :n] for _ in frames)
    perm = torch.rand(size, n, generator=generator).argsort(1)
    kids[:, 0] = qids[:, 0].gather(1, perm)
    features = []
    for ids, matrix in zip((qids, kids), frames):
        axes = CENTERS[ids] + 0.16 * (torch.rand(ids.shape, generator=generator) - 0.5)
        features.append(axes.transpose(1, 2) @ matrix)
    x, y = (0.9 * (torch.rand(size, 2*n, WIDTH, generator=generator) - 0.5) for _ in frames)
    return *features, perm, x, y


def gather(values, order):
    return values.gather(1, order.unsqueeze(2).expand_as(values))


def signed_target(payloads, perm, inverse=False):
    u, v = payloads.chunk(2, dim=1)
    sign = -1 if inverse else 1
    return torch.cat((sign * gather(v, perm.argsort(1)), -sign * gather(u, perm)), dim=1)


class Router(nn.Module):
    def __init__(self, directions):
        super().__init__()
        self.directions = nn.Parameter(directions.clone())

    def forward(self, q, k, payloads, inverse=False):
        u, v = payloads.chunk(2, dim=1)
        a = (q @ self.directions[0]).unsqueeze(2)
        b = (k @ self.directions[1]).unsqueeze(2)
        left, right, _ = isolated_pair_transport(a, b, u, v, reach=3.0, inverse=inverse)
        return torch.cat((left, right), dim=1)


@torch.no_grad()
def evaluate(model, batch, hidden):
    q, k, perm, x, y = batch
    pred = model(q, k, x)
    undo = model(q, k, y, True)
    target = signed_target(x, perm)
    source = signed_target(y, perm, True)
    scores = (model.directions * hidden).sum(1) / model.directions.norm(dim=1)
    return {"forward_ratio": ((pred - target).square().sum() / (x - target).square().sum()).item(),
            "inverse_ratio": ((undo - source).square().sum() / (y - source).square().sum()).item(),
            "both_closures_max": max((model(q, k, pred, True) - x).abs().max().item(),
                                     (model(q, k, undo) - y).abs().max().item()),
            "exact_identity_token_fraction": (pred == x).all(dim=2).float().mean().item(),
            "axis_cosines": scores.tolist(), "axis_norms": model.directions.norm(dim=1).tolist()}


def warm_start(seed, frames):
    q, k, _, _, _ = sample(torch.Generator().manual_seed(13417 + seed), 1024, 4, frames)
    a, b = q.mean(1), k.mean(1)
    covariance = (a - a.mean(0)).T @ (b - b.mean(0))
    u, _, vh = torch.linalg.svd(covariance)
    return torch.stack((u[:, 0], vh[0]))


def run():
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(813415)
    frames = [frame(generator) for _ in range(2)]
    hidden = torch.stack([f[0] for f in frames])
    tests = [sample(torch.Generator().manual_seed(776410 + n), TEST_SIZE, n, frames) for n in LENGTHS]
    oracle = Router(hidden)
    record = {"torch": torch.__version__, "steps": STEPS, "batch": BATCH, "rate": RATE, "seeds": SEEDS,
              "test_size": TEST_SIZE, "lengths": LENGTHS, "centers": CENTERS.tolist(),
              "oracle": {n: evaluate(oracle, test, hidden) for n, test in zip(LENGTHS, tests)}, "fits": []}
    for seed in SEEDS:
        cold = torch.nn.functional.normalize(torch.randn(2, ADDRESS, generator=torch.Generator().manual_seed(seed)), dim=1)
        warm = warm_start(seed, frames)
        for mode, directions in (("cold", cold), ("warm", warm), ("collapsed", cold * 0.001)):
            model = Router(directions)
            optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
            generator = torch.Generator().manual_seed(308201 + seed)
            initial = evaluate(model, tests[0], hidden)
            initial_gradient = None
            zero = 0
            start = time.perf_counter()
            for step in range(STEPS):
                q, k, perm, x, _ = sample(generator, BATCH, 4, frames)
                pred = model(q, k, x)
                loss = (pred - signed_target(x, perm)).square().mean()
                optimizer.zero_grad()
                loss.backward()
                g = model.directions.grad.norm().item()
                if step == 0:
                    initial_gradient = g
                zero += int(g == 0.0)
                optimizer.step()
            row = {"seed": seed, "mode": mode, "seconds": time.perf_counter() - start, "initial": initial,
                   "first_gradient_norm": initial_gradient, "zero_gradient_batches": zero,
                   "test": {n: evaluate(model, test, hidden) for n, test in zip(LENGTHS, tests)}}
            record["fits"].append(row)
            print(seed, mode, zero, row["test"][8]["forward_ratio"], flush=True)
    OUTPUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
