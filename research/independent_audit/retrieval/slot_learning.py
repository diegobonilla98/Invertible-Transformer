import json
import time
from pathlib import Path

import torch
from torch import nn

from src.candidates.stable_slot_transport import slot_transport


CENTERS = torch.arange(-21, 22, 6, dtype=torch.float32)
ADDRESS = 6
PAYLOAD = 8
SEEDS = (31, 47, 59)
LENGTHS = (4, 8)
REACH = 3.0
STEPS = 240
BATCH = 32
TEST_SIZE = 512
SCALE = 0.35
RATE = 0.025
OUTPUT = Path(__file__).with_name("slot_learning_results.json")


def random_frame(generator):
    q, r = torch.linalg.qr(torch.randn(ADDRESS, ADDRESS, generator=generator))
    return q * r.diagonal().sign()


def dataset(generator, count, n, frames):
    qids, kids = (torch.rand(count, ADDRESS, len(CENTERS), generator=generator).argsort(2)[:, :, :n] for _ in frames)
    perm = torch.rand(count, n, generator=generator).argsort(1)
    kids[:, 0] = qids[:, 0].gather(1, perm)
    features = []
    for ids, frame in zip((qids, kids), frames):
        axes = CENTERS[ids] + 0.2 * torch.randn(ids.shape, generator=generator)
        features.append(axes.transpose(1, 2) @ frame)
    x, y = (SCALE * torch.randn(count, 2*n, PAYLOAD, generator=generator) for _ in frames)
    return *features, perm, x, y


def assignment(address):
    distance = (address.unsqueeze(2) - CENTERS).square().add(1).sqrt()
    masses = torch.softmax(-distance, dim=-1)
    return masses / (1 + masses.sum(dim=1, keepdim=True))


def kernel(q, k):
    return 4 * (assignment(q) @ assignment(k).transpose(1, 2))


def teacher(cross, x, reverse=False):
    u, v = x.chunk(2, dim=1)
    sign = -1 if reverse else 1
    for stage in range(3):
        if stage == 1:
            bounded = u / torch.sqrt(1 + torch.einsum("bij,bij->bi", u, u).unsqueeze(2) / REACH**2)
            v = v - sign * (cross.transpose(1, 2) @ bounded)
        else:
            bounded = v / torch.sqrt(1 + torch.einsum("bij,bij->bi", v, v).unsqueeze(2) / REACH**2)
            u = u + sign * (cross @ bounded)
    return torch.cat((u, v), dim=1)


class ProjectedRouter(nn.Module):
    def __init__(self, mode, pairs):
        super().__init__()
        self.mode = mode
        self.params = nn.Parameter(torch.zeros(2) if mode == "constant" else torch.stack(pairs))

    def addresses(self, q, k):
        if self.mode == "constant":
            return self.params[0].expand(q.shape[:2]), self.params[1].expand(k.shape[:2])
        a, b = torch.nn.functional.normalize(self.params, dim=1).unbind()
        return q @ a, k @ b

    def forward(self, q, k, x, inverse=False):
        a, b = self.addresses(q, k)
        result, _ = slot_transport(a, b, x, CENTERS, reach=REACH, inverse=inverse)
        return result


def ratio(pred, target, original):
    return ((pred - target).square().sum() / (target - original).square().sum()).item()


@torch.no_grad()
def evaluate(model, batch, vectors):
    q, k, perm, x, y = batch
    cross = kernel(q @ vectors[0], k @ vectors[1])
    target = teacher(cross, x)
    undo = teacher(cross, y, True)
    prediction = model(q, k, x)
    reverse = model(q, k, y, True)
    route = kernel(*model.addresses(q, k)).argmax(2)
    slopes = None if model.mode == "constant" else torch.einsum("bd,bd->b", nn.functional.normalize(model.params, dim=1), torch.stack(vectors)).tolist()
    return {"forward_ratio": ratio(prediction, target, x), "inverse_ratio": ratio(reverse, undo, y),
            "matching_accuracy": (route == perm.argsort(1)).float().mean().item(), "projection_cosines": slopes,
            "closure_both_max": max((model(q, k, prediction, True) - x).abs().max().item(),
                                    (model(q, k, reverse) - y).abs().max().item())}


def signed_swap(x, perm):
    u, v = x.chunk(2, dim=1)
    first = v.gather(1, perm.argsort(1).unsqueeze(2).expand_as(v))
    second = -u.gather(1, perm.unsqueeze(2).expand_as(u))
    return torch.cat((first, second), dim=1)


def warm_start(seed, frames):
    generator = torch.Generator().manual_seed(48312 + seed)
    q, k, _, _, _ = dataset(generator, 1024, LENGTHS[0], frames)
    aq = q.mean(1)
    ak = k.mean(1)
    covariance = (aq - aq.mean(0)).T @ (ak - ak.mean(0)) / (len(q)-1)
    u, _, vh = torch.linalg.svd(covariance)
    return u[:, 0], vh[0]


def run():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(91601)
    frames = [random_frame(g) for _ in range(2)]
    values = [o[0] for o in frames]
    tests = [dataset(torch.Generator().manual_seed(90111+n), TEST_SIZE, n, frames) for n in LENGTHS]
    oracle = ProjectedRouter("oracle", values)
    results = {"torch": torch.__version__, "steps": STEPS, "batch": BATCH, "repeats": SEEDS,
               "lengths": LENGTHS, "n_test": TEST_SIZE, "rate": RATE, "reach": REACH, "centers": CENTERS.tolist(),
               "oracle": {n: evaluate(oracle, test, values) for n, test in zip(LENGTHS, tests)},
               "signed_swap_target_error": {}, "best_common_bank_shift_oracle": {}, "fits": []}
    for n, (q, k, perm, x, _) in zip(LENGTHS, tests):
        cross = kernel(q @ values[0], k @ values[1])
        target = teacher(cross, x)
        bank_shifts = [p.mean(1, keepdim=True).expand_as(p) for p in (target - x).chunk(2, dim=1)]
        results["best_common_bank_shift_oracle"][n] = ratio(x + torch.cat(bank_shifts, dim=1), target, x)
        means = {}
        for scale in (0.02, SCALE, 1.5):
            source = x * (scale / SCALE)
            means[scale] = ratio(teacher(cross, source), signed_swap(source, perm), source)
        results["signed_swap_target_error"][n] = means
    for seed in SEEDS:
        start_generator = torch.Generator().manual_seed(seed)
        cold = torch.randn(2, ADDRESS, generator=start_generator).unbind()
        warm = warm_start(seed, frames)
        for mode, directions in (("cold", cold), ("warm", warm), ("constant", cold)):
            model = ProjectedRouter(mode, directions)
            optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
            generator = torch.Generator().manual_seed(seed * 101)
            start_score = evaluate(model, tests[0], values)["forward_ratio"]
            start = time.perf_counter()
            for _ in range(STEPS):
                q, k, _, x, _ = dataset(generator, BATCH, LENGTHS[0], frames)
                target = teacher(kernel(q @ values[0], k @ values[1]), x)
                prediction = model(q, k, x)
                loss = (target - prediction).square().mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            row = {"mode": mode, "seed": seed, "training_seconds": time.perf_counter() - start,
                   "initial_ratio_held_diagnostic_only": start_score,
                   "test": {n: evaluate(model, test, values) for n, test in zip(LENGTHS, tests)}}
            results["fits"].append(row)
            print(seed, mode, [x["forward_ratio"] for x in row["test"].values()], flush=True)
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
