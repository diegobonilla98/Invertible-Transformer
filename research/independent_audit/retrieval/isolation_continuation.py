import json
import time
from pathlib import Path

import torch

from research.independent_audit.retrieval.isolation_learning import ADDRESS, BATCH, LENGTHS, RATE, SEEDS, STEPS, TEST_SIZE
from research.independent_audit.retrieval.isolation_learning import Router, evaluate, frame, sample, signed_target


SWITCH = 180
OUTPUT = Path(__file__).with_name("isolation_continuation_results.json")


def paired_data(generator, frames):
    q, k, perm, x, _ = sample(generator, BATCH, LENGTHS[0], frames)
    return q, k, x, signed_target(x, perm)


def soft_transport(q, k, x, directions):
    a = q @ directions[0]
    b = k @ directions[1]
    logits = -torch.sqrt(1 + (a.unsqueeze(2) - b.unsqueeze(1)).square())
    u, v = x.chunk(2, dim=1)
    value = torch.cat((logits.softmax(2) @ v, -logits.transpose(1, 2).softmax(2) @ u), dim=1)
    return value, logits


@torch.no_grad()
def metrics(model, tests, hidden):
    result = {}
    for n, test in zip(LENGTHS, tests):
        q, k, perm, x, _ = test
        target = signed_target(x, perm)
        read, logits = soft_transport(q, k, x, model.directions)
        out = evaluate(model, test, hidden)
        out.update({"soft_forward_ratio": ((read - target).square().sum() / (x - target).square().sum()).item(),
                    "soft_left_matching": (logits.argmax(2) == perm.argsort(1)).float().mean().item(),
                    "soft_right_matching": (logits.argmax(1) == perm).float().mean().item()})
        result[n] = out
    return result


def study_data():
    generator = torch.Generator().manual_seed(813415)
    frames = [frame(generator) for _ in range(2)]
    hidden = torch.stack([f[0] for f in frames])
    tests = [sample(torch.Generator().manual_seed(776410 + n), TEST_SIZE, n, frames) for n in LENGTHS]
    return frames, hidden, tests


def fit_arm(seed, arm, frames, hidden, tests):
    initial = torch.nn.functional.normalize(torch.randn(2, ADDRESS, generator=torch.Generator().manual_seed(seed)), dim=1)
    model = Router(initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    generator = torch.Generator().manual_seed(308201 + seed)
    row = {"seed": seed, "arm": arm, "checkpoints": {}, "training_seconds": []}
    for start, stop in ((0, SWITCH), (SWITCH, STEPS)):
        use_soft = arm == "continuation" and start == 0
        started = time.perf_counter()
        for _ in range(start, stop):
            q, k, x, target = paired_data(generator, frames)
            pred = soft_transport(q, k, x, model.directions)[0] if use_soft else model(q, k, x)
            loss = (pred - target).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        row["training_seconds"].append(time.perf_counter() - started)
        row["checkpoints"][stop] = metrics(model, tests, hidden)
    return model, row


def run():
    torch.set_num_threads(1)
    frames, hidden, tests = study_data()
    order_generator = torch.Generator().manual_seed(13917)
    results = {"torch": torch.__version__, "switch": SWITCH, "steps": STEPS, "batch": BATCH,
               "seeds": SEEDS, "test_lengths": LENGTHS, "rate": RATE, "test_size": TEST_SIZE,
               "torch_cpu_threads": torch.get_num_threads(), "fit_order_seed": 13917, "runs": []}
    for seed in SEEDS:
        for idx in torch.randperm(2, generator=order_generator).tolist():
            arm = ("direct", "continuation")[idx]
            _, row = fit_arm(seed, arm, frames, hidden, tests)
            results["runs"].append(row)
            print(seed, arm, [m[8]["forward_ratio"] for m in row["checkpoints"].values()], flush=True)
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run()
