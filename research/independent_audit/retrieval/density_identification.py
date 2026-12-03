import json
import time
from pathlib import Path

import torch

from vector_retrieval import ADDRESS, BATCH, BETA, PAYLOAD, RATE, SEEDS, STEPS, STRENGTH, TEST_LENGTHS, TEST_SIZE, TRAIN_LENGTH
from vector_retrieval import Retrieval, data, evaluate, frame, joint_operator, teacher


STD = (0.5, 1.5)
DENSITY_TEST_SEEDS = (1101, 1102)
OUTPUT = Path(__file__).with_name("density_results.json")


def scales(n, dtype):
    return torch.repeat_interleave(torch.tensor(STD, dtype=dtype), n)


def check_identification(rotation):
    generator = torch.Generator().manual_seed(938)
    n = 5
    q, k, order, x = data(generator, 32, n, rotation)
    wrong = Retrieval("cayley", torch.randn(ADDRESS, ADDRESS, dtype=rotation.dtype, generator=generator))
    right = Retrieval("cayley", BETA * rotation)
    y = teacher(x, order)
    z = wrong(q, k, y, True)
    iso_energy = z.square().sum((1, 2)) / 2
    iso_gradient, = torch.autograd.grad(iso_energy.mean(), wrong.relation)
    initial_error = (z - x).square().mean() / (x - y).square().mean()
    targets = torch.randn(3, n, n, dtype=rotation.dtype, generator=generator)
    targets = 0.8 * targets / (STRENGTH * torch.linalg.matrix_norm(targets, 2, keepdim=True))
    r = joint_operator(targets)
    variance = scales(n, rotation.dtype).square()
    covariance = (r * variance) @ r.transpose(1, 2)
    eye = torch.eye(2*n, dtype=rotation.dtype)
    projector = (covariance - STD[1] ** 2 * eye) / (STD[0] ** 2 - STD[1] ** 2)
    eig, vec = torch.linalg.eigh(projector[:, :n, :n])
    c = (vec * eig.unsqueeze(1).sqrt()) @ vec.transpose(1, 2)
    d = -torch.linalg.solve(c, projector[:, :n, n:])
    recovered = torch.linalg.solve(torch.eye(n, dtype=rotation.dtype) + c, d) / STRENGTH
    return {"wrong_vs_true_isotropic_nll_max": (iso_energy - right(q, k, y, True).square().sum((1, 2))/2).abs().max().item(),
            "wrong_isotropic_nll_gradient_max": iso_gradient.abs().max().item(),
            "wrong_inverse_map_error_ratio": initial_error.item(),
            "recovered_route_from_covariance_max_error": (recovered - targets).abs().max().item()}


@torch.no_grad()
def gaussian_kl(model, batch):
    q, k, order, _ = batch
    n = q.size(1)
    q, k = q.double(), k.double()
    r = teacher(torch.eye(2*n, dtype=q.dtype).expand(len(q), -1, -1), order)
    scores = (q @ model.relation.double()) @ k.transpose(1, 2)
    undo = joint_operator(scores.softmax(dim=2), True)
    scale = scales(n, q.dtype)
    normalized = ((undo @ r) * scale) / scale[:, None]
    return float((normalized.square().sum((1, 2)) - 2*n).mean() * PAYLOAD / 2)


def main():
    torch.set_num_threads(1)
    rotation = frame(torch.Generator().manual_seed(13017), (ADDRESS, ADDRESS), torch.float64)
    evidence = {"std": STD, "test_seeds": DENSITY_TEST_SEEDS, "torch": torch.__version__,
                "training_steps": STEPS, "batch": BATCH, "rate": RATE, "seeds": SEEDS,
                "fp64_checks": check_identification(rotation), "fits": []}
    rotation = rotation.float()
    batches = [data(torch.Generator().manual_seed(seed), TEST_SIZE, n, rotation)
               for seed, n in zip(DENSITY_TEST_SEEDS, TEST_LENGTHS)]
    for seed in SEEDS:
        initial = 0.02 * torch.randn(ADDRESS, ADDRESS, generator=torch.Generator().manual_seed(seed))
        model = Retrieval("cayley", initial)
        row = {"seed": seed, "initial_kl_nats_sequence": [gaussian_kl(model, b) for b in batches]}
        generator = torch.Generator().manual_seed(seed * 101)
        optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
        s = scales(TRAIN_LENGTH, rotation.dtype).reshape(1, -1, 1)
        start = time.perf_counter()
        for step in range(STEPS):
            q, k, order, x = data(generator, BATCH, TRAIN_LENGTH, rotation)
            observation = teacher(x * s, order)
            estimated_base = model(q, k, observation, True)
            nll = 0.5 * (estimated_base / s).square().mean()
            optimizer.zero_grad()
            nll.backward()
            if step == 0:
                row["initial_average_energy_gradient_norm"] = model.relation.grad.norm().item()
            optimizer.step()
        row["training_seconds"] = time.perf_counter() - start
        row["final_kl_nats_sequence"] = [gaussian_kl(model, b) for b in batches]
        row["test"] = {n: evaluate(model, batch) for n, batch in zip(TEST_LENGTHS, batches)}
        evidence["fits"].append(row)
        OUTPUT.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        print(seed, row["final_kl_nats_sequence"], flush=True)


if __name__ == "__main__":
    main()
