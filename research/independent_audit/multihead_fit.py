import itertools
import json
import math
from pathlib import Path

import torch

from src.candidates.addressed_matern import JointAddressHeads


OUTPUT = Path(__file__).with_name("multihead_results.json")
ANGLE = 0.44
FRAME = torch.tensor([[math.cos(ANGLE), -math.sin(ANGLE)], [math.sin(ANGLE), math.cos(ANGLE)]])
LEFT = torch.tensor([[1.0, 0.0], [0.35, 0.94]])
RIGHT = torch.tensor([[0.90, 0.44], [-0.24, 0.97]])
NUMERATOR = 0.9
DENOMINATOR = 0.65


def samples(batch, tokens, generator):
    sites = 4 * torch.arange(tokens).float() - 2 * (tokens - 1)
    centers = sites[None, :, None] + torch.rand(batch, tokens, 2, generator=generator) - 0.5
    queries = centers.gather(1, torch.rand(batch, tokens, 2, generator=generator).argsort(1))
    keys = centers.gather(1, torch.rand(batch, tokens, 2, generator=generator).argsort(1))
    payload = torch.randn(batch, 2 * tokens, 2, generator=generator)
    matrix = torch.zeros(batch, 2 * tokens, 2 * tokens)
    for head in range(2):
        gap = (queries[:, :, None, head] - keys[:, None, :, head]).abs()
        kernel = (1 + gap) * (-gap).exp()
        norm = ((0.001 + kernel.sum(-1)).unsqueeze(-1) * (0.001 + kernel.sum(-2)).unsqueeze(-2)).sqrt()
        feature = torch.outer(LEFT[head], RIGHT[head])
        block = (kernel / norm)[:, :, None, :, None] * feature[None, None, :, None, :]
        matrix += block.reshape_as(matrix)
    u, sigma, vh = torch.linalg.svd(matrix, full_matrices=False)
    initial_left, initial_right = payload.reshape(batch, 2, -1, 1).unbind(1)
    a = u.mT @ initial_left
    b = vh @ initial_right
    eigen = sigma.unsqueeze(-1)
    divisor = 1 + (DENOMINATOR * eigen).square()
    diagonal = (1 - DENOMINATOR * NUMERATOR * eigen.square()) / divisor
    off = (DENOMINATOR + NUMERATOR) * eigen / divisor
    y = torch.cat((u @ (diagonal * a + off * b), vh.mT @ (diagonal * b - off * a)), dim=1)
    return queries @ FRAME, keys @ FRAME, payload, y.reshape_as(payload)


def score(model, tokens):
    generator = torch.Generator().manual_seed(6130 + tokens)
    q, k, x, y = samples(256, tokens, generator)
    with torch.no_grad():
        predicted, ld = model(q, k, x, NUMERATOR, DENOMINATOR)
        recovered, _ = model(q, k, y, NUMERATOR, DENOMINATOR, inverse=True)
        independent = torch.randn(y.shape, generator=generator)
        preimage, back_ld = model(q, k, independent, NUMERATOR, DENOMINATOR, inverse=True)
        returned, check_ld = model(q, k, preimage, NUMERATOR, DENOMINATOR)
        base = (x - y).square().mean()
        return dict(forward=float((predicted - y).square().mean() / base),
                    inverse=float((recovered - x).square().mean() / base),
                    independent_closure=float((returned - independent).abs().max()),
                    inverse_logdet_closure=float((check_ld + back_ld).abs().max()), mean_logdet=float(ld.mean()))


def fit(seed, heads):
    generator = torch.Generator().manual_seed(8900 + seed)
    torch.manual_seed(seed)
    model = JointAddressHeads(2, 2, heads)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.018)
    for _ in range(500):
        q, k, x, y = samples(16, 4, generator)
        prediction, _ = model(q, k, x, NUMERATOR, DENOMINATOR)
        optimizer.zero_grad(set_to_none=True)
        (prediction - y).square().mean().backward()
        optimizer.step()
    with torch.no_grad():
        qa = torch.nn.functional.normalize(model.query) @ FRAME.mT
        ka = torch.nn.functional.normalize(model.key) @ FRAME.mT
        assignment = max(itertools.permutations(range(2), heads),
                         key=lambda perm: sum(abs(float(qa[h,j])) + abs(float(ka[h,j])) for h,j in enumerate(perm)))
    return dict(seed=seed, heads=heads, parameters=sum(p.numel() for p in model.parameters()),
                query_alignment=[float(abs(qa[h,j])) for h,j in enumerate(assignment)],
                key_alignment=[float(abs(ka[h,j])) for h,j in enumerate(assignment)],
                length4=score(model, 4), length7=score(model, 7),
                weights={k:v.tolist() for k,v in model.state_dict().items()})


def run():
    torch.set_num_threads(1)
    oracle = JointAddressHeads(2, 2, 2)
    with torch.no_grad():
        for param, exact in zip((oracle.query, oracle.key, oracle.left, oracle.right), (FRAME, FRAME, LEFT, RIGHT)):
            param.copy_(exact)
    records = [fit(seed, heads) for seed in (37,91) for heads in (1,2)]
    data = dict(oracle=score(oracle, 7), fits=records)
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    print([(r["seed"], r["heads"], r["length4"]["forward"], r["length7"]["forward"]) for r in records])


if __name__ == "__main__":
    run()
