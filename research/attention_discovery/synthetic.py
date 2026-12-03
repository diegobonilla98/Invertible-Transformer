import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from src.candidates.spectral_context import GramContext, SpectralContext


ROOT = Path(__file__).resolve().parent
SEEDS = (330, 552)
ARMS = ("spectral", "static", "gram", "coupling")
CHANNELS = 8
ADDRESS = 6
TRAIN = 8
LENGTHS = (8, 13)
STEPS = 320
BATCH = 12


class AttentionCoupling(nn.Module):
    def __init__(self, address_width, value_width, hidden=10):
        super().__init__()
        fixed_width = address_width + value_width // 2
        self.qkv = nn.Linear(fixed_width, 3 * hidden)
        self.update = nn.Linear(fixed_width + hidden, value_width)
        nn.init.normal_(self.update.weight, std=0.03)
        nn.init.zeros_(self.update.bias)

    def forward(self, address, value, inverse=False):
        a, b = value.chunk(2, dim=-1)
        fixed = torch.cat((address, a), -1)
        query, key, read = self.qkv(fixed).chunk(3, dim=-1)
        weights = (query @ key.mT / math.sqrt(key.size(-1))).softmax(-1)
        received = weights @ read
        shift, scale = self.update(torch.cat((fixed, received), -1)).chunk(2, dim=-1)
        shift, scale = shift.tanh(), 0.9 * scale.tanh()
        if inverse:
            return torch.cat((a, (b - shift) * (-scale).exp()), -1), -scale.sum((1, 2))
        return torch.cat((a, b * scale.exp() + shift), -1), scale.sum((1, 2))


class AlternatingCoupling(nn.Module):
    def __init__(self, address_width, value_width):
        super().__init__()
        self.layers = nn.ModuleList(AttentionCoupling(address_width, value_width, 4) for _ in range(2))

    def forward(self, address, value, inverse=False):
        if inverse:
            value, first = self.layers[1](address, value.flip((-1,)), True)
            value, second = self.layers[0](address, value.flip((-1,)), True)
            return value, first + second
        value, first = self.layers[0](address, value)
        value, second = self.layers[1](address, value.flip((-1,)))
        return value.flip((-1,)), first + second


def build(arm):
    if arm == "coupling":
        return AlternatingCoupling(ADDRESS, CHANNELS)
    if arm == "gram":
        return GramContext(ADDRESS, CHANNELS, rank=10)
    return SpectralContext(ADDRESS, CHANNELS, heads=2, static=arm == "static")


def teacher_weights():
    rng = torch.Generator().manual_seed(1901)
    query = torch.linalg.qr(torch.randn(ADDRESS, ADDRESS, generator=rng)).Q
    key = torch.linalg.qr(torch.randn(ADDRESS, ADDRESS, generator=rng)).Q
    feature = torch.linalg.qr(torch.randn(CHANNELS, CHANNELS, generator=rng)).Q
    weights = torch.randn(2, CHANNELS, CHANNELS, generator=rng) * 0.3
    return query, key, feature, weights


def teacher(address, weights):
    query, key, feature, selectors = weights
    queries = (address @ query).unflatten(-1, (2, 3)).transpose(1, 2)
    keys = (address @ key).unflatten(-1, (2, 3)).transpose(1, 2)
    scores = (torch.nn.functional.normalize(queries, dim=-1) @ torch.nn.functional.normalize(keys, dim=-1).mT) * 4
    soft = scores.softmax(-1)
    strength = soft - 1 / address.size(1)
    bank = strength.mT @ strength
    features = selectors @ selectors.mT
    combined = torch.einsum("bhij,hcd->bicjd", bank, features)
    dimension = address.size(1) * CHANNELS
    covariance = 0.9 * torch.eye(dimension, dtype=address.dtype) + 1.4 * combined.reshape(-1, dimension, dimension)
    eigen, eigenvectors = torch.linalg.eigh(covariance)
    color = (eigenvectors * eigen.sqrt().unsqueeze(1)) @ eigenvectors.mT
    white = (eigenvectors * eigen.rsqrt().unsqueeze(1)) @ eigenvectors.mT
    return color, white, eigen.log().sum(-1) / 2, feature


def transform(matrix, payload, feature):
    rotated = payload @ feature
    value = (matrix @ rotated.flatten(1).unsqueeze(-1)).reshape_as(payload)
    return value @ feature.mT


def batch(count, length, rng, weights):
    address = torch.randn(count, length, ADDRESS, generator=rng)
    z = torch.randn(count, length, CHANNELS, generator=rng)
    color, white, ld, feature = teacher(address, weights)
    return address, transform(color, z, feature), z, color, white, ld, feature


def nll(z, ld):
    return 0.5 * (z.square().mean((1, 2)) + math.log(2 * math.pi)) - ld / (z.size(1) * z.size(2))


def fit(arm, objective, seed, examples, builder=build):
    torch.manual_seed(seed)
    model = builder(arm)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.006)
    start = time.perf_counter()
    for address, x, z in examples:
        predicted, ld = model(address, x)
        loss = (predicted - z).square().mean() if objective == "paired" else nll(predicted, ld).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, time.perf_counter() - start


def ratio(predicted, target, identity):
    return float((predicted - target).square().sum() / (identity - target).square().sum())


@torch.no_grad()
def evaluate(model, held, seed, length):
    address, x, z, color, white, oracle_ld, feature = held
    independent = torch.randn(z.shape, generator=torch.Generator().manual_seed(seed + 51000 + length))
    inverse_teacher = transform(color, independent, feature)
    predicted, ld = model(address, x)
    recovered, ild = model(address, independent, True)
    return_to_z = model(address, recovered)[0]
    return_to_x = model(address, predicted, True)[0]
    swapped = x.roll(1, dims=1)
    reordered = address.roll(1, dims=1)
    _, changed_white, _, _ = teacher(reordered, teacher_weights())
    reference = transform(white, swapped, feature) - z
    reference_address = transform(changed_white, x, feature) - z
    payload_delta = model(address, swapped)[0] - predicted
    address_delta = model(reordered, x)[0] - predicted
    raw_excess = nll(predicted, ld) - nll(z, -oracle_ld)
    result = dict(forward=ratio(predicted, z, x), inverse=ratio(recovered, inverse_teacher, independent),
                  payload_response=ratio(payload_delta, reference, torch.zeros_like(reference)),
                  address_response=ratio(address_delta, reference_address, torch.zeros_like(reference_address)),
                  sampled_excess_nats_coordinate=float(raw_excess.mean()),
                  sampled_se=float(raw_excess.std(unbiased=True) / math.sqrt(len(raw_excess))),
                  roundtrip=float(max((return_to_x - x).abs().max(), (return_to_z - independent).abs().max())))
    if not isinstance(model, AlternatingCoupling):
        dim = length * CHANNELS
        basis = torch.eye(dim).reshape(dim, length, CHANNELS)
        expectation = []
        for s, covariance_root, ld_teacher in zip(address.split(6), color.split(6), oracle_ld.split(6)):
            count = len(s)
            expanded = s.repeat_interleave(dim, 0)
            responses, l = model(expanded, basis.repeat((count, 1, 1)))
            matrix = responses.reshape(count, dim, dim).mT
            mapped = matrix @ transform(covariance_root.repeat_interleave(dim,0), basis.repeat((count,1,1)), feature).reshape(count,dim,dim).mT
            expected = 0.5 * (mapped.square().sum((1,2)) - dim) - l[::dim] - ld_teacher
            expectation.append(expected)
        result["exact_excess_nats_coordinate"] = float(torch.cat(expectation).mean() / dim)
    with torch.enable_grad():
        fixed = address[:1]
        def partial(donor):
            probe = torch.cat((x[:1,:length//2], donor), 1)
            return model(fixed, probe)[0][:,:length//2]
        data = x[:1,length//2:].requires_grad_()
        derivative = torch.autograd.functional.jacobian(partial, data, vectorize=True)
        singular = torch.linalg.svdvals(derivative.reshape(length//2*CHANNELS, -1))
    result["cut"] = dict(leading=float(singular[0]), above_005=int((singular > 0.05).sum()), values=singular.tolist())
    return result


def run():
    torch.set_num_threads(1)
    weights = teacher_weights()
    held = {length: batch(192, length, torch.Generator().manual_seed(47000 + length), weights) for length in LENGTHS}
    results = []
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed + 100300)
        examples = [batch(BATCH, TRAIN, rng, weights)[:3] for _ in range(STEPS)]
        for objective in ("paired", "likelihood"):
            for arm in ARMS:
                model, elapsed = fit(arm, objective, seed, examples)
                observations = {length: evaluate(model, held[length], seed, length) for length in LENGTHS}
                results.append(dict(seed=seed, arm=arm, objective=objective, train_seconds=elapsed,
                                    parameters=sum(p.numel() for p in model.parameters()), evaluation=observations,
                                    weights={k:v.tolist() for k,v in model.state_dict().items()}))
                print(seed, objective, arm, [(n, round(s["forward"],4), round(s["sampled_excess_nats_coordinate"],5)) for n,s in observations.items()], flush=True)
    (ROOT/"synthetic_results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")


if __name__ == "__main__":
    run()
