import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import sklearn
import torch
from sklearn.datasets import load_digits
from torch import nn

from src.candidates.addressed_matern import AddressedMatern


DIRECTORY = Path(__file__).resolve().parent
SEEDS = (317, 719)
MODELS = ("matern", "constant", "coupling", "shell")
UPDATES = 160
SECONDS = 6
BATCH = 32


class AttentionCoupling(nn.Module):
    def __init__(self):
        super().__init__()
        self.qk = nn.Parameter(torch.randn(4, 2) * 0.3)
        self.coefficients = nn.Parameter(torch.randn(4, 4) * 0.05)
        self.offset = nn.Parameter(torch.zeros(()))

    def forward(self, x, inverse=False):
        address, payload = x.chunk(2, dim=-1)
        q, k = (address @ self.qk).split(1, dim=-1)
        value = (q @ k.mT).softmax(-1) @ address
        a, b, c, d = self.coefficients.unbind(0)
        scale = (a * value + b * address + self.offset).tanh()
        shift = c * value + d * address
        if inverse:
            target = (payload - shift) * (-scale).exp()
            return torch.cat((address, target), -1), -scale.sum((1, 2))
        target = payload * scale.exp() + shift
        return torch.cat((address, target), -1), scale.sum((1, 2))


class DigitFlow(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(8, 8))
        self.logscale = nn.Parameter(torch.zeros(8, 8))
        self.layers = nn.ModuleList()
        rotations = torch.linalg.qr(torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(410))).Q
        rotations = rotations.double()
        self.register_buffer("rotations", rotations)
        self.register_buffer("reverse_rotations", torch.linalg.inv(rotations))
        self.register_buffer("rotation_logdet", torch.linalg.slogdet(rotations).logabsdet.sum())
        if kind != "shell":
            for _ in range(3):
                self.layers.append(AttentionCoupling() if kind == "coupling" else AddressedMatern(8, kind == "constant"))

    def forward(self, x, inverse=False):
        fixed_logdet = (x.size(1) * self.rotation_logdet).to(x.dtype)
        logdet = x.new_zeros(len(x))
        if inverse:
            x = (x - self.bias) * (-self.logscale).exp()
            logdet = logdet - self.logscale.sum()
            for index in reversed(range(len(self.rotations))):
                if self.layers:
                    x, ld = self.layers[index](x, inverse=True)
                    logdet = logdet + ld
                x = x @ self.reverse_rotations[index].to(x.dtype)
            return x, logdet - fixed_logdet
        for index, rotation in enumerate(self.rotations):
            x = x @ rotation.to(x.dtype)
            if self.layers:
                x, ld = self.layers[index](x)
                logdet = logdet + ld
        return x * self.logscale.exp() + self.bias, logdet + self.logscale.sum() + fixed_logdet


def scores(model, x, correction):
    z, logdet = model(x)
    return 0.5 * (z.square() + math.log(2 * math.pi)).mean((1, 2)) - logdet / 64 + correction


def fit(kind, seed, budget, train, held, center, scale):
    torch.manual_seed(seed)
    model = DigitFlow(kind)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed + 810)
    correction = scale.log().mean()
    steps = 0
    with torch.no_grad():
        scores(model, held[:BATCH], correction)
    started = time.perf_counter()
    while (steps < UPDATES if budget == "updates" else time.perf_counter() - started < SECONDS):
        clean = train[torch.randint(len(train), (BATCH,), generator=generator)]
        jitter = torch.rand(clean.shape, generator=generator)
        batch = (clean + jitter - center) / scale
        optimizer.zero_grad(set_to_none=True)
        scores(model, batch, correction).mean().backward()
        optimizer.step()
        steps += 1
    elapsed = time.perf_counter() - started
    with torch.no_grad():
        nll = torch.cat([scores(model, b, correction) for b in held.split(64)])
        sample = held[:BATCH]
        latent = torch.randn(sample.shape, generator=torch.Generator().manual_seed(9001))
        y, ld = model(sample)
        recovered, ild = model(y, inverse=True)
        independent, inverse_ld = model(latent, inverse=True)
        returned, forward_ld = model(independent)
        errors = [(sample - recovered).abs().max(), (latent - returned).abs().max(), (ld + ild).abs().max(), (inverse_ld + forward_ld).abs().max()]
        latency = {}
        for inverse in (False, True):
            times = []
            for _ in range(11):
                start = time.perf_counter()
                model(sample, inverse=inverse)
                times.append(1000 * (time.perf_counter() - start))
            latency["inverse" if inverse else "forward"] = statistics.median(times)
    return dict(model=kind, seed=seed, budget=budget, updates=steps, seconds=elapsed,
                parameters=sum(p.numel() for p in model.parameters()), nats_pixel=nll.mean().item(),
                composition_and_ld_max=[float(v) for v in errors], batch32_ms=latency,
                held_nll=nll.tolist(), weights={k:v.tolist() for k,v in model.named_parameters()})


def run():
    torch.set_num_threads(1)
    raw = torch.from_numpy(load_digits().images).float()
    split = torch.randperm(len(raw), generator=torch.Generator().manual_seed(62017))
    count = int(0.7 * len(raw))
    train, test = raw[split[:count]], raw[split[count:]]
    center = train.mean(0) + 0.5
    scale = (train.var(0, unbiased=False) + 1 / 12).sqrt().clamp_min(0.3)
    held = (test + torch.rand(test.shape, generator=torch.Generator().manual_seed(62018)) - center) / scale
    records = []
    for seed in SEEDS:
        for budget in ("updates", "time"):
            for kind in (MODELS if seed == SEEDS[0] else tuple(reversed(MODELS))):
                result = fit(kind, seed, budget, train, held, center, scale)
                print(seed, budget, kind, result["updates"], result["nats_pixel"], flush=True)
                records.append(result)
    result = dict(torch=str(torch.__version__), sklearn=sklearn.__version__,
                  sha256_images=hashlib.sha256(raw.numpy().tobytes()).hexdigest(), train=len(train),
                  held=len(test), split_sha256=hashlib.sha256(split.numpy().tobytes()).hexdigest(),
                  runs=records)
    (DIRECTORY / "digit_results_corrected_rerun.json").write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    run()
