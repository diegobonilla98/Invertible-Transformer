import json
import statistics
import time
from pathlib import Path

import torch
from sklearn.datasets import load_digits
from torch import nn

from research.independent_audit.digit_pilot import AttentionCoupling, BATCH, DigitFlow, SECONDS, SEEDS, UPDATES, scores
from src.candidates.stable_slot_transport import StableSlotFlow


DIRECTORY = Path(__file__).resolve().parent


class FullValueCoupling(AttentionCoupling):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.eye(4) + 0.02 * torch.randn(4,4))

    def forward(self, x, inverse=False):
        address, payload = x.chunk(2,dim=-1)
        q,k = (address @ self.qk).split(1,dim=-1)
        value = (q @ k.mT).softmax(-1) @ (address @ self.mix)
        a,b,c,d = self.coefficients.unbind(0)
        scale = (a * value + b * address + self.offset).tanh()
        shift = c * value + d * address
        if inverse:
            return torch.cat((address,(payload-shift)*(-scale).exp()),dim=-1), -scale.sum((1,2))
        return torch.cat((address,payload*scale.exp()+shift),dim=-1), scale.sum((1,2))


def build(kind):
    model = DigitFlow("shell")
    for _ in range(3):
        model.layers.append(FullValueCoupling() if kind=="coupling" else StableSlotFlow(8,3,6 if kind=="wide_grid" else 1))
    return model


def evaluate(model,held,correction):
    with torch.no_grad():
        losses = torch.cat([scores(model,x,correction) for x in held.split(64)])
        sample = held[:BATCH]
        independent = torch.randn(sample.shape,generator=torch.Generator().manual_seed(483),dtype=sample.dtype)
        checks = []
        time_ms = []
        for inverse,x in ((False,sample),(True,independent)):
            y,ld = model(x,inverse)
            back,bd = model(y,not inverse)
            checks.append([float((x-back).abs().max()),float((ld+bd).abs().max())])
            latency = []
            for _ in range(11):
                start = time.perf_counter()
                model(x,inverse)
                latency.append(1000*(time.perf_counter()-start))
            time_ms.append(statistics.median(latency))
        return dict(nll=float(losses.mean()),closure=checks,batch32_ms=time_ms)


def run():
    torch.set_num_threads(1)
    raw = torch.from_numpy(load_digits().images).float()
    indices = torch.randperm(len(raw),generator=torch.Generator().manual_seed(62017))
    train,test = raw[indices[:1257]],raw[indices[1257:]]
    center = train.mean(0)+0.5
    scale = (train.var(0,unbiased=False)+1/12).sqrt().clamp_min(0.3)
    held = (test+torch.rand(test.shape,generator=torch.Generator().manual_seed(62018))-center)/scale
    correction = scale.log().mean()
    archive = json.loads((DIRECTORY/"digit_results.json").read_text(encoding="utf-8"))
    replays = []
    for arm in archive["runs"]:
        model = DigitFlow(arm["model"]).double()
        with torch.no_grad():
            for key,parameter in model.named_parameters():
                parameter.copy_(torch.tensor(arm["weights"][key],dtype=torch.float64))
        metrics = evaluate(model,held.double(),correction.double())
        replays.append(dict(model=arm["model"],seed=arm["seed"],budget=arm["budget"],archived=arm["nats_pixel"],**metrics))
    records = []
    for seed in SEEDS:
        for budget in ("updates","time"):
            choices = ("wide_grid","close_grid","coupling")
            for kind in (choices if seed==SEEDS[0] else reversed(choices)):
                torch.manual_seed(seed)
                model = build(kind)
                optimizer = torch.optim.Adam(model.parameters(),lr=0.003)
                generator = torch.Generator().manual_seed(seed+810)
                with torch.no_grad():
                    model(held[:BATCH])
                steps = 0
                start = time.perf_counter()
                while (steps<UPDATES if budget=="updates" else time.perf_counter()-start<SECONDS):
                    clean = train[torch.randint(len(train),(BATCH,),generator=generator)]
                    batch = (clean+torch.rand(clean.shape,generator=generator)-center)/scale
                    optimizer.zero_grad(set_to_none=True)
                    scores(model,batch,correction).mean().backward()
                    optimizer.step()
                    steps += 1
                elapsed = time.perf_counter()-start
                metrics = evaluate(model,held,correction)
                print(seed,budget,kind,steps,metrics["nll"],flush=True)
                records.append(dict(seed=seed,budget=budget,model=kind,steps=steps,seconds=elapsed,
                                    parameters=sum(p.numel() for p in model.parameters()),**metrics,
                                    weights={k:v.tolist() for k,v in model.named_parameters()}))
    (DIRECTORY/"slot_digit_results.json").write_text(json.dumps(dict(runs=records,corrected_replay=replays),indent=1,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run()
