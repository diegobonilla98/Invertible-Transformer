import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention

from research.attention_discovery.cifar_data import load
from src.candidates.headwise_tiles import HeadwiseTiles
from src.candidates.stable_slot_transport import hyperbolic_stretch
from src.candidates.tiled_resolvent import TileResolvent


ROOT = Path(__file__).resolve().parent
SEEDS = (612,483)
ARMS = ("dynamic","static","coupling")
BATCH = 24
UPDATES = 300
SECONDS = 12
RUN_HEADWISE = False


def image_positions(batch, dtype, device):
    coord = math.pi * torch.arange(4,dtype=dtype,device=device) / 2
    pair = torch.cartesian_prod(coord,coord)
    return torch.cat((pair.sin(),pair.cos()),-1).expand(batch,-1,-1)


class TileBlock(nn.Module):
    def __init__(self, static, headwise=False):
        super().__init__()
        self.chart = nn.Linear(144,48)
        self.motion = nn.Parameter(torch.zeros(48))
        self.location = nn.Linear(52,144)
        operator = HeadwiseTiles if headwise else TileResolvent
        self.transport = operator(52,144,heads=3,radix=4)
        self.static = static
        nn.init.normal_(self.location.weight,std=0.012)
        nn.init.zeros_(self.location.bias)

    def forward(self,x,inverse=False,freeze=False):
        raw,value = x.split((48,144),-1)
        s = raw + 0.3*self.chart(value).tanh()
        gain = 0.35*self.motion.tanh()
        if inverse:
            s,s_ld = hyperbolic_stretch(s,-gain)
            target = s
        else:
            target,s_ld = hyperbolic_stretch(s,gain)
        pos = image_positions(len(x),x.dtype,x.device)
        location = self.location(torch.cat((s,pos),-1))
        if inverse:
            value = value - location
        address = torch.zeros_like(s) if self.static or freeze else s
        value,v_ld = self.transport(torch.cat((address,pos),-1),value,inverse)
        if not inverse:
            value = value + location
        raw = target - 0.3*self.chart(value).tanh()
        return torch.cat((raw,value),-1),s_ld.sum((1,2))+v_ld


class PositionalCoupling(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.qkv = nn.Linear(100,hidden*3)
        self.local = nn.Linear(100+hidden,hidden)
        self.out = nn.Linear(hidden,192)
        nn.init.normal_(self.out.weight,std=0.025)
        nn.init.zeros_(self.out.bias)

    def forward(self,x,inverse=False,freeze=False):
        fixed,value = x.chunk(2,-1)
        context = torch.cat((fixed,image_positions(len(x),x.dtype,x.device)),-1)
        q,k,v = self.qkv(context).chunk(3,-1)
        reading = scaled_dot_product_attention(q[:,None],k[:,None],v[:,None])[:,0]
        shift,scale = self.out(self.local(torch.cat((context,reading),-1)).tanh()).chunk(2,-1)
        scale = .8*scale.tanh()
        if inverse:
            return torch.cat((fixed,(value-shift)*(-scale).exp()),-1),-scale.sum((1,2))
        return torch.cat((fixed,value*scale.exp()+shift),-1),scale.sum((1,2))


def size(model):
    return sum(p.numel() for p in model.parameters())


def matched_width():
    target = size(TileBlock(False))
    return min(range(8,45),key=lambda width:abs(size(PositionalCoupling(width))-target))


class ImageFlow(nn.Module):
    def __init__(self,arm,coupling_width,headwise=False):
        super().__init__()
        generator = torch.Generator().manual_seed(88736)
        order = torch.stack([torch.randperm(192,generator=generator) for _ in range(3)])
        self.register_buffer("order",order)
        self.register_buffer("reverse_order",order.argsort(-1))
        self.blocks = nn.ModuleList(PositionalCoupling(coupling_width) if arm=="coupling" else TileBlock(arm=="static",headwise)
                                    for _ in range(3))
        self.bias = nn.Parameter(torch.zeros(192))
        self.scale = nn.Parameter(torch.zeros(192))

    def forward(self,x,inverse=False,freeze=False):
        logdet = x.new_zeros(len(x)) + 16*self.scale.sum()
        if inverse:
            x = (x-self.bias)*(-self.scale).exp()
            logdet = -logdet
            for index in range(len(self.blocks)-1,-1,-1):
                x,ld = self.blocks[index](x,True,freeze)
                x = x[...,self.reverse_order[index]]
                logdet = logdet+ld
            return x,logdet
        for index,block in enumerate(self.blocks):
            x,ld = block(x[...,self.order[index]],False,freeze)
            logdet = logdet+ld
        return x*self.scale.exp()+self.bias,logdet


def loss(model,x,freeze=False):
    z,ld = model(x,freeze=freeze)
    return 0.5*(math.log(2*math.pi)+z.square().mean((1,2))) - ld/3072


def train(arm,seed,budget,width,raw,center,scale,headwise=False):
    torch.manual_seed(seed)
    model = ImageFlow(arm,width,headwise)
    optimizer = torch.optim.Adam(model.parameters(),lr=0.0015)
    rng = torch.Generator().manual_seed(seed+50001)
    with torch.no_grad():
        loss(model,(raw[:BATCH].float()+0.5-center)/scale)
    updates = 0
    started = time.perf_counter()
    while (updates<UPDATES if budget=="updates" else time.perf_counter()-started<SECONDS):
        sample = raw[torch.randint(len(raw),(BATCH,),generator=rng)].float()
        x = (sample+torch.rand(sample.shape,generator=rng)-center)/scale
        optimizer.zero_grad(set_to_none=True)
        loss(model,x).mean().backward()
        optimizer.step()
        updates += 1
    return model,updates,time.perf_counter()-started


@torch.no_grad()
def evaluate(model,held,scale,active):
    nll = torch.cat([loss(model,b) for b in held.split(32)]).double()+scale.log().mean().double()
    result = dict(mean=float(nll.mean()),individual=nll.tolist())
    if active:
        freeze = torch.cat([loss(model,b,True) for b in held.split(32)]).double()+scale.log().mean().double()
        result.update(frozen_minus_active=float((freeze-nll).mean()), individual_frozen=freeze.tolist())
        first = model.blocks[0].transport
        block = held[:1,...,model.order[0]]
        raw,value = block.split((48,144),-1)
        s = raw + .3*model.blocks[0].chart(value).tanh()
        pos = image_positions(1,s.dtype,s.device)
        addr = torch.cat((s,pos),-1)
        dim = 16*144
        donor_index = torch.arange(dim//2,dim//2+144)
        payload = torch.eye(dim)[donor_index].reshape(-1,16,144)
        responses = []
        for part in payload.split(24):
            y,_ = first(addr.expand(len(part),-1,-1),part)
            responses.append(y[:,:8].reshape(len(part),-1))
        singular = torch.linalg.svdvals(torch.cat(responses))
        result["one_donor_to_half_cut"] = dict(leading=float(singular[0]),above_005=int((singular>.05).sum()))
    independent = torch.randn(held[:BATCH].shape,generator=torch.Generator().manual_seed(8607))
    closure = {}
    for mode,x in ((False,held[:BATCH]),(True,independent)):
        y,ld = model(x,mode)
        back,ild = model(y,not mode)
        timings = []
        for _ in range(7):
            start = time.perf_counter()
            model(x,mode)
            timings.append(1000*(time.perf_counter()-start))
        closure["inverse" if mode else "forward"] = dict(state=float((x-back).abs().max()),
                    logdet=float((ld+ild).abs().max()), CPU_ms=statistics.median(timings))
    result["directional"] = closure
    return result


def run(headwise=False):
    torch.set_num_threads(1)
    raw, train_metadata = load("train")
    count = len(raw)
    total = torch.zeros(16,192,dtype=torch.float64)
    second = torch.zeros(16,192,dtype=torch.float64)
    for part in raw.split(1000):
        total += part.sum(0,dtype=torch.float64)
        second += part.double().square().sum(0)
    center = total/count+0.5
    scale = ((second/count-(center-.5).square()).mean(0)+1/12).sqrt().clamp_min(.3)
    center,scale = center.float(),scale.float()
    width = matched_width()
    records = []
    kinds = ("dynamic","static") if headwise else ARMS
    prefix = "cifar_headwise" if headwise else "cifar"
    for seed in SEEDS:
        for budget in ("updates","time"):
            for arm in (kinds if seed==SEEDS[0] else tuple(reversed(kinds))):
                model,updates,elapsed = train(arm,seed,budget,width,raw,center,scale,headwise)
                weights = {k:v.tolist() for k,v in model.named_parameters()}
                records.append(dict(seed=seed,arm=arm,budget=budget,parameters=size(model),
                                    updates=updates,seconds=elapsed,weights=weights))
                print("trained",seed,budget,arm,updates,round(elapsed,2),flush=True)
    seal = dict(protocol_sha256=hashlib.sha256((ROOT/f"{prefix}_protocol.md").read_bytes()).hexdigest(),
                train_metadata=train_metadata,coupling_width=width,center=center.tolist(),scale=scale.tolist(),
                torch=str(torch.__version__),runs=records)
    path = ROOT/f"{prefix}_seal.json"
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(seal,separators=(",",":"),allow_nan=False),encoding="utf-8")
    temporary.replace(path)
    if headwise:
        deadline = time.monotonic()+300
        while not (ROOT/"cifar_seal.json").exists():
            if time.monotonic()>=deadline:
                raise TimeoutError("Original comparator is not sealed. Fitted headwise weights are preserved.")
            time.sleep(2)
    test,test_metadata = load("test")
    held = (test.float()+torch.rand(test.shape,generator=torch.Generator().manual_seed(71950))-center)/scale
    results = []
    for fit in records:
        model = ImageFlow(fit["arm"],width,headwise)
        with torch.no_grad():
            for name,p in model.named_parameters():
                p.copy_(torch.tensor(fit["weights"][name]))
        metrics = evaluate(model,held,scale,fit["arm"]=="dynamic")
        results.append({k:v for k,v in fit.items() if k!="weights"} | metrics)
        print("evaluated",fit["seed"],fit["budget"],fit["arm"],metrics["mean"],flush=True)
    data = dict(test_metadata=test_metadata,seal_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),fits=results)
    (ROOT/f"{prefix}_results.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run(headwise=RUN_HEADWISE)
