import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from research.generative_flow.coarse_read_trial import CONFIG,plans
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_evaluate import component_rows
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=512
GAUSSIAN_COUNT=256
GAUSSIAN_SEED=942303


@contextmanager
def intervention(model,kind):
    handles=[]
    for block in model.pyramid.coarse.blocks:
        def substitute(module,args,block=block):
            statistic,weights=args
            if kind=="position":
                pos=statistic[...,block.address:]
                zeros=torch.zeros_like(statistic[...,:block.address])
                weights=next(block.transport.attention_tiles(torch.cat((zeros,pos),-1)))[-1][:,0]
            else:
                weights=torch.full_like(weights,1/weights.size(-1))
            return statistic,weights
        handles.append(block.context_read.register_forward_pre_hook(substitute))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def score(flow,held):
    return torch.cat([bits_per_dimension(*flow.encode(batch)) for batch in held.split(32)]).double()+ENDPOINT_CORRECTION_BPD


def foreground(flow,z):
    images=torch.cat([flow.decode(batch)[0] for batch in z.split(16)])
    return torch.from_numpy(component_rows(images)[:,1])


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    data,sha=source(CONFIG.dataset)
    held=data[partitions(CONFIG.dataset)["validation"][:COUNT]]
    held=noise_like(held,torch.Generator().manual_seed(486191),"cpu")
    del data
    attention_run=plans()[0][1]
    files=sorted((RUNS/attention_run.name).glob("[0-9]*.pt"))
    if not files:
        raise FileNotFoundError("The attention fork has no saved checkpoint.")
    path=files[-1]
    model,saved=restore_model(path,"cpu")
    assert saved["source_sha256"]==sha
    gaussian=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    native=score(model,held)
    original=foreground(model,gaussian)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    report=dict(step=saved["step"],sha256=digest,validation_count=COUNT,gaussian_count=GAUSSIAN_COUNT,
                gaussian_seed=GAUSSIAN_SEED,native_bpd=describe(native),native_foreground=describe(original),ablation={})
    for kind in ("position","uniform"):
        with intervention(model,kind):
            result=score(model,held)
            generated=foreground(model,gaussian)
        report["ablation"][kind]=dict(delta_bpd=describe(result-native),delta_foreground=describe(generated-original))
    (ROOT/"coarse_read_ablation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
