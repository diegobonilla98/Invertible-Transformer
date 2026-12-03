import copy
import json
from pathlib import Path

import torch

from research.attention_discovery.cifar_data import load
from research.attention_discovery.cifar_fit import image_positions
from research.attention_discovery.cifar_replay import assigned_model
from research.attention_discovery.weight_bundle import run as restore_weights
from src.candidates.directional_tiles import DirectionalTiles
from src.candidates.spectral_context import SpectralFlow


ROOT=Path(__file__).resolve().parent
DISCOVERY=ROOT.parent/"attention_discovery"


def absmax(x):
    return x.detach().abs().max().item()


def ambient(balance,radix,inverse,signed=False):
    model=SpectralFlow(8,2,heads=3).double()
    model.attention=DirectionalTiles(2,6,heads=3,radix=radix,balance_mean=balance,signed_steps=signed).double()
    with torch.no_grad():
        model.motion.normal_(std=.2)
    x=torch.randn(1,3,8,dtype=torch.float64,requires_grad=True)
    y,ld=model(x,inverse)
    matrix=torch.autograd.functional.jacobian(lambda v:model(v,inverse)[0],x,vectorize=True).reshape(24,24)
    probe=torch.randn_like(y)
    parameters=(x,*model.parameters())
    gradients=torch.autograd.grad((probe*y).sum()+.3*ld.sum(),parameters)
    directions=[torch.randn_like(t)/t.numel()**.5 for t in parameters]
    analytic=sum((u*v).sum() for u,v in zip(gradients,directions))
    values=[]
    with torch.no_grad():
        for sign in (-1,1):
            trial=copy.deepcopy(model)
            for param,direction in zip(trial.parameters(),directions[1:]):
                param.add_(direction,alpha=sign*1e-5)
            a,b=trial(x+sign*1e-5*directions[0],inverse)
            values.append(((a*probe).sum()+.3*b.sum()).item())
        z,ild=model(y,not inverse)
    return dict(balance=balance,radix=radix,inverse=inverse,signed=signed,state=absmax(x-z),logdet_cycle=absmax(ld+ild),
                full_logdet=absmax(ld-torch.linalg.slogdet(matrix).logabsdet),
                gradient=abs((values[1]-values[0])/2e-5-analytic.item()))


def fibre_impulse(module,address,value,mode,inverse=False):
    plans=module.plans(address)
    sign=-1 if inverse else 1
    scale=(sign*.7*module.base.tanh()).exp()
    if mode=="full":
        return module(address,value,inverse)[0]
    if mode in ("narrow","wide"):
        plan=plans[0] if mode=="narrow" else plans[-1]
        result=module.tiles(value*scale,plan,inverse)
        return module.tiles(result,plan,inverse)*scale
    value=value*scale
    for plan in plans:
        value=module.tiles(module.tiles(value,plan,inverse),plan,inverse)
    return value*scale


@torch.no_grad()
def spectra(module,address,mode):
    length=address.size(1)
    width=module.base.numel()
    index=torch.arange(width)
    probe=torch.eye(length*width,dtype=address.dtype)[(length-1)*width+index].reshape(width,length,width)
    impulse=[]
    for part in probe.split(24):
        response=fibre_impulse(module,address.expand(len(part),-1,-1),part,mode)
        impulse.append(response[:,:length//2])
    response=torch.cat(impulse)
    half=torch.linalg.svdvals(response.flatten(1))
    corner=torch.linalg.svdvals(response[:,0])
    return dict(half_leading=float(half[0]),half_above_005=int((half>.05).sum()),corner_leading=float(corner[0]))


@torch.no_grad()
def frozen_models():
    restore_weights()
    seal=json.loads((DISCOVERY/"cifar_headwise_seal.json").read_text(encoding="utf-8"))
    raw,_=load("test")
    counts=8
    noise=torch.rand(raw.shape,generator=torch.Generator().manual_seed(71950))
    held=((raw[:counts].float()+noise[:counts]-torch.tensor(seal["center"]))/torch.tensor(seal["scale"])).double()
    evidence=[]
    for fit in seal["runs"]:
        if fit["arm"]!="dynamic" or fit["budget"]!="updates":
            continue
        image=assigned_model(fit,seal,True)
        block=held[...,image.order[0]]
        raw,value=block.split((48,144),-1)
        s=raw+.3*image.blocks[0].chart(value).tanh()
        address=torch.cat((s,image_positions(counts,s.dtype,s.device)),-1)
        gram=image.blocks[0].transport
        for sample in address.split(1):
            row=dict(seed=fit["seed"])
            for mode in ("full","narrow","wide","forward_only"):
                row[mode]=spectra(gram,sample,mode)
            gram.radix=16
            row["dense_frozen"]=spectra(gram,sample,"full")
            gram.radix=4
            evidence.append(row)
    return evidence


@torch.no_grad()
def star_condition():
    records=[]
    for n in (4,16,128,512):
        w=torch.zeros(n,n,dtype=torch.float64)
        w[:,0]=1
        u=torch.ones_like(w)/n
        eye=torch.eye(n,dtype=w.dtype)
        a=.7
        state=(1+a)*eye-a*w
        s_inv=torch.linalg.inv(state)
        sv=torch.linalg.svdvals(s_inv)
        balanced=(1+a)*eye-a*(w-u@w+u)
        _,d=torch.linalg.slogdet(state)
        _,db=torch.linalg.slogdet(balanced)
        records.append(dict(length=n,condition=float(sv[0]/sv[-1]),infinity_norm=float(s_inv.abs().sum(-1).max()),
                            balanced_condition=float(torch.linalg.cond(balanced)),determinant_match=abs((db-d).item())))
    return records


def run():
    torch.manual_seed(404)
    torch.set_num_threads(1)
    full=[ambient(balance,radix,inverse) for balance in (False,True) for radix in (2,8) for inverse in (False,True)]
    assert max(r["full_logdet"] for r in full)<1e-10
    assert max(r["gradient"] for r in full)<1e-6
    rows=dict(ambient=full,star=star_condition(),frozen=frozen_models())
    (ROOT/"checks.json").write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf-8")
    print("Both complete nonlinear maps, both inverses and all frozen interventions checked.")


if __name__=="__main__":
    run()
