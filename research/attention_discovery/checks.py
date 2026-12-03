import copy
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from src.candidates.headwise_tiles import HeadwiseTiles
from src.candidates.projective_tiles import ProjectiveTiles
from src.candidates.spectral_context import SpectralContext, SpectralFlow
from src.candidates.tiled_resolvent import TileResolvent


ROOT=Path(__file__).resolve().parent


def maximum(value):
    return value.detach().abs().max().item()


def full_flow(kind):
    model=SpectralFlow(8,2,heads=3).double()
    if kind!="spectral":
        if kind=="closed_form":
            model.attention=HeadwiseTiles(2,6,heads=3,radix=4,analytic=True).double()
        else:
            model.attention={"tiled":TileResolvent,"headwise":HeadwiseTiles,"projective":ProjectiveTiles}[kind](2,6,heads=3,radix=2).double()
    with torch.no_grad():
        model.motion.normal_(std=0.25)
    return model


def ambient(kind,inverse):
    model=full_flow(kind)
    x=torch.randn(1,3,8,dtype=torch.float64,requires_grad=True)
    y,ld=model(x,inverse)
    probe=torch.randn_like(y)
    target=(y*probe).sum()+0.11*ld.sum()
    jac=torch.autograd.functional.jacobian(lambda v:model(v,inverse)[0],x,vectorize=True).reshape(x.numel(),x.numel())
    auto=torch.linalg.slogdet(jac)
    args=(x,*model.parameters())
    direction=[torch.randn_like(t)/t.numel()**0.5 for t in args]
    deriv=torch.autograd.grad(target,args)
    ad=sum((u*v).sum() for u,v in zip(deriv,direction))
    values=[]
    with torch.no_grad():
        for sign in (-1,1):
            trial=copy.deepcopy(model)
            for p,d in zip(trial.parameters(),direction[1:]):
                p.add_(d,alpha=sign*1e-5)
            zz,ll=trial(x+sign*1e-5*direction[0],inverse)
            values.append(((zz*probe).sum()+0.11*ll.sum()).item())
        z,ild=model(y,not inverse)
    return dict(model=kind,inverse=inverse,sign=float(auto.sign),logdet=maximum(ld-auto.logabsdet),
                state_roundtrip=maximum(x-z),logdet_roundtrip=maximum(ld+ild),
                joint_directional_fd=abs(ad.item()-(values[1]-values[0])/2e-5))


def reach():
    torch.manual_seed(55)
    rows=[]
    for kind in (TileResolvent,HeadwiseTiles):
        model=kind(2,48,heads=3,radix=2).double()
        address=torch.tensor([[[-1.0,0.0],[1.0,0.0]]],dtype=torch.float64)
        with torch.no_grad():
            if kind is TileResolvent:
                weights=model.query_key.weight.view(2,3,3,-1)
            else:
                weights=model.query_key.weight.view(2,3,4,-1)
            weights.zero_()
            weights[...,0]=1.7
            model.query_key.bias.zero_()
            model.strength.fill_(1)
        donor=torch.randn(1,1,48,dtype=torch.float64)
        zeros=torch.zeros_like(donor)
        positive=model(address,torch.cat((zeros,donor),1))[0][:,0]
        negative=model(address,torch.cat((zeros,-donor),1))[0][:,0]
        derivative=torch.autograd.functional.jacobian(lambda v:model(address,torch.cat((zeros,v),1))[0][:,0],donor,vectorize=True)
        singular=torch.linalg.svdvals(derivative.reshape(48,48))
        rows.append(dict(model=kind.__name__,above_005=int((singular>.05).sum()),minimum=float(singular[-1]),
                         largest=float(singular[0]),signed_difference=float((positive-negative).detach().norm()/donor.norm()),
                         spectrum=singular.tolist()))
    return rows


def stress_projective():
    model=ProjectiveTiles(2,6,heads=3,radix=2).float()
    address=torch.randn(1,3,2,requires_grad=True)
    rows=[]
    for magnitude in (0.,0.4,1e3,1e20,1e35):
        x=(torch.randn(1,3,6)*magnitude).requires_grad_()
        output,ld=model(address,x)
        recovered,ild=model(address,output,True)
        derivatives=torch.autograd.grad(output.mean()+ld.sum(),(x,address))
        rows.append(dict(magnitude=magnitude,finite=bool(torch.isfinite(output).all() and torch.isfinite(ld).all()
                       and all(torch.isfinite(g).all() for g in derivatives)),
                         state_scaled_error=maximum((recovered-x)/max(1.,magnitude)),logdet_cycle=maximum(ld+ild)))
    return rows


def storage(spectral_budget):
    models=[full_flow("headwise").float().eval() for _ in range(24)]
    for model in models:
        model.attention.spectral_budget=spectral_budget
    x=torch.randn(2,31,8)
    rows=[]
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        for inverse in (False,True):
            order=list(reversed(models)) if inverse else models
            state=x.to(dtype).float()
            source=state
            total=torch.zeros(len(x))
            step=0
            failure=None
            for action, sequence in ((inverse,order),(not inverse,reversed(order))):
                for layer in sequence:
                    state,ld=layer(state,action)
                    state=state.to(dtype).float()
                    total+=ld
                    step+=1
                    if not torch.isfinite(state).all():
                        failure=dict(step=step,max_finite=maximum(state[torch.isfinite(state)]))
                        break
                if failure is not None:
                    break
            rows.append(dict(storage=str(dtype),inverse_first=inverse,spectral_budget=spectral_budget,failure=failure,
                             relative_l2=float((state-source).norm()/source.norm()) if failure is None else None,
                             max_logdet_cycle=maximum(total) if failure is None else None))
    return rows


def gpu_profile():
    device="cuda"
    records=[]
    for length in (32,128,512,1024):
        for name,kind in (("spectral",SpectralContext),("tiled",TileResolvent),("headwise",HeadwiseTiles),
                          ("closed_form",HeadwiseTiles),("sdpa",None)):
            a=torch.randn(2,length,24,device=device)
            v=torch.randn(2,length,72,device=device)
            if name=="closed_form":
                model=kind(24,72,heads=3,analytic=True).to(device)
            else:
                model=kind(24,72,heads=3).to(device) if kind else None
            for inverse in ((False,True) if model else (False,)):
                times=[]
                peaks=[]
                for index in range(9):
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    before=torch.cuda.memory_allocated()
                    start=time.perf_counter()
                    if model:
                        z,ld=model(a,v,inverse)
                    else:
                        z=scaled_dot_product_attention(a.reshape(2,length,3,8).transpose(1,2),
                            a.reshape(2,length,3,8).transpose(1,2),v.reshape(2,length,3,24).transpose(1,2))
                    torch.cuda.synchronize()
                    if index>=3:
                        times.append((time.perf_counter()-start)*1000)
                        peaks.append((torch.cuda.max_memory_allocated()-before)/2**20)
                    del z
                    if model:
                        del ld
                records.append(dict(length=length,operator=name,inverse=inverse,
                                    median_ms=statistics.median(times),additional_MiB=max(peaks)))
    return dict(device=torch.cuda.get_device_name(),records=records)


def run():
    torch.manual_seed(17483)
    torch.set_num_threads(1)
    checks=[ambient(kind,inverse) for kind in ("spectral","tiled","headwise","projective","closed_form") for inverse in (False,True)]
    witness=reach()
    stress=stress_projective()
    with torch.no_grad():
        state=torch.random.get_rng_state()
        depth=storage(None)
        torch.random.set_rng_state(state)
        depth.extend(storage(1.5/24))
        timing=gpu_profile()
    result=dict(torch=str(torch.__version__),ambient=checks,witness=witness,projective=stress,depth24=depth,cuda=timing)
    (ROOT/"checks.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    assert all(r["logdet"]<1e-10 and r["joint_directional_fd"]<1e-6 for r in checks)
    assert witness[0]["above_005"]<=3 and witness[1]["above_005"]==48
    assert all(r["finite"] for r in stress)
    print(max(r["logdet"] for r in checks),[(r["model"],r["above_005"]) for r in witness],flush=True)


if __name__=="__main__":
    run()
