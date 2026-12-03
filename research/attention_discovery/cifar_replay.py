import json
from pathlib import Path

import torch

from research.attention_discovery.cifar_data import load
from research.attention_discovery.cifar_fit import ImageFlow, loss
from research.attention_discovery.weight_bundle import run as restore_weights


ROOT=Path(__file__).resolve().parent
COUNT=128


def assigned_model(fit,seal,headwise):
    model=ImageFlow(fit["arm"],seal["coupling_width"],headwise).double()
    with torch.no_grad():
        for name,value in model.named_parameters():
            value.copy_(torch.tensor(fit["weights"][name],dtype=torch.float64))
    return model


def paired(x):
    return dict(mean=float(x.mean()),standard_error=float(x.std(unbiased=True)/len(x)**.5))


def swap_context(module,values):
    address,*rest=values
    address=torch.cat((address[...,:48].roll(1,dims=0),address[...,48:]),-1)
    return (address,*rest)


def remove_widest(model,sample):
    originals=[layer.transport.plans for layer in model.blocks]
    for layer,original in zip(model.blocks,originals):
        layer.transport.plans=lambda *args,original=original,**kwargs:original(*args,**kwargs)[:-1]
    try:
        return torch.cat([loss(model,z) for z in sample.split(16)])
    finally:
        for layer,original in zip(model.blocks,originals):
            layer.transport.plans=original


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    restore_weights()
    raw,meta=load("test")
    noise=torch.rand(raw.shape,generator=torch.Generator().manual_seed(71950))
    results=[]
    for name in ("cifar","cifar_headwise"):
        headwise=name=="cifar_headwise"
        seal=json.loads((ROOT/f"{name}_seal.json").read_text(encoding="utf-8"))
        registered=json.loads((ROOT/f"{name}_results.json").read_text(encoding="utf-8"))
        assert registered["test_metadata"]==meta
        scale=torch.tensor(seal["scale"],dtype=torch.float32)
        center=torch.tensor(seal["center"],dtype=torch.float32)
        sample=((raw[:COUNT].float()+noise[:COUNT]-center)/scale).double()
        correction=scale.log().mean().double()
        for fit,archive in zip(seal["runs"],registered["fits"]):
            model=assigned_model(fit,seal,headwise)
            initial=torch.cat([loss(model,z) for z in sample.split(16)])
            error=float((initial+correction-torch.tensor(archive["individual"][:COUNT],dtype=torch.float64)).abs().max())
            result={k:fit[k] for k in ("seed","arm","budget")} | dict(model=name,archive_error=error)
            if fit["arm"]=="dynamic":
                handles=[b.transport.register_forward_pre_hook(swap_context) for b in model.blocks]
                mismatch=torch.cat([loss(model,z) for z in sample.split(16)])
                for handle in handles:
                    handle.remove()
                dropped=remove_widest(model,sample)
                result.update(batch_mismatch_minus_native=paired(mismatch-initial),widest_bypassed_minus_native=paired(dropped-initial))
                if headwise:
                    for block in model.blocks:
                        block.transport.analytic=True
                    corrected=torch.cat([loss(model,z) for z in sample.split(16)])
                    result["closed_form_difference"]=float((corrected-initial).abs().max())
            results.append(result)
    (ROOT/"cifar_replay.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
    assert max(r["archive_error"] for r in results)<5e-5
    assert max(r.get("closed_form_difference",0) for r in results)<1e-11
    print("All CIFAR fits independently rescored on the fixed 128-image fixture.")


if __name__=="__main__":
    run()
