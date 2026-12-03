import io
import json
import statistics
import zipfile
from pathlib import Path

import torch

from research.attention_discovery.cifar_data import load
from research.attention_discovery.cifar_fit import image_positions,loss
from research.directional_attention.cifar import CALIBRATION,CHECKPOINT,OUTPUT,build,decode_fresh,fingerprint


ROOT=Path(__file__).resolve().parent


def matrix(operator,address,source,targets):
    features=operator.base.numel()
    payload=torch.zeros(features,16,features,dtype=address.dtype)
    payload[:,source]=torch.eye(features,dtype=address.dtype)
    response=[]
    for batch in payload.split(24):
        response.append(operator(address.expand(len(batch),-1,-1),batch)[0][:,targets])
    return torch.cat(response).flatten(1).mT


def nll(model,held):
    return torch.cat([loss(model,part) for part in held.split(16)])


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    results=json.loads(OUTPUT.read_text(encoding="utf-8"))
    raw,_=decode_fresh(results["seal_sha256"])
    data=json.loads(CALIBRATION.read_text(encoding="utf-8"))
    assert fingerprint(CALIBRATION.read_bytes())==results["calibration_sha256"]
    center,scale=torch.tensor(data["center"]),torch.tensor(data["scale"])
    jitter=torch.rand(raw.shape,generator=torch.Generator().manual_seed(919037))
    sample=((raw[:128].float()+jitter[:128]-center)/scale).double()
    training,_=load("train")
    rng=torch.Generator().manual_seed(739152)
    chosen=training[torch.randperm(len(training),generator=rng)[:512]].float()
    del training
    train_sample=((chosen+torch.rand(chosen.shape,generator=rng)-center)/scale).double()
    records=[]
    with zipfile.ZipFile(CHECKPOINT) as archive:
        manifest=json.loads(archive.read("manifest.json"))
        for fit in results["runs"]:
            arm=fit["arm"]
            if fit["steps"]!=900 or arm=="coupling":
                continue
            model=build(arm,manifest["coupling_width"]).double()
            payload=archive.read(fit["weight_name"])
            assert fingerprint(payload)==fit["weight_sha256"]
            model.load_state_dict(torch.load(io.BytesIO(payload),weights_only=True))
            original=nll(model,sample)
            error=float((original+float(scale.log().mean())-torch.tensor(fit["individual"][:128],dtype=torch.float64)).abs().max())
            block=model.blocks[0]
            x=sample[:8,...,model.order[0]]
            raw,value=x.split((48,144),-1)
            ctx=raw+.3*block.chart(value).tanh()
            if block.static:
                ctx=torch.zeros_like(ctx)
            addr=torch.cat((ctx,image_positions(len(ctx),ctx.dtype,ctx.device)),-1)
            measurements=[]
            for matched,foreign in zip(addr.split(1),addr.roll(1,dims=0).split(1)):
                native=matrix(block.transport,matched,15,slice(0,8))
                swapped=matrix(block.transport,foreign,15,slice(0,8))
                reverse=matrix(block.transport,matched,0,slice(15,16))
                address_delta=torch.linalg.svdvals(native-swapped)
                direction_delta=torch.linalg.svdvals(native[:144]-reverse.mT)
                row=dict(delta_leading=float(address_delta[0]),delta_modes_above_005=int((address_delta>.05).sum()),
                         corner_nonreciprocity=float(direction_delta[0]))
                if arm.startswith("directional"):
                    baseline=block.transport(matched,value[:1])[1]
                    block.transport.balance_mean=True
                    alternative=block.transport(matched,value[:1])[1]
                    block.transport.balance_mean=False
                    row["frozen_logdet_difference"]=float((baseline-alternative).abs().max())
                measurements.append(row)
            record=dict(arm=arm,seed=fit["seed"],fp64_replay_error=error,cut_interventions=measurements,
                        training_subsample_nll=float(nll(model,train_sample).mean())+float(scale.log().mean()),
                        fitted_stage_strengths=[layer.transport.strength.sigmoid().tolist() for layer in model.blocks],
                        cut_delta_median=statistics.median(r["delta_leading"] for r in measurements))
            if arm.startswith("directional"):
                for layer in model.blocks:
                    layer.transport.balance_mean=True
                shifts=nll(model,sample)-original
                record["mean_balanced_minus_native_nll"]=float(shifts.mean())
            records.append(record)
            print(arm,fit["seed"],record["cut_delta_median"],record.get("mean_balanced_minus_native_nll"),flush=True)
    assert all(r["fp64_replay_error"]<1e-5 for r in records)
    assert all(v.get("frozen_logdet_difference",0)<1e-10 for r in records for v in r["cut_interventions"])
    (ROOT/"mean_replay.json").write_text(json.dumps(records,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run()
