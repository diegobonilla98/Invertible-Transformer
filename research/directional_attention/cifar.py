import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from research.attention_discovery.cifar_data import acquire, load
from research.attention_discovery.cifar_fit import ImageFlow, loss, matched_width, size
from research.attention_discovery.weight_bundle import run as restore_weights
from research.directional_attention.cifar_evaluate import frozen_interventions
from src.candidates.directional_tiles import DirectionalTiles


ROOT=Path(__file__).resolve().parent
DISCOVERY=ROOT.parent/"attention_discovery"
CHECKPOINT=ROOT/"cifar_fitted_weights.zip"
CALIBRATION=ROOT/"cifar_calibration.json"
OUTPUT=ROOT/"cifar_results.json"
ARMS=("gram_tiles","gram_dense","directional_dense","directional_static","coupling")
SEEDS=(612,483)
MILESTONES=(300,900)
BATCH=24
TRAIN_DEVICE="cuda"


def build(arm,width):
    family="coupling" if arm=="coupling" else ("static" if arm.endswith("_static") else "dynamic")
    model=ImageFlow(family,width,headwise=True)
    if arm.startswith(("directional","signed")):
        for block in model.blocks:
            learned=DirectionalTiles(52,144,heads=3,radix=16,signed_steps=arm.startswith("signed"))
            learned.load_state_dict(block.transport.state_dict())
            block.transport=learned
    elif arm=="gram_dense":
        for block in model.blocks:
            block.transport.radix=16
    return model


def fresh_ids():
    development=torch.randperm(10000,generator=torch.Generator().manual_seed(67421))[:1024]
    choice=torch.randperm(10000,generator=torch.Generator().manual_seed(286031))
    reserved=choice[~torch.isin(choice,development)][:1024]
    return development,reserved


def fingerprint(data):
    return hashlib.sha256(data).hexdigest()


def decode_fresh(expected_seal):
    if fingerprint(CHECKPOINT.read_bytes())!=expected_seal:
        raise ValueError("The checkpoint must be sealed before decoding held pixels.")
    _,ids=fresh_ids()
    path,source_sha=acquire("test")
    table=pq.ParquetFile(path)
    if table.metadata.num_rows!=10000:
        raise ValueError("Official CIFAR-10 test count changed.")
    body=table.read(columns=["img"]).column(0).take(ids.numpy()).to_pylist()
    pixels=np.array([np.array(Image.open(io.BytesIO(row["bytes"])).convert("RGB")) for row in body])
    patches=torch.from_numpy(pixels).reshape(-1,4,8,4,8,3).permute(0,1,3,2,4,5).reshape(-1,16,192)
    return patches,dict(count=len(ids),ids_sha256=fingerprint(ids.numpy().tobytes()),source_sha256=source_sha)


def state(model):
    buffer=io.BytesIO()
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},buffer)
    return buffer.getvalue()


def fit(arm,seed,width,raw,center,scale):
    torch.manual_seed(seed)
    model=build(arm,width).to(TRAIN_DEVICE)
    optimizer=torch.optim.Adam(model.parameters(),lr=.0015)
    generator=torch.Generator().manual_seed(seed+50001)
    records=[]
    for step in range(1,max(MILESTONES)+1):
        x=raw[torch.randint(len(raw),(BATCH,),generator=generator)].float()
        jitter=torch.rand(x.shape,generator=generator)
        batch=((x+jitter-center)/scale).to(TRAIN_DEVICE)
        optimizer.zero_grad(set_to_none=True)
        model_loss=loss(model,batch).mean()
        model_loss.backward()
        optimizer.step()
        if step in MILESTONES:
            payload=state(model)
            name=f"{arm}_{seed}_{step}.pt"
            row=dict(arm=arm,seed=seed,steps=step,parameters=size(model),train_loss=float(model_loss.detach().cpu()),
                     weight_name=name,weight_sha256=fingerprint(payload))
            records.append((row,payload))
            print("trained",seed,arm,step,round(row["train_loss"],5),flush=True)
    return records


@torch.no_grad()
def evaluate(seal_sha):
    raw,held_metadata=decode_fresh(seal_sha)
    cal=json.loads(CALIBRATION.read_text(encoding="utf-8"))
    center=torch.tensor(cal["center"])
    scale=torch.tensor(cal["scale"])
    noise=torch.rand(raw.shape,generator=torch.Generator().manual_seed(919037))
    held=(raw.float()+noise-center)/scale
    correction=float(scale.log().mean())
    results=[]
    with zipfile.ZipFile(CHECKPOINT) as archive:
        manifest=json.loads(archive.read("manifest.json"))
        for fit_record in manifest["runs"]:
            arm=fit_record["arm"]
            payload=archive.read(fit_record["weight_name"])
            assert fingerprint(payload)==fit_record["weight_sha256"]
            model=build(arm,manifest["coupling_width"]).to(TRAIN_DEVICE)
            model.load_state_dict(torch.load(io.BytesIO(payload),weights_only=True))
            nll=torch.cat([loss(model,x.to(TRAIN_DEVICE)).cpu() for x in held.split(32)]).double()+correction
            independent=torch.randn(held[:8].shape,generator=torch.Generator().manual_seed(58033)).to(TRAIN_DEVICE)
            x=held[:8].to(TRAIN_DEVICE)
            closures=[]
            for inverse,value in ((False,x),(True,independent)):
                y,ld=model(value,inverse)
                returned,rd=model(y,not inverse)
                closures.append(dict(inverse_first=inverse,state=float((returned-value).abs().max()),logdet=float((ld+rd).abs().max())))
            metrics={} if arm=="coupling" else frozen_interventions(model,held[:128].to(TRAIN_DEVICE))
            row=fit_record|dict(nll=float(nll.mean()),individual=nll.tolist(),closures=closures)|metrics
            results.append(row)
            print("held",row["seed"],arm,row["steps"],round(row["nll"],5),flush=True)
    OUTPUT.write_text(json.dumps(dict(seal_sha256=seal_sha,calibration_sha256=fingerprint(CALIBRATION.read_bytes()),
                                     held=held_metadata,runs=results),indent=2,allow_nan=False),encoding="utf-8")


def run():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not CHECKPOINT.exists():
        restore_weights()
        past=json.loads((DISCOVERY/"cifar_headwise_seal.json").read_text(encoding="utf-8"))
        raw,metadata=load("train")
        assert metadata==past["train_metadata"]
        width=matched_width()
        center,scale=torch.tensor(past["center"]),torch.tensor(past["scale"])
        CALIBRATION.write_text(json.dumps(dict(center=past["center"],scale=past["scale"]),separators=(",",":")),encoding="utf-8")
        _,ids=fresh_ids()
        partial=CHECKPOINT.with_suffix(".pending")
        rows=[]
        with zipfile.ZipFile(partial,"w",compression=zipfile.ZIP_DEFLATED) as archive:
            for seed in SEEDS:
                for arm in (ARMS if seed==SEEDS[0] else tuple(reversed(ARMS))):
                    for row,payload in fit(arm,seed,width,raw,center,scale):
                        archive.writestr(row["weight_name"],payload)
                        rows.append(row)
            manifest=dict(runs=rows,train_metadata=metadata,coupling_width=width,device=TRAIN_DEVICE,
                          torch=str(torch.__version__),protocol_sha256=fingerprint((ROOT/"protocol.md").read_bytes()),
                          reserved_ids_sha256=fingerprint(ids.numpy().tobytes()),calibration_sha256=fingerprint(CALIBRATION.read_bytes()))
            archive.writestr("manifest.json",json.dumps(manifest,indent=2))
        partial.replace(CHECKPOINT)
    evaluate(fingerprint(CHECKPOINT.read_bytes()))


if __name__=="__main__":
    run()
