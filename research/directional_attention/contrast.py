import io
import json
import zipfile
from pathlib import Path

import torch

from research.attention_discovery.cifar_data import load
from research.attention_discovery.cifar_fit import loss,matched_width
from research.attention_discovery.weight_bundle import run as restore_original
from research.directional_attention.checks import ambient
from research.directional_attention.cifar import BATCH,CHECKPOINT,DISCOVERY,MILESTONES,SEEDS,TRAIN_DEVICE,build,fingerprint,fit
from research.directional_attention.cifar_evaluate import frozen_interventions


ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/"contrast_development.json"
WEIGHTS=ROOT/"contrast_weights.zip"
ARMS=("signed_dense","signed_static")


def oracle():
    n=8
    identity=torch.eye(n,dtype=torch.float64)
    mean=torch.ones_like(identity)/n
    contrast=identity-mean
    covariance=6*mean+contrast
    target=mean/(6**.5)+contrast
    alpha=6**.25-1
    scores={}
    rng=torch.Generator().manual_seed(4158)
    candidates=[torch.ones_like(identity)/n]
    candidates.extend(torch.rand(64,n,n,dtype=identity.dtype,generator=rng).softmax(-1))
    for label,systems in (("contracting",[(torch.linalg.inv(identity+alpha*(identity-w))) for w in candidates]),
                          ("amplifying",[identity+alpha*(identity-w) for w in candidates])):
        fitted=[]
        for system in systems:
            s=system@system
            scale=(n/torch.trace(s@covariance@s.mT)).sqrt()
            s=scale*s
            value=.5*(torch.trace(s@covariance@s.mT)-n)+torch.linalg.slogdet(target).logabsdet-torch.linalg.slogdet(s).logabsdet
            fitted.append(value.item())
        scores[label]=dict(uniform=fitted[0],best=min(fitted))
    isotropic=(n/torch.trace(covariance)).sqrt()*identity
    scores["best_identity_kl"]=float(torch.linalg.slogdet(target).logabsdet-torch.linalg.slogdet(isotropic).logabsdet)
    return scores


def install_weights():
    if WEIGHTS.exists():
        return
    restore_original()
    past=json.loads((DISCOVERY/"cifar_headwise_seal.json").read_text(encoding="utf-8"))
    raw,meta=load("train")
    assert meta==past["train_metadata"]
    center,scale=torch.tensor(past["center"]),torch.tensor(past["scale"])
    width=matched_width()
    pending=WEIGHTS.with_suffix(".pending")
    with zipfile.ZipFile(pending,"w",compression=zipfile.ZIP_DEFLATED) as bundle:
        rows=[]
        for seed in SEEDS:
            for arm in (ARMS if seed==SEEDS[0] else tuple(reversed(ARMS))):
                for row,state in fit(arm,seed,width,raw,center,scale):
                    bundle.writestr(row["weight_name"],state)
                    rows.append(row)
        bundle.writestr("manifest.json",json.dumps(dict(coupling_width=width,device=TRAIN_DEVICE,batch=BATCH,
            milestones=MILESTONES,data=meta,protocol=fingerprint((ROOT/"contrast_protocol.md").read_bytes()),
            center=past["center"],scale=past["scale"],runs=rows)))
    pending.replace(WEIGHTS)


@torch.no_grad()
def evaluate(archive_path):
    results=[]
    calibration=json.loads((ROOT/"cifar_calibration.json").read_text(encoding="utf-8"))
    center,scale=torch.tensor(calibration["center"]),torch.tensor(calibration["scale"])
    data,_=load("test")
    jig=torch.rand(data.shape,generator=torch.Generator().manual_seed(71950))
    held=(data.float()+jig-center)/scale
    corrections=float(scale.log().mean())
    with zipfile.ZipFile(archive_path) as bundle:
        manifest=json.loads(bundle.read("manifest.json"))
        for fit_record in manifest["runs"]:
            arm=fit_record["arm"]
            state=bundle.read(fit_record["weight_name"])
            assert fingerprint(state)==fit_record["weight_sha256"]
            model=build(arm,manifest["coupling_width"]).to(TRAIN_DEVICE)
            model.load_state_dict(torch.load(io.BytesIO(state),weights_only=True))
            samples=torch.cat([loss(model,b.to(TRAIN_DEVICE)).cpu() for b in held.split(32)]).double()+corrections
            routing={} if arm=="coupling" else frozen_interventions(model,held[:128].to(TRAIN_DEVICE),content_cut=True)
            results.append(fit_record | dict(nll=float(samples.mean()),individual=samples.tolist()) | routing)
    return results


def run():
    torch.manual_seed(843)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    math_checks=[ambient(False,radix,direction,signed=True) for radix in (2,8) for direction in (False,True)]
    assert max(r["full_logdet"] for r in math_checks)<1e-10
    assert max(r["gradient"] for r in math_checks)<1e-6
    theory=oracle()
    assert theory["amplifying"]["uniform"]<1e-11
    assert theory["contracting"]["best"]>theory["best_identity_kl"]
    (ROOT/"contrast_oracle.json").write_text(json.dumps(dict(ambient=math_checks,oracle=theory),indent=2),encoding="utf-8")
    install_weights()
    if CHECKPOINT.exists():
        rows=evaluate(CHECKPOINT)+evaluate(WEIGHTS)
        values=dict(development_only=True,main_seal=fingerprint(CHECKPOINT.read_bytes()),
                    signed_seal=fingerprint(WEIGHTS.read_bytes()),runs=rows)
        OUTPUT.write_text(json.dumps(values,indent=2,allow_nan=False),encoding="utf-8")
        for row in rows:
            print(row["seed"],row["arm"],row["steps"],row["nll"],flush=True)


if __name__=="__main__":
    run()
