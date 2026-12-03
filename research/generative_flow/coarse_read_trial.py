import hashlib
import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.data import partitions,source
from research.generative_flow.model import AttentionBlock,ImageGenerator,parameter_count
from research.generative_flow.pyramid import position_grid
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.pyramid_trial import CONFIG
from research.generative_flow.train import RUNS,Run,load_fork,noise_like,restore_model,train


ROOT=Path(__file__).resolve().parent
WIDTH=32
UPDATES=4000
MILESTONES=(100,500,1500,3000,4000)
PARENT_STEP=5000
LEARNING_RATE=.00085
DEVICE="cuda"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def pair():
    dynamic=replace(CONFIG,coarse_read_width=WIDTH)
    return dynamic,replace(dynamic,coarse_read_local=True)


def parent_file():
    parent_run=Run(CONFIG,0,48,(),jitter_calibration=True)
    return RUNS/parent_run.name/f"{PARENT_STEP:06d}.pt"


def plans():
    parent=parent_file().relative_to(RUNS).as_posix()
    return tuple(("local" if config.coarse_read_local else "attention",
                  Run(config,UPDATES,48,MILESTONES,learning_rate=LEARNING_RATE,parent=parent,jitter_calibration=True))
                 for config in pair())


def verify_jacobian():
    torch.manual_seed(5027)
    shape=(1,7,7)
    p=position_grid(7,1).double().unsqueeze(0)
    results={}
    for local in (False,True):
        block=AttentionBlock(7,1,3,"gram",radix=7,read_width=5,read_local=local).double()
        with torch.no_grad():
            block.context_read.output.weight.normal_(std=.2)
        x=torch.randn(shape,dtype=torch.float64)
        y=torch.randn_like(x)
        z,d=block(x,p,False)
        decoded,inv=block(z,p,True)
        inverse,i=block(y,p,True)
        back,j=block(inverse,p,False)
        ambient=torch.autograd.functional.jacobian(lambda v:block(v.reshape(shape),p,False)[0].flatten(),x.flatten(),vectorize=True)
        _,det=torch.linalg.slogdet(ambient)
        errors=torch.stack(((decoded-x).abs().max(),(back-y).abs().max(),(d+inv).abs().max(),
                            (i+j).abs().max(),(d-det).abs().max())).detach()
        torch.testing.assert_close(errors,torch.zeros_like(errors),rtol=0,atol=2e-10)
        results["local" if local else "attention"]=dict(zip(("data_cycle","prior_cycle","data_logdet_cycle",
                                                             "prior_logdet_cycle","ambient_logdet"),errors.tolist()))
    return results


@torch.no_grad()
def verify_parent(images,source_sha,path):
    base,_=restore_model(path,"cpu")
    held=images[partitions(CONFIG.dataset)["validation"][:8]]
    x=noise_like(held,torch.Generator().manual_seed(486191),"cpu")
    expected=base.encode(x)
    report={}
    for config in pair():
        torch.manual_seed(CONFIG.seed)
        model=ImageGenerator(config)
        load_fork(model,path,source_sha,True)
        result=model.encode(x)
        for expected_value,actual in zip(expected,result):
            torch.testing.assert_close(actual,expected_value,rtol=0,atol=0)
        report["local" if config.coarse_read_local else "attention"]=parameter_count(model)
    assert report["attention"]==report["local"]
    return report


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    if EVALUATE_ONLY:
        compare_runs(plans(),ROOT/"coarse_read_evaluation.json")
        return
    report=dict(jacobian=verify_jacobian())
    data=source(CONFIG.dataset)
    path=parent_file()
    report["parameters"]=verify_parent(*data,path)
    report["parent"]=path.relative_to(RUNS).as_posix()
    report["parent_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    (ROOT/"coarse_read_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)
    if VERIFY_ONLY:
        return
    for _,run in plans():
        train(run,data,device=DEVICE)


if __name__=="__main__":
    main()
