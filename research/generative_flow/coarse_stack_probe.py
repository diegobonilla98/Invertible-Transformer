import hashlib
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from research.generative_flow.coarse_joint_trial import plans
from research.generative_flow.pyramid_context import position_factors,position_routes
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,restore_model


ROOT=Path(__file__).resolve().parent
STEP=500
COUNT=8
SEED=132323
DIFFERENCE_STEP=1e-5


def stage_input(model):
    gaussian=random_latents(COUNT,model,SEED)
    if model.coarse_affine is not None:
        gaussian,_=model.coarse_affine(gaussian,inverse=True)
    stage=model.pyramid.coarse
    width=model.pyramid.latent_sizes[-1]
    return gaussian.flatten(1)[:,-width:].unflatten(-1,(stage.tokens,stage.width))


def donor_output(stage,source,donor):
    added=torch.cat((donor.reshape(1,1,-1),torch.zeros_like(source[:,1:])),dim=1)
    return stage(source+added,inverse=True)[0][0]


def donor_jacobian(stage,source):
    zero=source.new_zeros(stage.width)
    return torch.autograd.functional.jacobian(lambda donor:donor_output(stage,source,donor),zero,
                                              vectorize=True,strategy="forward-mode")


def describe(stage,derivatives):
    singular=torch.linalg.svdvals(derivatives)
    cross_feature=~torch.eye(stage.width,dtype=torch.bool,device=derivatives.device)
    return dict(remote_median_largest=float(singular[:,-1,0].median()),
                neighbor_median_largest=float(singular[:,[1,stage.columns],0].median()),
                remote_fraction_above_005=float((singular[:,-1]>.05).double().mean()),
                remote_cross_feature_rms=float(derivatives[:,-1,cross_feature].square().mean().sqrt()))


def measure(model,source):
    stage=model.pyramid.coarse
    derivatives={}
    for mode in ("native","position_joint","position_all"):
        if mode=="position_joint":
            manager=position_factors(stage.blocks,"joint_mode")
        elif mode=="position_all":
            manager=position_routes(stage.blocks)
        else:
            manager=nullcontext()
        with manager:
            result=torch.stack([donor_jacobian(stage,row[None]) for row in source])
            assert torch.isfinite(result).all()
            derivatives[mode]=result.detach()
    comparisons={mode:describe(stage,values) for mode,values in derivatives.items()}
    comparisons["added_factor_content_signal"]=describe(stage,derivatives["native"]-derivatives["position_joint"])
    comparisons["all_content_signal"]=describe(stage,derivatives["native"]-derivatives["position_all"])
    direction=source.new_zeros(stage.width)
    direction[0]=DIFFERENCE_STEP
    delta=donor_output(stage,source[:1],direction)-donor_output(stage,source[:1],-direction)
    central=delta/(2*DIFFERENCE_STEP)
    error=float((central-derivatives["native"][0,...,0]).detach().abs().max())
    assert error<1e-6
    return comparisons,error


def main():
    torch.set_num_threads(2)
    plan=plans()[0][1]
    parent=RUNS/plan.parent
    candidate=RUNS/plan.name/f"{STEP:06d}.pt"
    cases={"calibrated_parent":parent,"joint_content":candidate}
    results={}
    for mode,path in cases.items():
        model,_=restore_model(path,"cpu")
        model=model.double()
        fixture=stage_input(model)
        jacobians,error=measure(model,fixture)
        with path.open("rb") as file:
            digest=hashlib.file_digest(file,"sha256").hexdigest()
        results[mode]=dict(checkpoint=path.relative_to(RUNS).as_posix(),sha256=digest,
                           jacobians=jacobians,central_difference_max_error=error)
        print(mode,results[mode]["jacobians"],flush=True)
    report=dict(count=COUNT,seed=SEED,direction="inverse",coordinates="post-affine coarse latents, derivative excludes fixed covariance",
                checkpoint_step=STEP,central_difference_step=DIFFERENCE_STEP,results=results)
    output=ROOT/f"coarse_stack_probe_{STEP}.json"
    partial=output.with_suffix(".pending")
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(output)


if __name__=="__main__":
    main()
