import json
from contextlib import contextmanager,nullcontext
from functools import partial
from pathlib import Path

import torch

from research.generative_flow.band_fusion_context import band_energy
from research.generative_flow.band_rotation_trial import DATASET,plans
from research.generative_flow.coarse_covariance_checkpoint import sha256
from research.generative_flow.coarse_stack_probe import donor_jacobian
from research.generative_flow.data import partitions,source
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_context import likelihood,position_routes,samples
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
STEP=500
MODE="cross"
COUNT=512
GAUSSIAN_COUNT=256
GAUSSIAN_SEED=942303
HELD_SEED=486191
DONOR_COUNT=8


@contextmanager
def zero_angles(stages):
    angles=[stage.band_angles for stage in stages]
    saved=[angle.detach().clone() for angle in angles]
    with torch.no_grad():
        for angle in angles:
            angle.zero_()
    try:
        yield
    finally:
        with torch.no_grad():
            for angle,value in zip(angles,saved,strict=True):
                angle.copy_(value)


@torch.no_grad()
def measure(model,held):
    stages=model.pyramid.stages
    blocks=[block for stage in stages for block in stage.blocks]
    noise=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    native=likelihood(model,held)
    native_images=samples(model,noise)
    settings=(("zero_angles",True,False),("position_routing",False,True),("zero_angles_and_position_routing",True,True))
    scores={}
    records={}
    for label,zero,static in settings:
        with zero_angles(stages) if zero else nullcontext(),position_routes(blocks) if static else nullcontext():
            scores[label]=likelihood(model,held)
            images=samples(model,noise)
        records[label]=dict(delta_bpd=describe(scores[label]-native),
                            unit_pixel_rmse=float((images-native_images).square().mean().sqrt()/256))
    interaction=scores["position_routing"]-native-scores["zero_angles_and_position_routing"]+scores["zero_angles"]
    latent=torch.cat([model.encode(x)[0] for x in held.split(16)])
    return dict(native_bpd=describe(native),interventions=records,routing_change_due_to_angles_bpd=describe(interaction),
                band_energy_correlations=band_energy(model,latent),
                angle_rms=[float(stage.band_angles.square().mean().sqrt()) for stage in stages])


@torch.no_grad()
def inverse_stage_inputs(model):
    inputs={}
    def capture(index,module,args):
        inputs[index]=args[0]
    handles=[stage.register_forward_pre_hook(partial(capture,index)) for index,stage in enumerate(model.pyramid.stages)]
    try:
        model.transform(random_latents(DONOR_COUNT,model,GAUSSIAN_SEED),inverse=True)
    finally:
        for handle in handles:
            handle.remove()
    return inputs


def lowpass_response(stage,matrix):
    opposite=matrix[:,-1,:,:stage.address]
    low,detail=opposite.split((stage.address,stage.width-stage.address),dim=1)
    return dict(lowpass_recipient_median_largest=float(torch.linalg.svdvals(low)[:,0].median()),
                detail_recipient_median_largest=float(torch.linalg.svdvals(detail)[:,0].median()))


def transport(model):
    inputs=inverse_stage_inputs(model)
    results={}
    for index,name in enumerate(("fine","middle")):
        stage=model.pyramid.stages[index]
        native=torch.stack([donor_jacobian(stage,row[None]) for row in inputs[index]]).detach()
        with zero_angles((stage,)):
            neutral=torch.stack([donor_jacobian(stage,row[None]) for row in inputs[index]]).detach()
        with position_routes(stage.blocks):
            static=torch.stack([donor_jacobian(stage,row[None]) for row in inputs[index]]).detach()
        matrices={"native":native,"zero_angles":neutral,"angle_difference":native-neutral,
                  "position_routing":static,"content_difference":native-static}
        results[name]={key:lowpass_response(stage,value) for key,value in matrices.items()}
    return results


def main():
    torch.set_num_threads(2)
    raw,digest=source(DATASET)
    ids=partitions(DATASET)["validation"][:COUNT]
    held=noise_like(raw[ids],torch.Generator().manual_seed(HELD_SEED),"cpu")
    plan=dict(plans())[MODE]
    path=RUNS/plan.name/f"{STEP:06d}.pt"
    model,saved=restore_model(path,"cpu")
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {path}.")
    results=measure(model,held)
    results["inverse_stage_transport"]=transport(model.double())
    report=dict(count=COUNT,donors=DONOR_COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,
                held_seed=HELD_SEED,source_sha256=digest,step=STEP,mode=MODE,sha256=sha256(path),results=results)
    output=ROOT/f"{DATASET}_band_rotation_context_{MODE}_{STEP}.json"
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(STEP,results["interventions"],flush=True)


if __name__=="__main__":
    main()
