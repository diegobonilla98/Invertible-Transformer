import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import torch

from research.generative_flow.coarse_directional_trial import plans as directional_plans
from research.generative_flow.coarse_joint_trial import plans as joint_plans
from research.generative_flow.coarse_reblock_trial import CONFIG as REBLOCKED
from research.generative_flow.coherence_probe import neighborhoods,phase_dependencies,rms
from research.generative_flow.data import partitions,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import ImageGenerator,bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_trial import CIFAR_CONFIG
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=512
GAUSSIAN_COUNT=256
GAUSSIAN_SEED=942303
STEPS=(1500,5000)
STAGES=("fine","middle","top")
DIRECTIONAL=False
JOINT=False


def stage_blocks(model):
    stages=(*model.pyramid.stages,model.pyramid.coarse)
    return {name:stage.blocks for name,stage in zip(STAGES,stages,strict=True)}


@contextmanager
def position_routes(blocks):
    handles=[block.register_forward_pre_hook(lambda module,args: (*args[:4],True)) for block in blocks]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def position_factors(blocks,attribute):
    settings=[(block,getattr(block,attribute)) for block in blocks if getattr(block,attribute)]
    for block,_ in settings:
        setattr(block,attribute,"position")
    try:
        yield
    finally:
        for block,mode in settings:
            setattr(block,attribute,mode)


def likelihood(model,held):
    return torch.cat([bits_per_dimension(*model.encode(batch)) for batch in held.split(32)]).double()+ENDPOINT_CORRECTION_BPD


def samples(model,z):
    return torch.cat([model.decode(chunk)[0] for chunk in z.split(16)])


def signed_probe(block,x,pos):
    raw,value=x.split((block.address,x.size(-1)-block.address),-1)
    statistic=raw+.3*block.chart(value).tanh()
    live=torch.cat((statistic,pos),-1)
    frozen=torch.cat((torch.zeros_like(statistic),pos),-1)
    operator=block.transport
    b,n,width=value.shape
    support=value.new_zeros(b,width,n,width)
    support[:,:,0]=torch.eye(width,device=x.device,dtype=x.dtype)
    support=support.flatten(0,1)
    position_batch=pos.repeat_interleave(width,0)
    frozen_batch=frozen.repeat_interleave(width,0)
    def mapped(condition,factor_condition):
        factor_batch=factor_condition.repeat_interleave(width,0)
        values=support
        if block.joint is not None:
            joint_context=frozen_batch if block.joint_mode=="position" else factor_batch
            values=block.joint(joint_context,values)[0]
        result=operator(condition.repeat_interleave(width,0),values)[0]
        if block.directional_gain is not None:
            result=block.directional_payload(factor_batch,position_batch,result,False)[0]
        return result.unflatten(0,(b,width)).permute(0,2,3,1)
    dynamic=mapped(live,live)
    position=mapped(frozen,frozen)
    result={}
    cases={"dynamic":dynamic,"position":position,"dynamic_minus_position":dynamic-position}
    if block.directional_gain is not None or block.joint is not None:
        cases["added_factor_content_signal"]=dynamic-mapped(live,frozen)
    for label,matrix in cases.items():
        singular=torch.linalg.svdvals(matrix)
        result[label]=dict(donor_to_neighbor_median_largest=float(singular[:,[1,4],0].median()),
                           donor_to_opposite_median_largest=float(singular[:,-1,0].median()),
                           donor_to_opposite_fraction_above_005=float((singular[:,-1]>.05).double().mean()),
                           donor_to_other_rms=rms(matrix[:,1:]),
                           donor_to_other_cross_feature_rms=rms(matrix[:,1:,~torch.eye(width,dtype=torch.bool,device=x.device)]))
    w=next(operator.attention_tiles(live))[-1]
    w0=next(operator.attention_tiles(frozen))[-1]
    result["attention_weight_rms_change"]=rms(w-w0)
    if block.directional_gain is not None:
        result["directional_gains"]=(.4*block.directional_gain.tanh()).tolist()
    if block.joint is not None:
        result["joint_gains"]=(.5*block.joint.strength.tanh()).tolist()
    return result


def gradients(blocks):
    result={}
    for name,layers in blocks.items():
        groups={"query_key":[p for layer in layers for p in layer.transport.query_key.parameters()],
                "strength":[layer.transport.strength for layer in layers],
                "moving_chart":[p for layer in layers for p in layer.chart.parameters()],
                "location":[p for layer in layers for p in layer.location.parameters()]}
        joint=[layer.joint for layer in layers if layer.joint is not None]
        if joint:
            groups["joint_query_key"]=[p for layer in joint for p in layer.query_key.parameters()]
            groups["joint_strength"]=[layer.strength for layer in joint]
        result[name]={label:rms(torch.cat([p.grad.flatten() for p in params])) for label,params in groups.items()}
    return result


def joint_learning(model,held,reference):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model.config.seed)
        seed=ImageGenerator(model.config)
    initial=dict(seed.named_parameters())
    keys={name:weight for name,weight in model.named_parameters() if ".joint.query_key." in name}
    gains={name:weight for name,weight in model.named_parameters() if name.endswith(".joint.strength")}
    original={name:weight.clone() for name,weight in (keys|gains).items()}
    updates=torch.cat([(original[name]-initial[name]).flatten() for name in keys])
    original_scale=torch.cat([initial[name].flatten() for name in keys])
    comparisons={}
    for label,selected in (("reset_joint_query_key",keys),("disable_joint_factor",gains)):
        try:
            for name,weight in selected.items():
                weight.copy_(initial[name])
            comparisons[label]=describe(likelihood(model,held)-reference)
        finally:
            for name,weight in selected.items():
                weight.copy_(original[name])
    return dict(query_key_update_rms=rms(updates),query_key_initial_rms=rms(original_scale),
                gain_value_rms=rms(torch.cat([value.flatten() for value in gains.values()])),interventions=comparisons)


@torch.no_grad()
def measure(model,blocks,held):
    result={}
    first_top=blocks["top"][0]
    def observe(module,args):
        result["first_top_signed_transport"]=signed_probe(module,*args[:2])
    handle=first_top.register_forward_pre_hook(observe)
    try:
        model.encode(held[:8])
    finally:
        handle.remove()
    z=random_latents(GAUSSIAN_COUNT,model,GAUSSIAN_SEED)
    reference=likelihood(model,held)
    result["native"]=dict(bpd=describe(reference),samples=neighborhoods(samples(model,z),8))
    result["position_routing_interventions"]={}
    selections={name:list(layers) for name,layers in blocks.items()}
    selections["all"]=[block for layers in blocks.values() for block in layers]
    for name,layers in selections.items():
        with position_routes(layers):
            result["position_routing_interventions"][name]=dict(delta_bpd=describe(likelihood(model,held)-reference),
                       samples=neighborhoods(samples(model,z),8))
    for attribute,label in (("directional","added_directional_factor"),("joint_mode","added_joint_factor")):
        if any(getattr(block,attribute) for block in blocks["top"]):
            with position_factors(blocks["top"],attribute):
                result["position_routing_interventions"][label]=dict(delta_bpd=describe(likelihood(model,held)-reference),
                           samples=neighborhoods(samples(model,z),8))
    latents=torch.cat([model.encode(batch)[0] for batch in held.split(32)]).flatten(1)
    noise=random_latents(len(held),model,GAUSSIAN_SEED).flatten(1)
    coarse=model.pyramid.coarse
    size=coarse.tokens*coarse.width
    shape=(coarse.tokens,coarse.width)
    result["top_dependencies"]={"validation":phase_dependencies(latents[:,-size:].unflatten(-1,shape)),
                                "iid_gaussian":phase_dependencies(noise[:,-size:].unflatten(-1,shape))}
    if any(block.joint is not None for block in blocks["top"]):
        result["joint_learning"]=joint_learning(model,held,reference)
    return result


def main():
    torch.set_num_threads(2)
    raw,digest=source("cifar")
    held=raw[partitions("cifar")["validation"][:COUNT]]
    held=noise_like(held,torch.Generator().manual_seed(486191),"cpu")
    del raw
    cases={name:RUNS/Run(config,0,24,(),jitter_calibration=True).name
           for name,config in (("original",CIFAR_CONFIG),("reblocked",REBLOCKED))}
    if DIRECTIONAL:
        cases={name:RUNS/run.name for name,run in directional_plans()}
    if JOINT:
        cases={name:RUNS/run.name for name,run in joint_plans()}
    report=dict(count=COUNT,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,source_sha256=digest,results={})
    for step in STEPS:
        for name,folder in cases.items():
            path=folder/f"{step:06d}.pt"
            if not path.is_file():
                continue
            model,saved=restore_model(path,"cpu")
            if saved["source_sha256"]!=digest:
                raise ValueError(f"Source mismatch for {path}.")
            blocks=stage_blocks(model)
            result=measure(model,blocks,held)
            bits_per_dimension(*model.encode(held[:32])).mean().backward()
            result["gradient_rms"]=gradients(blocks)
            with path.open("rb") as file:
                result["checkpoint_sha256"]=hashlib.file_digest(file,"sha256").hexdigest()
            report["results"][f"{name}_{step:06d}"]=result
            print(name,step,{key:row["delta_bpd"]["mean"] for key,row in result["position_routing_interventions"].items()},flush=True)
    output="coarse_directional_context.json" if DIRECTIONAL else "pyramid_context.json"
    if JOINT:
        output="coarse_joint_context.json"
    (ROOT/output).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
