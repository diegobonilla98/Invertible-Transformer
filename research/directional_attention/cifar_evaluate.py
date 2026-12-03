import torch

from research.attention_discovery.cifar_fit import image_positions, loss


def mismatch(module,values):
    address,*rest=values
    swapped=torch.cat((address[...,:48].roll(1,dims=0),address[...,48:]),-1)
    return swapped,*rest


def response_matrix(transport,address,source,left):
    width=transport.base.numel()
    impulse=torch.zeros(width,16,width,device=address.device,dtype=address.dtype)
    impulse[:,source]=torch.eye(width,device=address.device,dtype=address.dtype)
    responses=[]
    for x in impulse.split(24):
        responses.append(transport(address.expand(len(x),-1,-1),x)[0][:,left])
    return torch.cat(responses).flatten(1).mT


def cut(transport,address,source,left):
    values=torch.linalg.svdvals(response_matrix(transport,address,source,left))
    return dict(leading=float(values[0]),above_005=int((values>.05).sum()))


def frozen_interventions(model,held,content_cut=False):
    baseline=torch.cat([loss(model,b) for b in held.split(16)])
    handles=[b.transport.register_forward_pre_hook(mismatch) for b in model.blocks]
    try:
        changed=torch.cat([loss(model,b) for b in held.split(16)])
    finally:
        for handle in handles:
            handle.remove()
    block=model.blocks[0]
    x=held[:8,...,model.order[0]]
    raw,value=x.split((48,144),-1)
    chart=raw+.3*block.chart(value).tanh()
    if block.static:
        chart=torch.zeros_like(chart)
    address=torch.cat((chart,image_positions(len(chart),chart.dtype,chart.device)),-1)
    scores=[]
    for sample,foreign in zip(address.split(1),address.roll(1,dims=0).split(1)):
        score=cut(block.transport,sample,15,slice(0,8))
        score["corner_15_to_0"]=cut(block.transport,sample,15,slice(0,1))["leading"]
        score["corner_0_to_15"]=cut(block.transport,sample,0,slice(15,16))["leading"]
        if content_cut:
            response=response_matrix(block.transport,sample,15,slice(0,8))
            replaced=response_matrix(block.transport,foreign,15,slice(0,8))
            singular=torch.linalg.svdvals(response-replaced)
            score["content_delta_leading"]=float(singular[0])
        scores.append(score)
    diagnostics=dict(mismatched_address_minus_native=float((changed-baseline).mean()),scores=scores)
    return dict(routing=diagnostics)
