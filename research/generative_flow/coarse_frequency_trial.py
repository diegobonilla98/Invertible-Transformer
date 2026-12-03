import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.campaign import DATASET,DEPTH,SEED
from research.generative_flow.data import partitions,source
from research.generative_flow.model import ImageGenerator,ModelConfig,bits_per_dimension,parameter_count
from research.generative_flow.samples import random_latents
from research.generative_flow.train import Run,calibrate_features,noise_like,train


ROOT=Path(__file__).resolve().parent
BASE=ModelConfig(DATASET,"gram",DEPTH,SEED,preprocessing="logit_dct")
CONFIG=replace(BASE,coarse_frequency_reblock=True)
UPDATES=10000
MILESTONES=(1000,2500,5000,7500,10000)
DEVICE="cuda"
VERIFY_ONLY=False


@torch.no_grad()
def verify(images):
    torch.manual_seed(SEED)
    control=ImageGenerator(BASE).double()
    torch.manual_seed(SEED)
    model=ImageGenerator(CONFIG).double()
    assert model.state_dict().keys()==control.state_dict().keys()
    for (name,actual),(expected_name,expected) in zip(model.named_parameters(),control.named_parameters(),strict=True):
        assert name==expected_name
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    exchange=model.frequency_exchange
    identity=torch.arange(exchange.numel())
    assert torch.equal(exchange[exchange],identity)
    marker=torch.zeros((1,model.channels,model.side,model.side))
    marker[...,:8,:8]=1
    counts=model.reblock_frequency_tokens(model.pack_patches(marker)).sum(-1).squeeze(0).int()
    assert counts.tolist()==[12]*16
    ids=partitions(DATASET)
    for fixture in (control,model):
        calibrate_features(fixture,images,ids["train"][:512],False)
    for name in ("mean","std"):
        expected=model.reblock_frequency_tokens(getattr(control,name).unsqueeze(0)).squeeze(0)
        torch.testing.assert_close(getattr(model,name),expected,rtol=0,atol=0)
    held=noise_like(images[ids["validation"][:32]],torch.Generator().manual_seed(486191),"cpu").double()
    data,pre_ld=model.preprocess(held)
    base_data,base_ld=control.preprocess(held)
    torch.testing.assert_close(data,model.reblock_frequency_tokens(base_data),rtol=0,atol=0)
    torch.testing.assert_close(pre_ld,base_ld,rtol=0,atol=2e-12)
    torch.testing.assert_close(model.unpreprocess(data)[0],control.unpreprocess(base_data)[0],rtol=0,atol=0)
    latent,ld=model.transform(data)
    data_round,ild=model.transform(latent,inverse=True)
    prior=random_latents(32,model,643901)
    decoded,rld=model.transform(prior,inverse=True)
    prior_round,pld=model.transform(decoded)
    residual=torch.stack(((data-data_round).abs().max(),(ld+ild).abs().max(),
                          (prior-prior_round).abs().max(),(rld+pld).abs().max()))
    torch.testing.assert_close(residual,torch.zeros_like(residual),rtol=0,atol=2e-9)
    data_pixels,end_ld=model.unpreprocess(data_round)
    pixel_error=float((data_pixels-held).abs().max())
    pixel_logdet_error=float((ld+ild+pre_ld+end_ld).abs().max())
    assert pixel_error<1e-3 and pixel_logdet_error<1e-3
    with torch.enable_grad():
        score=bits_per_dimension(*model.encode(held[:8])).mean()
        weight=model.blocks[0].transport.query_key.weight
        gradient=torch.autograd.grad(score,weight)[0]
    query_key_rms=float(gradient.square().mean().sqrt())
    assert 0<query_key_rms<float("inf")
    names=("data_prelogit_cycle_max","data_flow_logdet_cycle_max","prior_prelogit_cycle_max","prior_flow_logdet_cycle_max")
    return dict(zip(names,residual.tolist(),strict=True))|dict(parameters=parameter_count(model),
               matched_initial_parameters=True,coarse_values_per_token=counts.tolist(),
               coordinates_reassigned=int((exchange!=identity).sum()),pixel_cycle_max=pixel_error,
               pixel_logdet_cycle_max=pixel_logdet_error,initial_query_key_gradient_rms=query_key_rms)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    data=source(DATASET)
    report=verify(data[0])|dict(source_sha256=data[1])
    (ROOT/"coarse_frequency_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(report,flush=True)
    if not VERIFY_ONLY:
        train(Run(CONFIG,UPDATES,24,MILESTONES),data,device=DEVICE)


if __name__=="__main__":
    main()
