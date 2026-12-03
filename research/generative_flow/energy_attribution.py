import json
from pathlib import Path

import torch

from research.generative_flow.data import partitions,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
CASES={"mnist":"mnist_gram_d6_s612_copula_energy_fork","cifar":"cifar_gram_d12_s612_logit_dct_energy_fork"}
COUNT=512
DEVICE="cpu"
INTERVENTIONS={"constant":(0,),"local_energy":(1,),"global_energy":(2,),"attention_energy_read":(3,),"all_scales":(0,1,2,3)}


def score(model,held):
    codes=[]
    likelihood=[]
    for batch in held.split(32):
        z,ld=model.encode(batch)
        codes.append(z.square().mean(-1))
        likelihood.append(bits_per_dimension(z,ld).double()+ENDPOINT_CORRECTION_BPD)
    energy=torch.cat(codes)
    correlation=torch.corrcoef(energy.mT)
    off_diagonal=~torch.eye(correlation.size(0),dtype=torch.bool,device=correlation.device)
    return torch.cat(likelihood),float(correlation[off_diagonal].square().mean().sqrt())


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    result={}
    for dataset,folder in CASES.items():
        available=sorted((RUNS/folder).glob("[0-9]*.pt"))
        if not available:
            continue
        model,saved=restore_model(available[-1],DEVICE)
        raw,sha=source(dataset)
        assert saved["source_sha256"]==sha
        held=noise_like(raw[partitions(dataset)["validation"][:COUNT]],torch.Generator().manual_seed(486191),DEVICE)
        del raw
        scales=[block.energy_scale for block in model.blocks]
        originals=[param.clone() for param in scales]
        native,correlation=score(model,held)
        ablations={}
        for name,columns in INTERVENTIONS.items():
            for param,original in zip(scales,originals):
                param.copy_(original)
                param[:,columns]=0
            altered,altered_corr=score(model,held)
            ablations[name]=dict(delta_bpd=describe(altered-native),latent_token_energy_corr_rms=altered_corr)
        result[dataset]=dict(step=saved["step"],validation_count=len(held),native_bpd=describe(native),
                             native_token_energy_corr_rms=correlation,ablations=ablations)
        print(dataset,result[dataset],flush=True)
    (ROOT/"energy_attribution.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
