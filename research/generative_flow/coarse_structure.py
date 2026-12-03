import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from research.generative_flow.data import partitions,source
from research.generative_flow.samples import FIXED_LATENTS,grid,random_latents
from research.generative_flow.train import RUNS,restore_model


ROOT=Path(__file__).resolve().parent
OUTPUT=RUNS/"coarse_structure"
CASES=(("cifar_gram_d12_s612_logit_dct",10000),("cifar_directional_d12_s612_logit_dct",10000),
       ("cifar_coupling_d12_s612_logit_dct",10000),("cifar_gram_d12_s612_logit_dct_energy_fork",1500))
MATCHED_FORKS=(("cifar_gram_d12_s612_logit_dct_energy_fork",5000),("cifar_gram_d12_s612_logit_dct_fork",5000))
MATCHED=False
RECORD=None
COUNT=512
SEED=942303


def repeat_pixels(x,ratio):
    return x.repeat_interleave(ratio,-1).repeat_interleave(ratio,-2)


def scale_record(images):
    current=images.double()/256
    jump=(current[...,1:]-current[...,:-1]).square()
    columns=torch.arange(1,current.size(-1),device=current.device)
    edges_by_stride={}
    for stride in (2,4,8):
        at_boundary=columns.remainder(stride)==0
        edges_by_stride[str(stride)]=dict(boundary_rms=float(jump[...,at_boundary].mean().sqrt()),
                                           interior_rms=float(jump[...,~at_boundary].mean().sqrt()))
    sidelengths=[]
    band_energies=[]
    while current.shape[-1]>4:
        smooth=avg_pool2d(current,2,2)
        residual=current-repeat_pixels(smooth,2)
        sidelengths.append(current.shape[-1])
        band_energies.append(residual.square().mean((1,2,3)))
        current=smooth
    low_band=current-current.mean((2,3),keepdim=True)
    sidelengths.append(current.shape[-1])
    band_energies.append(low_band.square().mean((1,2,3)))
    energies=torch.stack(band_energies)
    edges=(current[...,1:]-current[...,:-1]).square().mean((1,2,3)).sqrt()
    return dict(pyramid_sides=sidelengths,band_rms=energies.mean(-1).sqrt().tolist(),
                band_energy_correlations=torch.corrcoef(energies).tolist(),
                coarse_edge_rmse=float(edges.square().mean().sqrt()),horizontal_edges_by_stride=edges_by_stride)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    real,source_sha=source("cifar")
    held=real[partitions("cifar")["validation"][:COUNT]].float()
    del real
    grid(repeat_pixels(avg_pool2d(held[:64],4,4),4),OUTPUT/"validation_8px.png")
    report=dict(count=COUNT,gaussian_seed=SEED,held_validation=scale_record(held),generated={})
    for folder,step in MATCHED_FORKS if MATCHED else CASES:
        model,saved=restore_model(RUNS/folder/f"{step:06d}.pt","cpu")
        assert saved["source_sha256"]==source_sha
        noise=random_latents(COUNT,model,SEED)
        generated=torch.cat([model.decode(x)[0].floor().clamp(0,255) for x in noise.split(32)])
        fixed=random_latents(64,model,FIXED_LATENTS)
        fixed_images=torch.cat([model.decode(x)[0].floor().clamp(0,255) for x in fixed.split(32)])
        grid(repeat_pixels(avg_pool2d(fixed_images,4,4),4),OUTPUT/f"{folder}_{saved['step']:06d}_8px.png")
        report["generated"][folder]=dict(step=saved["step"])|scale_record(generated)
        print(folder,report["generated"][folder]["band_rms"],flush=True)
    record=RECORD or ("coarse_structure_matched.json" if MATCHED else "coarse_structure.json")
    (ROOT/record).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    main()
