import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image


FIXED_LATENTS=550702


def random_latents(count,model,seed):
    rng=torch.Generator().manual_seed(seed)
    return torch.randn(count,16,model.width,generator=rng).to(model.mean)


def grid(pixels,path,columns=8,zoom=2):
    x=pixels.detach().cpu().floor().clamp(0,255).to(torch.uint8).permute(0,2,3,1).numpy()
    count,height,width,channels=x.shape
    gap=2
    empty=np.full((math.ceil(count/columns)*(height+gap)-gap,columns*(width+gap)-gap,channels),48,dtype=np.uint8)
    for i,frame in enumerate(x):
        y=(i//columns)*(height+gap)
        left=(i%columns)*(width+gap)
        empty[y:y+height,left:left+width]=frame
    picture=Image.fromarray(empty[:,:,0] if channels==1 else empty)
    picture.resize((picture.width*zoom,picture.height*zoom),Image.Resampling.NEAREST).save(path)


@torch.no_grad()
def write_samples(model,real,folder,step):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    fixed=random_latents(64,model,FIXED_LATENTS)
    random=random_latents(64,model,570100+step)
    fixed_images=torch.cat([model.decode(chunk)[0] for chunk in fixed.split(16)])
    random_images=torch.cat([model.decode(chunk)[0] for chunk in random.split(16)])
    prefix=f"{step:06d}"
    grid(fixed_images,folder/f"{prefix}_fixed.png")
    grid(random_images,folder/f"{prefix}_unconditional.png")
    latent,_=model.encode(real[:16])
    recon,_=model.decode(latent)
    combined=torch.stack((real[:16],recon),dim=1).flatten(0,1)
    grid(combined,folder/f"{prefix}_reconstructions.png")
    weights=torch.linspace(0,1,8,device=real.device,dtype=real.dtype)
    left=latent[:4,None]
    right=latent[4:8,None]
    weights=weights[None,:,None,None]
    codes=(left*(1-weights)+right*weights).flatten(0,1)
    path=torch.cat([model.decode(chunk)[0] for chunk in codes.split(16)])
    grid(path,folder/f"{prefix}_interpolations.png")
    outside=float(((fixed_images<0)|(fixed_images>=256)).float().mean())
    return dict(sample_seed_fixed=FIXED_LATENTS,sample_seed_checkpoint=570100+step,
                images_per_unconditional_grid=64,image_range_before_display=[float(fixed_images.min()),float(fixed_images.max())],
                clipped_display_fraction=outside)
