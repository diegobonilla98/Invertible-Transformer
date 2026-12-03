import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from invertible_transformer.data import partitions,source
from invertible_transformer.samples import grid,random_latents,write_samples
from invertible_transformer.train import RUNS,evaluate,restore_model


MODE="generate"
CHECKPOINT=RUNS/"cifar_gram_d12_s612_logit_dct"/"015000.pt"
DOWNLOAD_URL="https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-15000.pt"
EXPECTED_SHA256="ca1a500c966e57a80271684b961871a1f4c42f9d7a380c2fef5c13f3852313fc"
INPUT_IMAGES=()
LATENT_FILE=RUNS/"interface"/"latents.pt"
DESTINATION=RUNS/"interface"
DEVICE="cpu"
DTYPE=torch.float32
SEED=550702
COUNT=64
ENDPOINT_CORRECTION_BPD=-float(np.log2(1-2**-14))


def acquire():
    if not CHECKPOINT.exists() and DOWNLOAD_URL:
        if not EXPECTED_SHA256:
            raise ValueError("Set the published checkpoint SHA-256.")
        CHECKPOINT.parent.mkdir(parents=True,exist_ok=True)
        payload=urllib.request.urlopen(DOWNLOAD_URL,timeout=60).read()
        if hashlib.sha256(payload).hexdigest()!=EXPECTED_SHA256:
            raise ValueError("The checkpoint does not match the published SHA-256.")
        partial=CHECKPOINT.with_suffix(".pending")
        partial.write_bytes(payload)
        partial.replace(CHECKPOINT)
    if EXPECTED_SHA256 and hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise ValueError("The local checkpoint SHA-256 does not match.")


def inputs(model):
    images=[]
    for path in INPUT_IMAGES:
        with Image.open(path) as document:
            image=document.convert("L" if model.channels==1 else "RGB")
            if image.size!=(model.side,model.side):
                raise ValueError(f"{path} must have size {model.side} by {model.side}.")
            array=np.asarray(image).copy()
        if model.channels==1:
            array=array[:,:,None]
        images.append(torch.from_numpy(array).permute(2,0,1))
    return torch.stack(images).to(model.mean)+.5


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    DESTINATION.mkdir(parents=True,exist_ok=True)
    acquire()
    model,saved=restore_model(CHECKPOINT,DEVICE)
    model=model.to(dtype=DTYPE)
    if MODE=="generate":
        values=random_latents(COUNT,model,SEED)
        pictures=torch.cat([model.decode(v)[0] for v in values.split(16)])
        grid(pictures,DESTINATION/"generated.png")
    elif MODE=="encode":
        z,ld=model.encode(inputs(model))
        torch.save(dict(latents=z.cpu(),logdet=ld.cpu()),LATENT_FILE)
    elif MODE=="decode":
        state=torch.load(LATENT_FILE,weights_only=True,map_location="cpu")
        result=model.decode(state["latents"].to(model.mean))[0]
        grid(result,DESTINATION/"decoded.png")
    elif MODE=="interpolate":
        first,second=model.encode(inputs(model))[0].unbind()
        weights=torch.linspace(0,1,COUNT,device=first.device,dtype=first.dtype)[:,None,None]
        grid(model.decode(first+(second-first)*weights)[0],DESTINATION/"interpolated.png")
    elif MODE=="evaluate":
        images,sha=source(model.config.dataset)
        assert sha==saved["source_sha256"]
        report,probe=evaluate(model,images[partitions(model.config.dataset)["validation"]],DEVICE)
        report["validation_bpd"]+=ENDPOINT_CORRECTION_BPD
        report.update(write_samples(model,probe,DESTINATION,saved["step"]))
        (DESTINATION/"evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
        print(report)
    else:
        raise ValueError(f"Unknown operation {MODE}")


if __name__=="__main__":
    main()
