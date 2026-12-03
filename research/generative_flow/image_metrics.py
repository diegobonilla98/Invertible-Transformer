import hashlib
import json
from pathlib import Path

import torch
import torch_fidelity
from torch.utils.data import Dataset

from research.generative_flow.data import source
from research.generative_flow.train import RUNS,restore_model


CHECKPOINT=RUNS/"cifar_gram_d12_s612_logit_dct"/"010000.pt"
OUTPUT=RUNS/"cifar_inception_metrics.json"
SAMPLES=50000
SEED=89171
DEVICE="cuda"


class Pixels(Dataset):
    def __init__(self,tensor):
        self.tensor=tensor

    def __len__(self):
        return len(self.tensor)

    def __getitem__(self,index):
        return self.tensor[index]


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    model,saved=restore_model(CHECKPOINT,DEVICE)
    if model.config.dataset!="cifar":
        raise ValueError("This protocol uses CIFAR-10 and RGB Inception features.")
    reference,source_sha=source("cifar")
    rng=torch.Generator().manual_seed(SEED)
    generated=torch.empty((SAMPLES,3,32,32),dtype=torch.uint8)
    for low in range(0,SAMPLES,32):
        high=min(low+32,SAMPLES)
        gaussian=torch.randn(high-low,16,model.width,generator=rng).to(model.mean)
        pixels=model.decode(gaussian)[0]
        generated[low:high]=pixels.floor().clamp(0,255).cpu().to(torch.uint8)
    result=torch_fidelity.calculate_metrics(input1=Pixels(generated),input2=Pixels(reference),
        cuda=DEVICE.startswith("cuda"),isc=False,fid=True,kid=True,verbose=False,
        feature_extractor="inception-v3-compat",kid_subsets=100,kid_subset_size=1000,rng_seed=SEED)
    data=dict(step=saved["step"],checkpoint_sha256=hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
              reference_sha256=source_sha,reference_set="CIFAR-10 official training images",
              reference_count=len(reference),generated_count=SAMPLES,gaussian_seed=SEED,
              feature_extractor="torch-fidelity inception-v3-compat, layer 2048",
              kid_subsets=100,kid_subset_size=1000,metrics={key:float(value) for key,value in result.items()})
    OUTPUT.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
    print(data)


if __name__=="__main__":
    main()
