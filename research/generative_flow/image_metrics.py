import hashlib
import json
from pathlib import Path

import torch
import torch_fidelity
from torch.utils.data import Dataset

from research.generative_flow.data import source
from research.generative_flow.train import RUNS,restore_model


CHECKPOINTS=tuple(RUNS/f"cifar_{arm}_d12_s612_logit_dct"/"010000.pt" for arm in ("gram","coupling"))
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


def score(checkpoint,reference,source_sha):
    model,saved=restore_model(checkpoint,DEVICE)
    if model.config.dataset!="cifar":
        raise ValueError("This protocol uses CIFAR-10 and RGB Inception features.")
    rng=torch.Generator().manual_seed(SEED)
    generated=torch.empty((SAMPLES,3,32,32),dtype=torch.uint8)
    for low in range(0,SAMPLES,32):
        high=min(low+32,SAMPLES)
        gaussian=torch.randn(high-low,16,model.width,generator=rng).to(model.mean)
        pixels=model.decode(gaussian)[0]
        generated[low:high]=pixels.floor().clamp(0,255).cpu().to(torch.uint8)
    print(checkpoint.parent.name,"generated",len(generated),flush=True)
    result=torch_fidelity.calculate_metrics(input1=Pixels(generated),input2=Pixels(reference),
        cuda=DEVICE.startswith("cuda"),isc=False,fid=True,kid=True,verbose=False,
        feature_extractor="inception-v3-compat",kid_subsets=100,kid_subset_size=1000,rng_seed=SEED,
        input2_cache_name=f"cifar10-train-{source_sha[:16]}",cache_root=str(RUNS/"fidelity_cache"),
        batch_size=32,save_cpu_ram=True)
    return dict(step=saved["step"],checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              reference_sha256=source_sha,reference_set="CIFAR-10 official training images",
              reference_count=len(reference),generated_count=SAMPLES,gaussian_seed=SEED,
              feature_extractor="torch-fidelity inception-v3-compat, layer 2048",
              kid_subsets=100,kid_subset_size=1000,metrics={key:float(value) for key,value in result.items()})


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    reference,source_sha=source("cifar")
    data=json.loads(OUTPUT.read_text(encoding="utf-8")) if OUTPUT.exists() else {}
    for path in CHECKPOINTS:
        key=f"{path.parent.name}/{path.stem}"
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        previous=data.get(key,{})
        if (previous.get("checkpoint_sha256")==digest and previous.get("reference_sha256")==source_sha and
                previous.get("generated_count")==SAMPLES and previous.get("gaussian_seed")==SEED):
            print(previous,flush=True)
            continue
        data[key]=score(path,reference,source_sha)
        OUTPUT.write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
        print(data[key],flush=True)


if __name__=="__main__":
    main()
