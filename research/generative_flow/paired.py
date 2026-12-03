import json
from pathlib import Path

import torch

from research.generative_flow.data import partitions,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
DEVICE="cuda"
STAGES=(1000,2500,5000,7500,10000)
VALIDATION_COUNT=1024
MODELS=("gram_d12","directional_d12","coupling_d12","gram_d3","static_d12")
MODEL_DIRECTORIES={}


def describe(x):
    return dict(mean=float(x.mean()),standard_error=float(x.std(unbiased=True)/len(x)**.5))


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    raw,digest=source("cifar")
    validation=raw[partitions("cifar")["validation"][:VALIDATION_COUNT]]
    del raw
    result={}
    for step in STAGES:
        scores={}
        mismatches={}
        for name in MODELS:
            directory=MODEL_DIRECTORIES.get(name,f"cifar_{name}_s612_logit_dct")
            path=RUNS/directory/f"{step:06d}.pt"
            if not path.exists():
                continue
            model,saved=restore_model(path,DEVICE)
            assert saved["source_sha256"]==digest
            rng=torch.Generator().manual_seed(486191)
            out=[]
            changed=[]
            for block in validation.split(32):
                inputs=noise_like(block,rng,DEVICE)
                z,ld=model.encode(inputs)
                native=bits_per_dimension(z,ld).double().cpu()+ENDPOINT_CORRECTION_BPD
                out.append(native)
                if model.config.arm in ("gram","directional","static") and len(out)<=8:
                    remixed,rl=model.encode(inputs,mismatch=True)
                    changed.append(bits_per_dimension(remixed,rl).double().cpu()+ENDPOINT_CORRECTION_BPD-native)
            scores[name]=torch.cat(out)
            if changed:
                mismatches[name]=describe(torch.cat(changed))
        if "gram_d12" in scores:
            result[step]=dict(scores={arm:describe(values) for arm,values in scores.items()},mismatched_routing_bpd=mismatches,
                              paired_minus_gram={arm:describe(values-scores["gram_d12"]) for arm,values in scores.items() if arm!="gram_d12"})
    (ROOT/"paired_validation.json").write_text(json.dumps(dict(validation_count=len(validation),stages=result),
                 indent=2,allow_nan=False),encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
