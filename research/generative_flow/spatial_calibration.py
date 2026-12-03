import json
from pathlib import Path

import torch

from research.generative_flow.coherence_probe import neighborhoods
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_evaluate import components
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,calibrate_features,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
CASES=("mnist_gram_d6_s612_copula","mnist_gram_d6_s612_copula_spatial")
COUNT=1024
SEED=90515
GAUSSIAN_COUNT=512
GAUSSIAN_SEED=942303


def score(encode,images):
    values=[]
    for batch in images.split(32):
        z,ld=encode(batch)
        values.append(bits_per_dimension(z,ld).double())
    return float(torch.cat(values).mean())+ENDPOINT_CORRECTION_BPD


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    raw,sha=source("mnist")
    split=partitions("mnist")
    held=raw[split["validation"][:COUNT]]
    jittered=noise_like(held,torch.Generator().manual_seed(SEED),"cpu")
    midpoint=held.float()+.5
    result=dict(count=COUNT,jitter_seed=SEED,gaussian_count=GAUSSIAN_COUNT,gaussian_seed=GAUSSIAN_SEED,
                held_foreground=components(held[:GAUSSIAN_COUNT]),models={})
    for folder in CASES:
        path=sorted((RUNS/folder).glob("[0-9]*.pt"))[-1]
        model,saved=restore_model(path,"cpu")
        assert saved["source_sha256"]==sha
        midpoint_coordinates=torch.cat([model.preprocess(x)[0] for x in midpoint.split(32)])
        jittered_coordinates=torch.cat([model.preprocess(x)[0] for x in jittered.split(32)])
        spread=jittered_coordinates.std(0)
        by_token=spread.square().mean(-1).sqrt()
        result["models"][folder]=dict(checkpoint_step=saved["step"],midpoint_rms=float(midpoint_coordinates.square().mean().sqrt()),
             jittered_rms=float(jittered_coordinates.square().mean().sqrt()),dequantization_std_by_token=by_token.tolist(),
             dequantization_std_above_two=int((spread>2).sum()),maximum_dequantization_std=float(spread.max()),
             chart_calibration_sigma_at_floor=int((model.std<=.08001).sum()),
             midpoint_calibrated_chart_bpd=score(model.preprocess,jittered))
        calibrate_features(model,raw,split["train"],True)
        corrected=torch.cat([model.preprocess(x)[0] for x in jittered.split(32)])
        by_token=corrected.std(0).square().mean(-1).sqrt()
        result["models"][folder].update(corrected_jittered_rms=float(corrected.square().mean().sqrt()),
                                       corrected_jittered_std_by_token=by_token.tolist(),
                                       jitter_calibrated_chart_bpd=score(model.preprocess,jittered))
        fresh=sorted((RUNS/(folder+"_jitter_calibration")).glob("[0-9]*.pt"))
        if fresh:
            trained,metadata=restore_model(fresh[-1],"cpu")
            noise=random_latents(GAUSSIAN_COUNT,trained,GAUSSIAN_SEED)
            generated=torch.cat([trained.decode(batch)[0] for batch in noise.split(16)])
            result["models"][folder]["jitter_calibrated_trained"]=dict(step=metadata["step"],bpd=score(trained.encode,jittered),
                chart_bpd=score(trained.preprocess,jittered),foreground=components(generated),
                generated=neighborhoods(generated,trained.tile))
    (ROOT/"spatial_calibration.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(result,flush=True)


if __name__=="__main__":
    main()
