import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from research.generative_flow.coherence_probe import neighborhoods
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_evaluate import components
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_trial import CONFIG,matched_control
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=1024
SAMPLE_COUNT=512
SAMPLE_SEED=942303


def key(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    data,sha=source(CONFIG.dataset)
    held=data[partitions(CONFIG.dataset)["validation"][:COUNT]]
    continuous=noise_like(held,torch.Generator().manual_seed(486191),"cpu")
    del data
    arms={}
    for name,config in (("hierarchy",CONFIG),("flat",matched_control(CONFIG))):
        folder=RUNS/Run(config,0,48,(),jitter_calibration=True).name
        arms[name]={int(path.stem):path for path in folder.glob("[0-9]*.pt")}
    common=sorted(set(arms["hierarchy"])&set(arms["flat"]))
    if not common:
        raise ValueError("The hierarchy and flat control have no common checkpoint.")
    output=ROOT/"pyramid_evaluation.json"
    spec=dict(validation_count=COUNT,gaussian_samples=SAMPLE_COUNT,gaussian_seed=SAMPLE_SEED,source_sha256=sha,spatial_stride=4)
    report=dict(spec=spec,
                held=components(held[:SAMPLE_COUNT]),held_coarse=components(avg_pool2d(held[:SAMPLE_COUNT].float(),4,4)),stages={})
    old=json.loads(output.read_text(encoding="utf-8")) if output.exists() else {}
    stages=report["stages"]
    if old.get("spec")==spec:
        stages.update(old["stages"])
    for step in common:
        fingerprints={arm:key(checkpoints[step]) for arm,checkpoints in arms.items()}
        cached=stages.get(str(step),{})
        if all(cached.get(arm,{}).get("sha256")==digest for arm,digest in fingerprints.items()):
            continue
        records={}
        scores={}
        for arm,checkpoints in arms.items():
            flow,saved=restore_model(checkpoints[step],"cpu")
            assert saved["source_sha256"]==sha
            native=torch.cat([bits_per_dimension(*flow.encode(x)) for x in continuous.split(32)]).double()
            scores[arm]=native+ENDPOINT_CORRECTION_BPD
            noise=random_latents(SAMPLE_COUNT,flow,SAMPLE_SEED)
            images=torch.cat([flow.decode(x)[0] for x in noise.split(16)])
            displayed=images.floor().clamp(0,255)
            records[arm]=dict(bpd=describe(scores[arm]),foreground=components(displayed),
                              coarse_foreground=components(avg_pool2d(displayed,4,4)),spatial=neighborhoods(images,4),
                              sha256=fingerprints[arm],
                              checkpoint=f"{checkpoints[step].parent.name}/{checkpoints[step].name}")
        records["hierarchy_minus_flat_bpd"]=describe(scores["hierarchy"]-scores["flat"])
        stages[str(step)]=records
        print(step,records,flush=True)
    partial=output.with_suffix(".pending")
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(output)


if __name__=="__main__":
    main()
