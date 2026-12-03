import hashlib
import json
from pathlib import Path

import torch
from torch.nn.functional import avg_pool2d

from research.generative_flow.coherence_probe import neighborhoods
from research.generative_flow.coarse_structure import scale_record
from research.generative_flow.data import partitions,source
from research.generative_flow.energy_evaluate import component_rows,components
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.pyramid_trial import CIFAR_CONFIG,CONFIG,matched_control
from research.generative_flow.samples import random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
COUNT=1024
SAMPLE_COUNT=512
SAMPLE_SEED=942303
CIFAR=False


def key(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


@torch.no_grad()
def compare_runs(runs,output):
    torch.set_num_threads(2)
    left,right=runs
    primary,comparator=left[0],right[0]
    dataset=left[1].model.dataset
    assert dataset==right[1].model.dataset
    mnist=dataset=="mnist"
    stride=4 if mnist else 8
    data,sha=source(dataset)
    held=data[partitions(dataset)["validation"][:COUNT]]
    continuous=noise_like(held,torch.Generator().manual_seed(486191),"cpu")
    del data
    arms={}
    for name,run in runs:
        folder=RUNS/run.name
        arms[name]={int(path.stem):path for path in folder.glob("[0-9]*.pt")}
    common=sorted(set(arms[primary])&set(arms[comparator]))
    if not common:
        raise ValueError("The two models have no common checkpoint.")
    spec=dict(validation_count=COUNT,gaussian_samples=SAMPLE_COUNT,gaussian_seed=SAMPLE_SEED,source_sha256=sha,
              spatial_stride=stride,paired_morphology=mnist)
    report=dict(spec=spec,stages={})
    validation=held[:SAMPLE_COUNT].float()
    if mnist:
        report["held"]=components(validation)
        report["held_coarse"]=components(avg_pool2d(validation,4,4))
    else:
        report["held"]=dict(spatial=neighborhoods(continuous[:SAMPLE_COUNT],stride),bands=scale_record(validation))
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
        morphology={}
        for arm,checkpoints in arms.items():
            flow,saved=restore_model(checkpoints[step],"cpu")
            assert saved["source_sha256"]==sha
            native=torch.cat([bits_per_dimension(*flow.encode(x)) for x in continuous.split(32)]).double()
            scores[arm]=native+ENDPOINT_CORRECTION_BPD
            noise=random_latents(SAMPLE_COUNT,flow,SAMPLE_SEED)
            images=torch.cat([flow.decode(x)[0] for x in noise.split(16)])
            displayed=images.floor().clamp(0,255)
            records[arm]=dict(bpd=describe(scores[arm]),spatial=neighborhoods(images,stride),sha256=fingerprints[arm],
                              checkpoint=f"{checkpoints[step].parent.name}/{checkpoints[step].name}")
            if mnist:
                coarse=avg_pool2d(displayed,4,4)
                morphology[arm]=(torch.from_numpy(component_rows(displayed)[:,1]),torch.from_numpy(component_rows(coarse)[:,1]))
                records[arm].update(foreground=components(displayed),coarse_foreground=components(coarse))
            else:
                records[arm]["bands"]=scale_record(displayed)
        records[f"{primary}_minus_{comparator}_bpd"]=describe(scores[primary]-scores[comparator])
        if mnist:
            records[f"{primary}_minus_{comparator}_foreground_fraction"]=describe(morphology[primary][0]-morphology[comparator][0])
            records[f"{primary}_minus_{comparator}_coarse_fraction"]=describe(morphology[primary][1]-morphology[comparator][1])
        stages[str(step)]=records
        print(step,primary,records[primary]["bpd"]["mean"],comparator,records[comparator]["bpd"]["mean"],flush=True)
    partial=output.with_suffix(".pending")
    partial.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    partial.replace(output)


def main():
    candidate=CIFAR_CONFIG if CIFAR else CONFIG
    batch=24 if CIFAR else 48
    runs=tuple((name,Run(config,0,batch,(),jitter_calibration=True))
               for name,config in (("hierarchy",candidate),("flat",matched_control(candidate))))
    record="pyramid_cifar_evaluation.json" if CIFAR else "pyramid_evaluation.json"
    compare_runs(runs,ROOT/record)


if __name__=="__main__":
    main()
