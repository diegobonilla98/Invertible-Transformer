import hashlib
import json
from pathlib import Path

import torch

from research.generative_flow.data import confirmation_ids,id_digest,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.train import RUNS,evaluate,restore_model


DATASET="mnist"
SELECTED=(RUNS/"mnist_gram_d6_s612_copula"/"002000.pt",)
OUTPUT=RUNS/"confirmation"
DEVICE="cuda"
COHORT=0


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    subset=confirmation_ids(DATASET,COHORT)
    prefix=DATASET+"_"+SELECTED[0].stem
    files=[dict(run=p.parent.name,file=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in SELECTED]
    lock=OUTPUT/f"{prefix}_seal.json"
    seal=dict(dataset=DATASET,models=files,test_ids_sha256=id_digest(subset),draws=1,size=len(subset))
    if COHORT:
        seal["cohort"]=COHORT
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8"))!=seal:
            raise ValueError(f"Confirmation settings do not match {lock}.")
    else:
        lock.write_text(json.dumps(seal,indent=2),encoding="utf-8")
    pixels,test_sha=source(DATASET,test=True,test_ids=subset)
    outputs=[]
    for path in SELECTED:
        model,_=restore_model(path,DEVICE)
        assert model.config.dataset==DATASET
        scores,_=evaluate(model,pixels,DEVICE)
        scores["test_bpd"]=scores.pop("validation_bpd")+ENDPOINT_CORRECTION_BPD
        outputs.append(dict(run=path.parent.name,weights=path.name,scores=scores))
    result=dict(seal=seal,test_source_sha256=test_sha,results=outputs)
    (OUTPUT/f"{prefix}_scores.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
