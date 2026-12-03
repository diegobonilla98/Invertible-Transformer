import hashlib
import json
from pathlib import Path

import torch

from research.generative_flow.data import id_digest,partitions,source
from research.generative_flow.interface import ENDPOINT_CORRECTION_BPD
from research.generative_flow.model import bits_per_dimension
from research.generative_flow.paired import describe
from research.generative_flow.train import RUNS,noise_like,restore_model


ROOT=Path(__file__).resolve().parent
RECORD=RUNS/"confirmation"/"cifar_005000_scores.json"
DEVICE="cuda"


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    archived=json.loads(RECORD.read_text(encoding="utf-8"))
    seal=archived["seal"]
    assert seal["test_ids_sha256"]==id_digest(partitions("cifar")["test"])
    decoded,source_sha=source("cifar",test=True)
    assert source_sha==archived["test_source_sha256"]
    reference={r["run"]:r["scores"]["test_bpd"] for r in archived["results"]}
    predictions={}
    report={}
    for candidate in seal["models"]:
        checkpoint=RUNS/candidate["run"]/candidate["file"]
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==candidate["sha256"]
        model,_=restore_model(checkpoint,DEVICE)
        rng=torch.Generator().manual_seed(486191)
        scores=[]
        for batch in decoded.split(32):
            latent,ld=model.encode(noise_like(batch,rng,DEVICE))
            scores.append(bits_per_dimension(latent,ld).double().cpu()+ENDPOINT_CORRECTION_BPD)
        values=torch.cat(scores)
        assert abs(float(values.mean())-reference[candidate["run"]])<2e-6
        predictions[model.config.arm]=values
        report[model.config.arm]=describe(values)
    paired={arm:describe(values-predictions["gram"]) for arm,values in predictions.items() if arm!="gram"}
    result=dict(count=len(decoded),scores=report,paired_minus_gram=paired,
                test_ids_sha256=seal["test_ids_sha256"],
                original_record_sha256=hashlib.sha256(RECORD.read_bytes()).hexdigest())
    (ROOT/"cifar_paired_test.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(result)


if __name__=="__main__":
    main()
