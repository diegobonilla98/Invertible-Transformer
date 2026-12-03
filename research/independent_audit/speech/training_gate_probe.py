import json
from pathlib import Path

import torch

from research.independent_audit.speech.data import load_windows
from research.independent_audit.speech.models import SpeechFlow, standardized_nll


ROOT = Path(__file__).resolve().parent
GAINS = (1,2,4,8,16)


def run():
    torch.set_num_threads(1)
    seal = json.loads((ROOT/"train_seal.json").read_text(encoding="utf-8"))
    raw, _, _ = load_windows("train")
    calibration = torch.load(ROOT/"weights"/"calibration.pt",weights_only=True)
    x = ((raw.double()-calibration["mean"])/calibration["scale"]).float()
    observations = []
    with torch.no_grad():
        for fit in seal["fits"]:
            if fit["arm"]!="isolated" or fit["budget"]!="updates":
                continue
            weights = torch.load(ROOT/"weights"/fit["weights_file"],weights_only=True)
            for gain in GAINS:
                model = SpeechFlow("isolated")
                model.load_state_dict(weights)
                for block in model.blocks:
                    block.query.weight.mul_(gain)
                    block.key.weight.mul_(gain)
                counts = []
                changes = []
                for batch in x.split(160):
                    counts.append(model.route_counts(batch))
                    changes.append(standardized_nll(model,batch)-standardized_nll(model,batch,bypass_rotation=True))
                counts = torch.stack(counts).sum(0)
                changes = torch.cat(changes)
                observations.append(dict(seed=fit["seed"],address_multiplier=gain,
                                         active_edges_by_block=counts[:,0].int().tolist(),
                                         utterances_with_edges_by_block=counts[:,4].int().tolist(),
                                         nll_minus_bypass=float(changes.double().mean()),
                                         fraction_changed_scores=float((changes!=0).double().mean())))
    result = dict(posthoc=True,split="training only",count=len(x),gains=GAINS,observations=observations)
    (ROOT/"training_gate_probe.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print([(r["seed"],r["address_multiplier"],sum(r["active_edges_by_block"]),r["nll_minus_bypass"]) for r in observations])


if __name__=="__main__":
    run()
