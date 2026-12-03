import json

import torch

from research.attention_discovery import synthetic
from src.candidates.tiled_resolvent import TileResolvent


def build(arm):
    return TileResolvent(synthetic.ADDRESS, synthetic.CHANNELS, heads=3, radix=4, static=arm=="tiled_static")


def run():
    torch.set_num_threads(1)
    weights = synthetic.teacher_weights()
    held = {length: synthetic.batch(192,length,torch.Generator().manual_seed(57500+length),weights)
            for length in synthetic.LENGTHS}
    results = []
    for seed in synthetic.SEEDS:
        rng = torch.Generator().manual_seed(seed+100300)
        examples = [synthetic.batch(synthetic.BATCH,synthetic.TRAIN,rng,weights)[:3] for _ in range(synthetic.STEPS)]
        for objective in ("paired","likelihood"):
            for arm in ("tiled","tiled_static"):
                model, elapsed = synthetic.fit(arm,objective,seed,examples,build)
                observations = {length:synthetic.evaluate(model,held[length],seed,length) for length in synthetic.LENGTHS}
                record = dict(seed=seed,arm=arm,objective=objective,train_seconds=elapsed,evaluation=observations,
                              parameters=sum(p.numel() for p in model.parameters()),
                              weights={k:v.tolist() for k,v in model.state_dict().items()})
                results.append(record)
                print(seed,objective,arm,[(n,round(r["forward"],5),round(r["exact_excess_nats_coordinate"],5)) for n,r in observations.items()],flush=True)
    (synthetic.ROOT/"tiled_results.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")


if __name__=="__main__":
    run()
