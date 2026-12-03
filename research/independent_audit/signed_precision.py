import json
from pathlib import Path

import torch

from experiments import stage_e_curved_signed_wind as wind
from src.candidates.signed_fibre_transport import hyperbolic_scaling


OUTPUT = Path(__file__).with_name("signed_precision.json")


def run():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    scalar = []
    for device in ("cpu","cuda"):
        x = torch.linspace(-20,20,401,device=device,dtype=torch.float16).requires_grad_()
        for strength in (-4.0,-0.5,0.5,4.0):
            gain = torch.full_like(x,strength,requires_grad=True)
            y,ld = hyperbolic_scaling(x,gain)
            baseline = (x.detach().double().sinh() * gain.detach().double().exp()).asinh()
            slope = gain.detach().double() + x.detach().double().cosh().log() - baseline.cosh().log()
            central_before = (gain.detach().exp()*x.detach().sinh()).asinh()
            bad_before = int(((x.abs()<=16) & ~torch.isfinite(central_before)).sum())
            grads = torch.autograd.grad((y+ld).sum(),(x,gain))
            back,ild = hyperbolic_scaling(y,-gain)
            scalar.append(dict(device=device,time=strength,previous_nonfinite=bad_before,
                               finite=bool(torch.isfinite(y+ld).all() and all(torch.isfinite(g).all() for g in grads)),
                               value_error=float((y.detach()-baseline).abs().max()),log_slope_error=float((ld.detach()-slope).abs().max()),
                               closure=float((back.detach()-x.detach()).abs().max()),logdet_cycle=float((ld+ild).detach().abs().max())))
    observations = {}
    for name,prepare in (("noaa",wind.prepare_noaa),("jena",wind.prepare_jena)):
        _,_,_,prior,prefix,_,_,chart,source = prepare()
        path = wind.ROOT/name
        fresh = wind.precision(path,prefix,prior,chart,source)
        old = json.loads((path/"precision.json").read_text(encoding="utf-8"))
        changes = {model:{k:{field:float(v-old[model][k][field]) for field,v in measures.items()}
                          for k,measures in table.items() if k.startswith("torch.float16_")} for model,table in fresh.items()}
        observations[name] = dict(current=fresh,fp16_difference_from_archived=changes)
    OUTPUT.write_text(json.dumps(dict(scalar=scalar,trained=observations),indent=2,allow_nan=False),encoding="utf-8")
    assert all(r["finite"] for r in scalar)
    print(OUTPUT)


if __name__=="__main__":
    run()
