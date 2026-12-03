import json
from pathlib import Path

import torch

from research.generative_flow.model import AttentionBlock,positions


ROOT=Path(__file__).resolve().parent


def main():
    torch.manual_seed(772)
    torch.set_num_threads(2)
    results={}
    pos=positions().double().unsqueeze(0)
    shape=(1,16,4)
    for kind in ("gram","directional"):
        candidate=AttentionBlock(4,1,3,kind,True).double()
        with torch.no_grad():
            candidate.energy_scale.normal_(std=.25)
        for static in (False,True):
            x=torch.randn(shape,dtype=torch.float64)
            y=torch.randn_like(x)
            encoded,ld=candidate(x,pos,False,static=static)
            recovered,reverse=candidate(encoded,pos,True,static=static)
            decoded,ild=candidate(y,pos,True,static=static)
            closed,forward=candidate(decoded,pos,False,static=static)
            ambient=torch.autograd.functional.jacobian(lambda v:candidate(v.reshape(shape),pos,False,static=static)[0].flatten(),x.flatten(),vectorize=True)
            _,det=torch.linalg.slogdet(ambient)
            errors=torch.stack(((recovered-x).abs().max(),(closed-y).abs().max(),(ld+reverse).abs().max(),
                                (ild+forward).abs().max(),(det-ld).abs().max())).detach()
            torch.testing.assert_close(errors,torch.zeros_like(errors),rtol=0,atol=2e-10)
            result=dict(zip(("image_cycle","prior_cycle","image_ld_cycle","prior_ld_cycle","ambient_ld"),errors.tolist()))
            results[f"{kind}_{'static' if static else 'dynamic'}"]=result
    (ROOT/"energy_exactness.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
    print(results,flush=True)


if __name__=="__main__":
    main()
