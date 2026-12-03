import json
from dataclasses import replace
from pathlib import Path

import torch

from research.generative_flow.model import AttentionBlock,ImageGenerator,parameter_count
from research.generative_flow.pyramid import TokenStage
from research.generative_flow.pyramid_evaluate import compare_runs
from research.generative_flow.pyramid_trial import CIFAR_CONFIG
from research.generative_flow.train import Run,train


ROOT=Path(__file__).resolve().parent
CONFIG=replace(CIFAR_CONFIG,coarse_reblock=True)
UPDATES=5000
MILESTONES=(100,500,1500,3000,5000)
DEVICE="cpu"
VERIFY_ONLY=False
EVALUATE_ONLY=False


def block(width,address,heads,tokens):
    return AttentionBlock(width,address,heads,"gram",radix=tokens)


def verify():
    torch.manual_seed(1303)
    rng=torch.Generator().manual_seed(778)
    stage=TokenStage(4,(2,2),3,3,2,3,block,rng,reblock=True).double()
    plain=TokenStage(4,(2,2),3,3,2,3,block,torch.Generator().manual_seed(778)).double()
    variant={"exchange_rows","exchange_columns"}
    plain.load_state_dict({k:v for k,v in stage.state_dict().items() if k not in variant})
    shape=(1,4,12)
    x=torch.randn(shape,dtype=torch.float64)
    y=torch.randn_like(x)
    permutation=stage.exchange(x)
    torch.testing.assert_close(stage.exchange(permutation),x,rtol=0,atol=0)
    assert stage.exchange_rows.tolist()==[0,2,1,3] and stage.exchange_columns.tolist()==[0,2,1,3]
    z,d=stage(x)
    x_round,di=stage(z,inverse=True)
    inv,i=stage(y,inverse=True)
    y_round,j=stage(inv)
    jacobian=torch.autograd.functional.jacobian(lambda v:stage(v.reshape(shape))[0].reshape(-1),x.reshape(-1),vectorize=True)
    _,exact=torch.linalg.slogdet(jacobian)
    errors=torch.stack(((x_round-x).abs().max(),(y_round-y).abs().max(),(d+di).abs().max(),(i+j).abs().max(),(d-exact).abs().max())).detach()
    torch.testing.assert_close(errors,torch.zeros_like(errors),rtol=0,atol=2e-10)
    intervention=float((plain(x)[0]-z).detach().abs().max())
    assert intervention>1e-4
    torch.manual_seed(CONFIG.seed)
    shifted=ImageGenerator(CONFIG)
    torch.manual_seed(CIFAR_CONFIG.seed)
    control=ImageGenerator(CIFAR_CONFIG)
    for (name,tensor),(reference,value) in zip(shifted.named_parameters(),control.named_parameters(),strict=True):
        assert name==reference
        torch.testing.assert_close(tensor,value,rtol=0,atol=0)
    report=dict(zip(("data_cycle","prior_cycle","data_logdet_cycle","prior_logdet_cycle","ambient_logdet"),errors.tolist()))
    report.update(nontrivial_map_difference=intervention,parameters=parameter_count(shifted),matched_initial_parameters=True)
    (ROOT/"coarse_reblock_exactness.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    variant=Run(CONFIG,UPDATES,24,MILESTONES,jitter_calibration=True)
    if EVALUATE_ONLY:
        baseline=Run(CIFAR_CONFIG,UPDATES,24,MILESTONES,jitter_calibration=True)
        compare_runs((("reblocked",variant),("original",baseline)),ROOT/"coarse_reblock_evaluation.json")
        return
    verify()
    if not VERIFY_ONLY:
        train(variant,device=DEVICE)


if __name__=="__main__":
    main()
