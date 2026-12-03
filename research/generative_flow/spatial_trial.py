import json
from dataclasses import replace

import torch
from scipy.fft import dctn

from research.generative_flow.data import source
from research.generative_flow.model import ImageGenerator,ModelConfig
from research.generative_flow.replay import accurate
from research.generative_flow.train import RUNS,Run,train


UPDATES=5000
MILESTONES=(100,500,1500,3000,5000)
CONFIG=ModelConfig("mnist","gram",6,612,preprocessing="copula",spatial_tokens=True)
JITTER_CALIBRATION=True


def verify():
    model=accurate(ImageGenerator(CONFIG))
    rng=torch.Generator().manual_seed(92071)
    image=torch.randn(1,1,28,28,dtype=torch.float64,generator=rng)
    expected=[]
    for row in range(0,28,7):
        for column in range(0,28,7):
            tile=image[0,0,row:row+7,column:column+7]
            expected.append(torch.as_tensor(dctn(tile.numpy(),norm="ortho")).flatten())
    reference=torch.stack(expected).unsqueeze(0)
    result=model.pixels_to_coefficients(image)
    delta=float((reference-result).abs().max())
    reconstruction=float((model.coefficients_to_pixels(result)-image).abs().max())
    jacobian=torch.kron(model.dct,model.dct)
    determinant=float((16*torch.linalg.slogdet(jacobian).logabsdet-model.frequency_ld).abs())
    assert delta<1e-6 and reconstruction<1e-12 and determinant<1e-12
    report=dict(scipy_patch_dct_max=delta,pixel_reconstruction_max=reconstruction,logdet_discrepancy=determinant)
    RUNS.mkdir(parents=True,exist_ok=True)
    (RUNS/"spatial_verification.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    verify()
    data=source("mnist")
    train(Run(CONFIG,UPDATES,48,MILESTONES,jitter_calibration=JITTER_CALIBRATION),data)
    if JITTER_CALIBRATION:
        train(Run(replace(CONFIG,spatial_tokens=False),UPDATES,48,MILESTONES,jitter_calibration=True),data)
