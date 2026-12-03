import hashlib
import json
from dataclasses import asdict,replace
from pathlib import Path

import torch

from research.generative_flow.coarse_covariance_probe import FIT_COUNT,FIT_NOISE_SEED,REGULARIZATION
from research.generative_flow.coarse_covariance_probe import color_top,fit_for_bands,fit_for_model
from research.generative_flow.data import partitions,source
from research.generative_flow.model import ImageGenerator
from research.generative_flow.pyramid_trial import CIFAR_CONFIG,CONFIG
from research.generative_flow.replay import accurate
from research.generative_flow.samples import grid,random_latents
from research.generative_flow.train import RUNS,Run,noise_like,restore_model,write_checkpoint


ROOT=Path(__file__).resolve().parent
STEP=5000
BASE_CONFIG=CIFAR_CONFIG
BANDS=1
EXPECTED_FACTOR_SHA256={
    ("cifar",1):"b8cfb5b7f8921b711b39de5386bf7890d2385591b38be9fca5e7343c7f7b44cc",
    ("mnist",2):"40b65596bab69db93ca20b13c9eec4d69a4ff5d6347bf098669e55cac07e518a",
}
GRID_SEED=942303
NUMERICAL_DRAWS=256
HELD_DRAWS=32


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def fingerprint(center,lower):
    digest=hashlib.sha256()
    for array in (center,lower):
        digest.update(array.contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def numerical_check(model,held):
    independent=random_latents(NUMERICAL_DRAWS,model,643901)
    latent_errors=[]
    latent_logdet_errors=[]
    pixel_errors=[]
    pixel_logdet_errors=[]
    valid_count=0
    for z in independent.split(16):
        values,ild=model.transform(z,inverse=True)
        recovered,ld=model.transform(values)
        latent_errors.append(float((recovered-z).abs().max()))
        latent_logdet_errors.append(float((ld+ild).abs().max()))
        pixels,j=model.decode(z)
        valid=((pixels>0)&(pixels<256)&torch.isfinite(pixels)).flatten(1).all(-1)
        valid_count+=int(valid.sum())
        if valid.any():
            returned,k=model.encode(pixels[valid])
            pixel_errors.append(float((returned-z[valid]).abs().max()))
            pixel_logdet_errors.append(float((j[valid]+k).abs().max()))
    tolerance=2e-8 if model.mean.dtype==torch.float64 else .01
    assert max(latent_errors)<tolerance and max(latent_logdet_errors)<tolerance
    held=held.to(model.mean)
    encoded,ld=model.encode(held)
    reconstructed,ild=model.decode(encoded)
    held_error=float((reconstructed-held).abs().max())
    held_logdet_error=float((ld+ild).abs().max())
    assert held_error<tolerance and held_logdet_error<tolerance
    return dict(prelogit_cycle_max=max(latent_errors),prelogit_logdet_cycle_max=max(latent_logdet_errors),
                independent_draws=len(independent),independent_draws_inside_pixel_chart=valid_count,
                pixel_cycle_max=max(pixel_errors,default=None),pixel_logdet_cycle_max=max(pixel_logdet_errors,default=None),
                held_count=len(held),held_pixel_cycle_max=held_error,held_logdet_cycle_max=held_logdet_error)


def held_images(data,dataset="cifar"):
    ids=partitions(dataset)["validation"][:HELD_DRAWS]
    return noise_like(data[ids],torch.Generator().manual_seed(486191),"cpu")


@torch.no_grad()
def main():
    torch.set_num_threads(3 if BASE_CONFIG.dataset==CONFIG.dataset else 2)
    parent_run=Run(BASE_CONFIG,0,24,(),jitter_calibration=True)
    parent=RUNS/parent_run.name/f"{STEP:06d}.pt"
    original,saved=restore_model(parent,"cpu")
    data,digest=source(BASE_CONFIG.dataset)
    if saved["source_sha256"]!=digest:
        raise ValueError(f"Source mismatch for {parent}.")
    center,_,lower=fit_for_model(original,data) if BANDS==1 else fit_for_bands(original,data,BANDS)
    factor_hash=fingerprint(center,lower)
    expected=EXPECTED_FACTOR_SHA256.get((BASE_CONFIG.dataset,BANDS))
    if expected and factor_hash!=expected:
        raise ValueError("The fitted covariance differs from the scored calibration.")
    config=replace(BASE_CONFIG,coarse_affine=True,coarse_affine_bands=BANDS)
    run=replace(parent_run,model=config)
    folder=RUNS/run.name
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{STEP:06d}.pt"
    calibrated=ImageGenerator(config)
    state=saved["model"]|{"coarse_affine.center":center,"coarse_affine.lower":lower}
    calibrated.load_state_dict(state)
    init=dict(factor_sha256=factor_hash,parent_sha256=sha256(parent),fit_count=FIT_COUNT,affine_bands=BANDS,
              dequantization_seed=FIT_NOISE_SEED,regularization=REGULARIZATION)
    record=saved|dict(model=calibrated.state_dict(),coarse_affine_calibration=init,run=saved["run"]|{"model":asdict(config)})
    write_checkpoint(path,record)
    bundled,_=restore_model(path,"cpu")
    prior=random_latents(64,original,GRID_SEED)
    reference=torch.cat([original.decode(chunk)[0] for chunk in color_top(prior,center,lower).split(16)])
    generated=torch.cat([bundled.decode(chunk)[0] for chunk in prior.split(16)])
    torch.testing.assert_close(generated,reference,atol=0,rtol=0)
    grid(generated,folder/"fixed_gaussian.png")
    held=held_images(data,BASE_CONFIG.dataset)
    checks=dict(fp32=numerical_check(bundled,held),fp64=numerical_check(accurate(bundled),held))
    report=init|dict(checkpoint=path.relative_to(RUNS).as_posix(),checkpoint_sha256=sha256(path),source_sha256=digest,
                     reproduces_scored_sampling=True,numerics=checks)
    name="coarse_covariance_checkpoint.json" if BASE_CONFIG.dataset=="cifar" else "mnist_band_covariance_checkpoint.json"
    (ROOT/name).write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(report,flush=True)


if __name__=="__main__":
    main()
