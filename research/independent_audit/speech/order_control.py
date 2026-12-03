import hashlib
import json
import math
from pathlib import Path

import torch

from research.independent_audit.speech.data import load_windows
from research.independent_audit.speech.models import SpeechFlow, standardized_nll


ROOT = Path(__file__).resolve().parent
GAUSSIAN_SEAL = ROOT / "gaussian_seal.json"
ORDER = [7,0,6,1,5,2,4,3]
RIDGE = 0.001


def train_seal():
    train, _, metadata = load_windows("train")
    train = train.double()
    center = train.mean((0,1))
    scale = train.std((0,1),unbiased=False).clamp_min(0.01)
    samples = (train-center)/scale
    count,tokens,width = samples.shape
    vectors = samples.flatten(1)
    position_mean = vectors.mean(0)
    centered = vectors-position_mean
    covariance = centered.mT@centered/count
    shared_mean = samples.mean((0,1))
    frames = samples-shared_mean
    flat = frames.flatten(0,1)
    within = flat.mT@flat/(count*tokens)
    sums = frames.sum(1)
    between = (sums.mT@sums/count - tokens*within)/(tokens*(tokens-1))
    identity = torch.eye(tokens,dtype=train.dtype)
    exchangeable = torch.kron(identity,within-between) + between.repeat(tokens,tokens)
    ridge = RIDGE * torch.eye(tokens*width,dtype=train.dtype)
    full_factor = torch.linalg.cholesky(covariance+ridge)
    shared_factor = torch.linalg.cholesky(exchangeable+ridge)
    seal = dict(source=metadata["sha256"],train_count=count,mean=center.tolist(),scale=scale.tolist(),
                gaussian_full=dict(mean=position_mean.tolist(),factor=full_factor.tolist()),
                gaussian_exchangeable=dict(mean=shared_mean.repeat(tokens).tolist(),factor=shared_factor.tolist()))
    if GAUSSIAN_SEAL.exists():
        existing = json.loads(GAUSSIAN_SEAL.read_text(encoding="utf-8"))
        for key in ("gaussian_full","gaussian_exchangeable"):
            torch.testing.assert_close(torch.tensor(existing[key]["factor"]),torch.tensor(seal[key]["factor"]))
    else:
        GAUSSIAN_SEAL.write_text(json.dumps(seal,separators=(",",":"),allow_nan=False),encoding="utf-8")


def nll(x, mean, lower, correction):
    centered = x.flatten(1)-mean
    z = torch.linalg.solve_triangular(lower,centered.mT,upper=False).mT
    return (0.5*(z.square().mean(1)+math.log(2*math.pi)) + lower.diagonal().log().mean() + correction)


def evaluate():
    if not (ROOT/"train_seal.json").is_file():
        raise FileNotFoundError("Neural training seal is required before acoustic held evaluation.")
    seal = json.loads(GAUSSIAN_SEAL.read_text(encoding="utf-8"))
    test, digits, metadata = load_windows("test")
    center = torch.tensor(seal["mean"],dtype=torch.float64)
    scale = torch.tensor(seal["scale"],dtype=torch.float64)
    x = (test.double()-center)/scale
    order_scores = {}
    for arm in ("gaussian_full","gaussian_exchangeable","diagonal"):
        if arm=="diagonal":
            mean = torch.zeros(96,dtype=x.dtype)
            lower = torch.eye(96,dtype=x.dtype)
        else:
            mean = torch.tensor(seal[arm]["mean"],dtype=x.dtype)
            lower = torch.tensor(seal[arm]["factor"],dtype=x.dtype)
        original = nll(x,mean,lower,scale.log().mean())
        shuffled = nll(x[:,ORDER],mean,lower,scale.log().mean())
        order_scores[arm] = dict(nll=float(original.mean()),permuted=float(shuffled.mean()),
                                 maximum_permutation_change=float((original-shuffled).abs().max()),
                                 per_digit_nll=[float(original[digits==d].mean()) for d in range(10)],
                                 per_digit_permutation_delta=[float((shuffled-original)[digits==d].mean()) for d in range(10)])
    neural_seal = json.loads((ROOT/"train_seal.json").read_text(encoding="utf-8"))
    sampled = x[torch.linspace(0,len(x)-1,37).long()]
    neural_invariance = []
    with torch.no_grad():
        for fit in neural_seal["fits"]:
            model = SpeechFlow(fit["arm"]).double()
            model.load_state_dict(torch.load(ROOT/"weights"/fit["weights_file"],weights_only=True))
            original = standardized_nll(model,sampled)
            shuffled = standardized_nll(model,sampled[:,ORDER])
            neural_invariance.append(dict(arm=fit["arm"],seed=fit["seed"],budget=fit["budget"],
                                          maximum_permutation_change=float((original-shuffled).abs().max())))
    result = dict(held=metadata["eligible_count"],seal_sha256=hashlib.sha256(GAUSSIAN_SEAL.read_bytes()).hexdigest(),
                  permutation=ORDER,arms=order_scores,neural_fixtures=neural_invariance)
    (ROOT/"order_control_results.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    assert order_scores["gaussian_exchangeable"]["maximum_permutation_change"]<1e-10
    assert order_scores["diagonal"]["maximum_permutation_change"]<1e-10
    assert max(r["maximum_permutation_change"] for r in neural_invariance)<1e-10
    print({name:(v["nll"],v["permuted"]) for name,v in order_scores.items()})


if __name__=="__main__":
    torch.set_num_threads(1)
    train_seal()
    if (ROOT/"train_seal.json").exists():
        evaluate()
