import copy
import json
import math
from pathlib import Path

import torch

from src.architectures.hybrid import MixedTorus
from src.candidates.edge import EdgeAttention
from src.candidates.seed import ExponentialSeed, GramCayley
from src.evaluators.mathematics import jacobian, relative_error


ROOT = Path(__file__).parent / "results"
METRICS = (
    "forward_inverse", "inverse_forward", "logdet_closure", "float32_full_logdet_disagreement",
    "float64_full_logdet_disagreement",
)


def measure(model, reference, x, independent, explicit):
    with torch.no_grad():
        y, logdet = model(x)
        recovered, inverse_logdet = model.inverse(y)
        independently_inverted, _ = model.inverse(independent)
        independently_forward, _ = model(independently_inverted)
        result = {
            "forward_inverse": relative_error(recovered, x),
            "inverse_forward": relative_error(independently_forward, independent),
            "logdet_closure": float((logdet + inverse_logdet).abs()),
        }
        inputs_finite = bool(torch.isfinite(y).all() and torch.isfinite(recovered).all()
                             and torch.isfinite(independently_forward).all())
    if explicit and inputs_finite:
        j32 = jacobian(model, x)
        j64 = jacobian(reference, x.double())
        if torch.isfinite(j32).all():
            result["float32_full_logdet_disagreement"] = float(
                (torch.linalg.slogdet(j32.double())[1] - logdet.double()).abs()
            )
        if torch.isfinite(j64).all():
            ref_ld = reference(x.double())[1].detach()
            result["float64_full_logdet_disagreement"] = float((torch.linalg.slogdet(j64)[1] - ref_ld).abs())
    return {key: value for key, value in result.items() if math.isfinite(value)}, inputs_finite


def maximize(model, seed):
    random = torch.Generator().manual_seed(seed)
    reference = copy.deepcopy(model).double()
    initial = torch.randn(5, 4, generator=random)
    independent = torch.randn(5, 4, generator=random)
    samples = [initial * factor for factor in (0.001, 1, 8, 64, 256, 4096)]
    samples.extend([initial[:, :1] @ initial[:1] * factor for factor in (1, 32, 1024)])
    best = {}
    failed = []
    for step in range(35):
        if step < len(samples):
            point = samples[step]
        else:
            target = METRICS[step % len(METRICS)]
            current = best.get(target, {}).get("input")
            anchor = initial if current is None else torch.tensor(current, dtype=initial.dtype)
            perturbation = torch.randn(anchor.shape, generator=random)
            point = anchor + perturbation * anchor.abs().mean().clamp_min(0.01) * (0.01 if step % 2 else 0.21)
            point = point.clamp(-65536, 65536)
        norm_matched_y = independent * point.norm() / independent.norm()
        scores, finite = measure(model, reference, point, norm_matched_y, explicit=(step % 2 == 0))
        if not finite:
            failed.append({"step": step, "input_norm": float(point.norm()), "input": point.tolist()})
        for key, value in scores.items():
            if key not in best or value > best[key]["value"]:
                best[key] = {"value": value, "step": step, "input": point.tolist(), "input_norm": float(point.norm())}
    return {"best": best, "nonfinite_candidates": failed, "seed": seed, "proposals": 35}


def main():
    torch.manual_seed(77601)
    torch.set_num_threads(2)
    candidates = {
        "exponential": ExponentialSeed(4, dense=True),
        "bounded_gram": GramCayley(4, 2),
        "mixed_torus": MixedTorus(4, width=4),
        "relative_edge": EdgeAttention(4, width=4, kernel="linear", relative=True, balanced=True),
        "relative_sorted": EdgeAttention(4, width=4, kernel="linear", relative=True, balanced=True, topology="sorted"),
    }
    results = {name: maximize(model.float(), 41 + seed) for seed, (name, model) in enumerate(candidates.items())}
    ROOT.mkdir(exist_ok=True)
    path = ROOT / "roundoff_adversarial.json"
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, result in results.items():
        print(name, {k: record["value"] for k, record in result["best"].items()},
              "nonfinite", len(result["nonfinite_candidates"]))


if __name__ == "__main__":
    main()
