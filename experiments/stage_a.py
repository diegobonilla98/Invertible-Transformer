import copy
import json
import math
import platform
from pathlib import Path

import torch

from src.architectures.fit import FeatureTransport, gram_flow
from src.baselines.coupling import AttentionCoupling
from src.candidates.fibre import GramFibre
from src.candidates.seed import ExponentialSeed, GramCayley
from src.evaluators.mathematics import directional_check, examine, parameter_search, relative_error


ROOT = Path(__file__).parent / "results"


def initialized(model):
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(name.endswith(suffix) for suffix in ("shape", "log_scale", "raw")) and not parameter.count_nonzero():
                parameter.normal_(0, 0.21)
            if name.endswith("features.bias"):
                parameter.normal_(0, 0.13)
    return model


def implementations():
    return {
        "exponential_seed_dense": ExponentialSeed(4, dense=True),
        "gram_cayley": GramCayley(4, 2),
        "gram_fibre": GramFibre(4, 2),
        "feature_transport": initialized(FeatureTransport(4)),
        "gram_fit": initialized(gram_flow(4, 2, 3)),
        "attention_coupling": AttentionCoupling(4, 8),
    }


def stress(model, depths, magnitudes, dtype, device):
    reduced = dtype in (torch.float16, torch.bfloat16)
    working_dtype = torch.float32 if reduced else dtype
    stacked = [copy.deepcopy(model).to(device=device, dtype=working_dtype) for _ in range(max(depths))]
    results = []
    with torch.no_grad():
        x = torch.randn(4, 8, 4, device=device, dtype=dtype)
        independent = torch.randn_like(x)
        for depth in depths:
            for magnitude in magnitudes:
                start = x * magnitude
                y = start
                logdet = torch.zeros(y.shape[:-2], dtype=working_dtype, device=device)
                for layer in stacked[:depth]:
                    y, increment = layer(y.to(working_dtype))
                    y = y.to(dtype)
                    logdet += increment
                recovered = y
                counter = independent * magnitude
                for layer in reversed(stacked[:depth]):
                    recovered, increment = layer.inverse(recovered.to(working_dtype))
                    counter, _ = layer.inverse(counter.to(working_dtype))
                    recovered = recovered.to(dtype)
                    counter = counter.to(dtype)
                    logdet += increment
                for layer in stacked[:depth]:
                    counter, _ = layer(counter.to(working_dtype))
                    counter = counter.to(dtype)
                roundtrip = relative_error(recovered.float(), start.float())
                independent_roundtrip = relative_error(counter.float(), (independent * magnitude).float())
                logdet_error = float(logdet.abs().max())
                results.append({
                    "depth": depth,
                    "magnitude": magnitude,
                    "finite": bool(torch.isfinite(recovered).all() and torch.isfinite(counter).all()),
                    "roundtrip": roundtrip if math.isfinite(roundtrip) else None,
                    "independent_roundtrip": independent_roundtrip if math.isfinite(independent_roundtrip) else None,
                    "logdet_closure_max": logdet_error if math.isfinite(logdet_error) else None,
                })
    return results


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    x = torch.randn(5, 4, dtype=torch.float64)
    y = torch.randn_like(x) * 1.4
    inputs = {
        "generic": x,
        "zero": torch.zeros_like(x),
        "repeated_tokens": x[[0, 0, 2, 2, 4]],
        "rank_one": x[:, :1] @ x[:1, :],
        "wide_magnitude": x * 7,
    }
    results = {
        "seed": 20261202,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "candidates": {},
    }
    for name, model in implementations().items():
        model = model.double()
        cases = {label: examine(model, point, y) for label, point in inputs.items()}
        gradients = {"forward": directional_check(model, x), "inverse": directional_check(model, y, -1)}
        for label, measurement in cases.items():
            assert measurement["inverse_forward_relative"] < 1e-7, (name, label, measurement)
            assert measurement["forward_inverse_independent_relative"] < 1e-8, (name, label, measurement)
            assert measurement["forward_logdet_error"] < 1e-7, (name, label, measurement)
            assert measurement["inverse_logdet_error"] < 1e-7, (name, label, measurement)
            assert measurement["logdet_closure"] < 1e-8, (name, label, measurement)
            assert measurement["inverse_jacobian_product_error"] < 1e-7, (name, label, measurement)
        assert all(max(check.values()) < 2e-6 for check in gradients.values()), (name, gradients)
        results["candidates"][name] = {"cases": cases, "gradients": gradients}
        print(name, "passed", flush=True)
    seed = ExponentialSeed(4, dense=True).double()
    compact = ExponentialSeed(4).double()
    compact.load_state_dict(seed.state_dict())
    results["seed_dense_compact_agreement"] = {
        name: relative_error(seed(point)[0], compact(point)[0]) for name, point in inputs.items()
    }
    for name, model in (
        ("exponential", ExponentialSeed(2, dense=True)),
        ("bounded_gram_cayley", GramCayley(2, 2)),
        ("unbounded_gram_cayley", GramCayley(2, 2, bounded=False)),
    ):
        model = model.double()
        results.setdefault("adversarial_conditioning", {})[name] = parameter_search(
            model, [torch.randn(3, 2, dtype=torch.float64) for _ in range(2)], 24, True
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, model in implementations().items():
        if name in ("gram_cayley", "gram_fibre", "gram_fit", "feature_transport", "exponential_seed_dense"):
            depths = [1, 4, 12]
            magnitudes = [0.01, 1, 8, 64]
            results.setdefault("depth_precision", {})[name] = {
                "fp64": stress(model, depths, magnitudes, torch.float64, device),
                "fp32": stress(model, depths, magnitudes, torch.float32, device),
                "fp16_state_fp32_compute": stress(model, depths, magnitudes, torch.float16, device),
                "bf16_state_fp32_compute": stress(model, depths, magnitudes, torch.bfloat16, device),
            }
    ROOT.mkdir(exist_ok=True)
    (ROOT / "stage_a_micro.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
