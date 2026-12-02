import itertools
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.benchmark import BENCHMARK_METHOD, SEED, SelfAttention, benchmark_environment, benchmark_one
from src.architectures.fit import SequenceFlow
from src.architectures.spectral_torus import SpectralTorus
from src.candidates.edge import EdgeAttention
from src.candidates.projective_pair import ProjectivePairAttention


DEVICE = "cuda"
FEATURES = 64
HEADS = 4
ATTENTION_WIDTH = FEATURES // HEADS
BATCHES = (1, 8)
LENGTHS = (16, 256, 1024, 4096)
DEPTH_SHAPE = (4, 1024, 4)
SPECTRAL_RANK = 25


def specifications():
    edge = {
        "features": FEATURES, "heads": HEADS, "width": ATTENTION_WIDTH, "relative": True,
        "balanced": True, "positional": True, "partner_feature_shift": 1,
    }
    return [
        ("relative_linear_static", EdgeAttention, {**edge, "kernel": "linear", "topology": "bipartite"}),
        ("relative_softmax_static", EdgeAttention, {**edge, "kernel": "softmax", "topology": "bipartite"}),
        ("relative_linear_sorted", EdgeAttention, {
            **edge, "kernel": "linear", "topology": "sorted", "route_cutoff": 0.25,
        }),
        ("projective_pair", ProjectivePairAttention, {
            "features": FEATURES, "heads": HEADS, "width": ATTENTION_WIDTH, "kernel": "linear",
            "topology": "bipartite", "group_size": 2, "partner_feature_shift": 1,
        }),
        ("spectral_torus_premix", SpectralTorus, {
            "features": FEATURES, "rank": SPECTRAL_RANK, "width": ATTENTION_WIDTH, "kernel": "linear",
            "heads": HEADS, "conjugate": False,
        }),
        ("ordinary_sdpa", SelfAttention, {"features": FEATURES, "heads": HEADS}),
    ]


def run(device, batches, lengths, depth_shape):
    environment = benchmark_environment(device, HEADS)
    order = random.Random(SEED)
    records = []
    for batch, tokens in itertools.product(batches, lengths):
        models = specifications()
        order.shuffle(models)
        for name, constructor, config in models:
            model = constructor(**config).to(device)
            profile = config.get("kernel") == "softmax" or name == "ordinary_sdpa"
            row = benchmark_one(name, model, batch, tokens, FEATURES, 1, device, profile_sdpa=profile)
            row["model_config"] = config
            records.append(row)
            del model
        print(f"{device} B={batch} N={tokens} D={FEATURES} complete", flush=True)
    if depth_shape is not None:
        batch, tokens, depth = depth_shape
        models = [spec for spec in specifications() if spec[0] != "ordinary_sdpa"]
        order.shuffle(models)
        for name, constructor, config in models:
            model = SequenceFlow(FEATURES, lambda: constructor(**config), depth).to(device)
            profile = config.get("kernel") == "softmax"
            row = benchmark_one(name, model, batch, tokens, FEATURES, depth, device, profile_sdpa=profile)
            row["model_config"] = config
            row["includes_feature_transport"] = True
            records.append(row)
            del model
        print(f"{device} B={batch} N={tokens} D={FEATURES} depth={depth} complete", flush=True)
    return {"environment": environment, "records": records}


@torch.no_grad()
def verify_numerics(source):
    observed = json.loads(source.read_text(encoding="utf-8"))
    device = observed["environment"]["device"]
    benchmark_environment(device, observed["environment"]["heads"])
    builders = {name: constructor for name, constructor, _ in specifications()}
    records = []
    for row in observed["records"]:
        name, depth = row["implementation"], row["depth"]
        batch, tokens, features = row["batch"], row["tokens"], row["features"]
        constructor = builders[name]
        config = row["model_config"]
        if depth == 1:
            model = constructor(**config).to(device)
        else:
            model = SequenceFlow(features, lambda: constructor(**config), depth).to(device)
        generator = torch.Generator(device=device).manual_seed(SEED + 100000 * batch + 100 * tokens + features)
        x = torch.randn((batch, tokens, features), device=device, generator=generator)
        y = torch.randn((batch, tokens, features), device=device, generator=generator)
        sample = dict(implementation=name, depth=depth, batch=batch, tokens=tokens, features=features)
        if name == "ordinary_sdpa":
            sample["finite"] = bool(torch.isfinite(model(x)).all())
        else:
            mapped, forward_ld = model(x)
            back, inverse_ld = model.inverse(mapped)
            preimage, arbitrary_inverse_ld = model.inverse(y)
            double, arbitrary_forward_ld = model(preimage)
            sample.update({
                "finite": all(bool(value.isfinite().all()) for value in (
                    mapped, back, preimage, double, forward_ld, inverse_ld, arbitrary_inverse_ld, arbitrary_forward_ld
                )),
                "forward_inverse_relative_l2": float((back - x).norm() / (x.norm() + 1e-8)),
                "inverse_forward_relative_l2": float((double - y).norm() / (y.norm() + 1e-8)),
                "max_abs_logdet_closure": float(torch.maximum(
                    (forward_ld + inverse_ld).abs().max(), (arbitrary_forward_ld + arbitrary_inverse_ld).abs().max()
                )),
            })
            sample["max_abs_logdet_closure_per_coordinate"] = sample["max_abs_logdet_closure"] / (tokens * features)
            if name == "relative_linear_sorted" and depth == 1:
                blocks = x.reshape(batch, tokens, model.heads, model.channels, 2).transpose(-4, -3)
                sample["route_fraction_above_1e_3"] = float((model._routing(blocks).gate > 1e-3).float().mean())
            assert max(sample["forward_inverse_relative_l2"], sample["inverse_forward_relative_l2"]) < 1e-3, sample
            assert sample["max_abs_logdet_closure_per_coordinate"] < 1e-4, sample
        assert sample["finite"], sample
        records.append(sample)
        del model
    result = {"source": source.name, "records": records}
    output = source.with_name(f"{source.stem}_numerics.json")
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(output, flush=True)
    return output


def main():
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set DEVICE to cpu to run a CPU suite.")
    timestamp = datetime.now(timezone.utc)
    results = run(DEVICE, BATCHES, LENGTHS, DEPTH_SHAPE)
    results["utc_started"] = timestamp.isoformat()
    results["utc_finished"] = datetime.now(timezone.utc).isoformat()
    results["method"] = {name: description for name, description in BENCHMARK_METHOD.items()
                         if name != "forward_logdet_only"}
    directory = Path(__file__).parent / "results"
    directory.mkdir(exist_ok=True)
    output = directory / f"benchmark_later_{DEVICE}_{timestamp:%Y%m%dT%H%M%SZ}.json"
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(output, flush=True)
    verify_numerics(output)


if __name__ == "__main__":
    main()
