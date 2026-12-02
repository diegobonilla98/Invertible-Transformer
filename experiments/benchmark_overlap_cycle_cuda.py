import json
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment, benchmark_one
from experiments.benchmark_gram_lift import numerical_check
from src.architectures.fit import SequenceFlow
from src.baselines.coupling import AttentionCoupling
from src.candidates.overlap_cycle_phase import OverlapCyclePhase


OUTPUT = Path(__file__).parent / "results" / "benchmark_overlap_cycle_cuda_v1.json"
SHAPES = ((16, 32, 2), (8, 512, 2), (4, 2048, 2), (4, 4096, 2), (1, 8192, 2), (4, 1024, 16))
MODELS = (("cycle_single", 1), ("coupling_single", 1), ("cycle_flow", 4), ("softmax_flow", 4),
          ("linear_coupling_flow", 4))


def build(name, features, depth):
    def exact_mixer():
        return OverlapCyclePhase(width=12, geometry="banked")

    def coupling_mixer():
        width = 24 if features == 2 else max(16, 2 * features)
        kernel = "linear" if name.startswith("linear") else "softmax"
        return AttentionCoupling(features, width, positional=True, kernel=kernel)

    if name == "cycle_single":
        model = exact_mixer()
    elif name == "coupling_single":
        model = coupling_mixer()
    else:
        mixer = exact_mixer if name == "cycle_flow" else coupling_mixer
        model = SequenceFlow(features, mixer, depth)
    random = torch.Generator().manual_seed(2143)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, OverlapCyclePhase):
                module.readout.weight.normal_(0, 0.4, generator=random)
                module.readout.bias.copy_(torch.tensor([0.4, -0.5]))
    return model


def main():
    device = "cuda"
    torch.set_num_threads(2)
    environment = benchmark_environment(device, 2)
    rows = []
    for batch, tokens, features in SHAPES:
        for name, depth in MODELS:
            model = build(name, features, depth).to(device)
            row = benchmark_one(name, model, batch, tokens, features, depth, device, profile_sdpa=False)
            if row["measurements"]["forward"]["status"] == "ok" and row["measurements"]["inverse"]["status"] == "ok":
                row["numerical"] = numerical_check(model, batch, tokens, features, device)
            rows.append(row)
            times = {key: values.get("wall_ms_median", values["status"]) for key, values in row["measurements"].items()}
            print(name, batch, tokens, features, times, flush=True)
    scope = "Standalone layer and four-block flows with deterministic nonidentity random mixer parameters and GPU-resident FP32 states."
    OUTPUT.write_text(json.dumps({"environment": environment, "scope": scope, "records": rows},
                                 indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
