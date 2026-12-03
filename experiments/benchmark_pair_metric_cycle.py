import gc
import json
import statistics
from pathlib import Path

import torch

from experiments.benchmark import benchmark_environment
from experiments.benchmark_adaptive_overlap_cycle_cuda import build_pair
from experiments.benchmark_fused_adaptive_overlap_cycle import OPERATIONS, SHAPES, modes
from src.candidates.pair_metric_cycle_phase import FixedPairMetricCyclePhase, PairMetricCyclePhase


OUTPUT = Path(__file__).parent / "results" / "benchmark_pair_metric_cycle_v1.json"
SEED = 77384


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"existing timing artifact at {OUTPUT}")
    torch.manual_seed(SEED)
    state = build_pair()["adaptive"].state_dict()
    records = []
    for shape in SHAPES:
        engines = {}
        for name, cls in (("adaptive", PairMetricCyclePhase), ("fixed", FixedPairMetricCyclePhase)):
            model = cls(width=8, limit=0.9, floor=0.15, damping=0.1, positional=False, context="factored").cuda()
            model.load_state_dict(state)
            engines[name] = modes(name, model, shape)
            assert all(engines[name][mode][op]["status"] == "ok" for mode in ("eager", "capture") for op in OPERATIONS)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        records.append({"shape": shape, "engines": engines})
        print(shape, {key: value["capture"]["forward"]["wall_ms_median"] for key, value in engines.items()}, flush=True)
    summary = {mode: {op: statistics.median(row["engines"]["adaptive"][mode][op]["wall_ms_median"]
                                             / row["engines"]["fixed"][mode][op]["wall_ms_median"] for row in records)
                      for op in OPERATIONS} for mode in ("capture", "eager")}
    data = {"environment": benchmark_environment("cuda", None), "seed": SEED, "records": records,
            "adaptive_over_fixed_median": summary}
    OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
