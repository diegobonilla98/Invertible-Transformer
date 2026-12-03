import gc
import json
import statistics
from pathlib import Path

import torch

from experiments.stage_e_monomial_noaa import OUTPUT as FIT_PATH
from experiments.stage_e_monomial_noaa import build


OUTPUT = Path(__file__).parent / "results" / "monomial_noaa_scaling.json"
ARMS = ("monomial_joint", "monomial_radial", "monomial_angle", "signed_fused", "shared_dense_spline")
SHAPES = ((1, 32), (1, 128), (1, 512), (1, 2048), (32, 32), (32, 128), (32, 512))


def graph_profile(action, stream):
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            output = action()
    stream.synchronize()
    del output
    before_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = action()
    peak_extra = torch.cuda.max_memory_allocated() - before_bytes
    tools = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(7)]
    with torch.cuda.stream(stream):
        for _ in range(4):
            graph.replay()
        for first, last in tools:
            first.record()
            for _ in range(18):
                graph.replay()
            last.record()
    stream.synchronize()
    times = [first.elapsed_time(last) / 18 for first, last in tools]
    del graph, output
    return {"median_ms": statistics.median(times), "min_ms": min(times), "captured_peak_extra_bytes": peak_extra}


@torch.no_grad()
def main():
    torch.set_float32_matmul_precision("highest")
    generator = torch.Generator(device="cuda").manual_seed(59311)
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    report = {"gpu": torch.cuda.get_device_name(), "forward_and_inverse_include_logdet": True,
              "state_dtype": str(torch.float32), "medians_over_replays": 7, "replays_per_timing": 18, "arms": {}}
    for arm in ARMS:
        model = build(arm).cuda().eval()
        state = torch.load(FIT_PATH / f"updates_{arm}_6411.pt", map_location="cuda", weights_only=True)
        model.load_state_dict(state)
        stream = torch.cuda.Stream()
        report["arms"][arm] = {}
        for batch, tokens in SHAPES:
            x = torch.randn((batch, tokens, 2), generator=generator, device="cuda")
            y = torch.randn(x.shape, generator=generator, device="cuda")
            result = {"forward_and_ld": graph_profile(lambda: model(x), stream),
                      "inverse_and_ld": graph_profile(lambda: model.inverse(y), stream)}
            report["arms"][arm][f"{batch}x{tokens}"] = result
            print(arm, batch, tokens, result, flush=True)
            gc.collect()
            torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
