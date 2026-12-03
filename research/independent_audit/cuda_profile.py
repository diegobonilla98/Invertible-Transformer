import gc
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from src.candidates.addressed_matern import dense_transport, ordered_transport


OUTPUT = Path(__file__).with_name("cuda_profile.json")
BATCH = 2
WIDTH = 16
LENGTHS = (32, 128, 512, 1024)


def measure(operation, inputs, backward):
    observations = []
    peaks = []
    for iteration in range(7):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        with torch.set_grad_enabled(backward):
            output, ld = operation(*inputs)
            if backward:
                weights = output.square().mean() + ld.mean() / output[0].numel()
                gradients = torch.autograd.grad(weights, inputs)
                del gradients, weights
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        memory = (torch.cuda.max_memory_allocated() - base) / (1024**2)
        if iteration >= 2:
            observations.append(elapsed)
            peaks.append(memory)
        del output, ld
    return dict(median_ms=statistics.median(observations),peak_allocated_MiB=max(peaks))


def dot_attention(q, k, v):
    left, right = v.chunk(2,dim=1)
    a = scaled_dot_product_attention(q[:,None],k[:,None],right[:,None])[:,0]
    b = scaled_dot_product_attention(k[:,None],q[:,None],left[:,None])[:,0]
    return torch.cat((a,b),dim=1), a.new_zeros(len(a))


def run():
    torch.manual_seed(46011)
    rows = []
    for n in LENGTHS:
        qa,ka = [torch.randn(BATCH,n,device="cuda",requires_grad=True) for _ in range(2)]
        q,k = [torch.randn(BATCH,n,WIDTH,device="cuda",requires_grad=True) for _ in range(2)]
        v = torch.randn(BATCH,2*n,WIDTH,device="cuda",requires_grad=True)
        for name,fn in (("ordered",ordered_transport),("dense",dense_transport),("two_sdpa",dot_attention)):
            for mode in ("forward","inverse","forward_backward"):
                if mode=="inverse" and name=="two_sdpa":
                    continue
                a,b = (-0.65,-0.9) if mode=="inverse" else (0.9,0.65)
                inputs = (q,k,v) if name=="two_sdpa" else (qa,ka,v)
                def operation(q_input,k_input,v_input):
                    if name=="two_sdpa":
                        return fn(q_input,k_input,v_input)
                    return fn(q_input,k_input,v_input,a,b)
                result = measure(operation,inputs,mode=="forward_backward")
                rows.append(dict(tokens=n,method=name,mode=mode,**result))
        gc.collect()
        torch.cuda.empty_cache()
    result = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),batch=BATCH,
                  width=WIDTH,precision="FP32",timings=rows)
    OUTPUT.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(OUTPUT)


if __name__=="__main__":
    run()
