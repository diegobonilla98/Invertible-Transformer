import copy
import json
import statistics
import time
from pathlib import Path

import torch

from src.candidates.addressed_matern import AddressedMatern, dense_generator, dense_transport, ordered_transport


OUTPUT = Path(__file__).with_name("matern_checks.json")


def absmax(x):
    return x.detach().abs().max().item()


def full_checks(model, tokens, inverse):
    x = torch.randn(1, tokens, 4, dtype=torch.float64, requires_grad=True)
    y, ld = model(x, inverse=inverse, ordered=True)
    reference, reference_ld = model(x, inverse=inverse)
    jac = torch.autograd.functional.jacobian(lambda v: model(v, inverse=inverse, ordered=True)[0], x, vectorize=True)
    jac = jac.reshape(x.numel(), x.numel())
    numerical_ld = torch.linalg.slogdet(jac)
    weight = torch.randn_like(y)
    loss = (y * weight).sum() + 0.37 * ld.sum()
    targets = (x, *model.parameters())
    grads = torch.autograd.grad(loss, targets)
    refs = torch.autograd.grad((reference * weight).sum() + 0.37 * reference_ld.sum(), targets)
    directions = [torch.randn_like(t) / t.numel()**0.5 for t in targets]
    analytic = sum((g * d).sum() for g, d in zip(grads, directions))
    scalars = []
    with torch.no_grad():
        for sign in (-1, 1):
            probe = copy.deepcopy(model)
            for param, direction in zip(probe.parameters(), directions[1:]):
                param.add_(direction, alpha=sign * 1e-5)
            z, l = probe(x + sign * 1e-5 * directions[0], inverse=inverse)
            scalars.append(((z * weight).sum() + 0.37 * l.sum()).item())
    closure, back_ld = model(y, inverse=not inverse, ordered=True)
    return dict(tokens=tokens, inverse=inverse, state_dense=absmax(y-reference), ld_dense=absmax(ld-reference_ld),
                jacobian_sign=numerical_ld.sign.item(), ambient_ld=absmax(ld-numerical_ld.logabsdet),
                state_roundtrip=absmax(x-closure), logdet_roundtrip=absmax(ld+back_ld),
                input_gradient_error=absmax(grads[0]-refs[0]),
                parameter_gradient_errors=[absmax(g-r) for g,r in zip(grads[1:],refs[1:])],
                directional_fd=abs(float(analytic) - (scalars[1]-scalars[0])/2e-5))


def boundary(kind):
    tokens = 19
    axis = torch.arange(tokens, dtype=torch.float64)[None]
    if kind == "ties":
        q, k = axis.remainder(3), axis.flip((-1,)).remainder(3)
    elif kind == "separated":
        q, k = 1e5 + axis, -1e5 + axis
    else:
        q, k = axis * 2e-10, axis * -3e-10
    q, k = q.requires_grad_(), k.requires_grad_()
    values = torch.randn(1, tokens*2, 3, dtype=q.dtype, requires_grad=True)
    probe = torch.randn_like(values)
    actual, ld = ordered_transport(q, k, values, 0.9, 0.61)
    reference, rl = dense_transport(q, k, values, 0.9, 0.61)
    actual_grad = torch.autograd.grad((actual*probe).sum()+ld.sum(), (q,k,values))
    ref_grad = torch.autograd.grad((reference*probe).sum()+rl.sum(), (q,k,values))
    return dict(case=kind, state=absmax(actual-reference), logdet=absmax(ld-rl),
                vjp=[absmax(a-b) for a,b in zip(actual_grad,ref_grad)])


def swap_oracle():
    tokens, width = 32, 8
    keys = 27.0 * torch.arange(tokens, dtype=torch.float64)[None]
    perm = torch.randperm(tokens)
    q = keys[:,perm]
    x = torch.randn(1,2*tokens,width,dtype=keys.dtype)
    y, ld = ordered_transport(q,keys,x,1.001,1.001)
    left, right = x.chunk(2,dim=1)
    target = torch.cat((right[:,perm],-left[:,perm.argsort()]),dim=1)
    ranks = {}
    for label, query, key in (("matching",q,keys),("ties",q*0,keys*0),("separated",q-q.max()-10,keys)):
        g = dense_generator(query,key)[0]
        eye = torch.eye(2*tokens,dtype=g.dtype)
        cross = torch.linalg.solve(eye-1.001*g,eye+1.001*g)[:tokens,tokens:]
        singular = torch.linalg.svdvals(cross)
        ranks[label] = dict(above_half=int((singular>0.5).sum()), above_1e_10=int((singular>1e-10).sum()),
                            minimum=float(singular.min()), maximum=float(singular.max()))
    return dict(swap_max=absmax(y-target), ld=absmax(ld), payload_width=width, token_modes=ranks)


def deep_precision():
    model = AddressedMatern(16)
    layers = [copy.deepcopy(model) if i == 0 else AddressedMatern(16) for i in range(24)]
    x = torch.randn(2,31,16)
    y = torch.randn_like(x)
    results = []
    for storage in (torch.float64,torch.float32,torch.float16,torch.bfloat16):
        compute = torch.float64 if storage == torch.float64 else torch.float32
        models = [copy.deepcopy(m).to(compute) for m in layers]
        for reverse, start in ((False,x),(True,y)):
            ordered_layers = list(reversed(models)) if reverse else models
            start = start.to(storage).to(compute)
            state = start
            ld = torch.zeros(len(x),dtype=compute)
            for stage, backwards in ((ordered_layers,reverse),(reversed(ordered_layers),not reverse)):
                for layer in stage:
                    state, update = layer(state,inverse=backwards)
                    state = state.to(storage).to(compute)
                    ld = ld+update
            results.append(dict(storage=str(storage),compute=str(compute),inverse_first=reverse,
                                relative_error=float((state-start).norm()/start.norm()), logdet_sum_max=absmax(ld)))
    return results


def benchmark():
    rows = []
    for n in (16,64,256,512,1024):
        q, k = torch.randn(2,1,n)
        v = torch.randn(1,2*n,8)
        for name, function in (("dense",dense_transport),("ordered",ordered_transport)):
            times = {}
            for role, a,b in (("forward_ms",0.9,0.65),("inverse_ms",-0.65,-0.9)):
                function(q,k,v,a,b)
                values = []
                for _ in range(5):
                    start = time.perf_counter()
                    function(q,k,v,a,b)
                    values.append(1000*(time.perf_counter()-start))
                times[role] = statistics.median(values)
            rows.append(dict(tokens=n,method=name,**times))
    return rows


def run():
    torch.manual_seed(7713)
    torch.set_num_threads(1)
    model = AddressedMatern(4).double()
    ambient = [full_checks(model,n,inv) for n in (3,9) for inv in (False,True)]
    edges = [boundary(kind) for kind in ("ties","separated","near_ties")]
    with torch.no_grad():
        swap = swap_oracle()
        deep = deep_precision()
        timing = benchmark()
    data = dict(torch=str(torch.__version__), ambient=ambient,boundaries=edges,oracle=swap,depth24=deep,
                cpu_single_thread_ms=timing)
    OUTPUT.write_text(json.dumps(data,indent=2, allow_nan=False),encoding="utf-8")
    assert max(r["ambient_ld"] for r in ambient)<1e-9
    assert max(r["directional_fd"] for r in ambient)<1e-6
    assert max(max(r["vjp"]) for r in edges)<1e-9
    assert swap["swap_max"]<1e-7 and swap["token_modes"]["matching"]["above_half"]==32
    print(OUTPUT)


if __name__ == "__main__":
    run()
