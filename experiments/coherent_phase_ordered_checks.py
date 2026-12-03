import json
from pathlib import Path

import torch
from torch import nn
from torch.func import grad, jacrev

from src.candidates.attention_kernel import two_harmonics
from src.candidates.coherent_phase_hybrid import CoherentHybridPhaseWindowTransport
from src.candidates.coherent_phase_ordered import CoherentOrderedPhaseWindowTransport, ordered_remote_attention
from src.candidates.monomial_fibre import _complex_product


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "coherent_phase_ordered_checks.json"
ORDERS = ("prefix", "neighbor", "prefix_neighbor")


def dense_context(query, key, value, order, blend=.5):
    pair_count = query.shape[-2]
    normalized_query = query / (.25 + query.square().sum(dim=-1, keepdim=True)).sqrt()
    normalized_key = key / (.25 + key.square().sum(dim=-1, keepdim=True)).sqrt()
    kernel = 1 + .8 * (normalized_query @ normalized_key.mT)
    index = torch.arange(pair_count, device=query.device)
    difference = index[:, None] - index[None, :]
    signed_difference = torch.stack((difference, -difference), dim=0)

    def reduce(mask):
        masked = torch.where(mask, kernel, 0)
        total = masked.sum(dim=-1, keepdim=True)
        return (masked / torch.where(total > 0, total, 1)) @ value

    if order == "prefix":
        return reduce(signed_difference > 0)
    if order == "neighbor":
        return reduce(signed_difference == 1)
    return (1 - blend) * reduce(signed_difference > 0) + blend * reduce(signed_difference == 1)


class DenseOrdered(CoherentOrderedPhaseWindowTransport):
    def _parameters_at(self, signature):
        magnitude_sq = signature.square().sum(dim=-1, keepdim=True)
        positions = two_harmonics(signature)
        features = torch.cat((magnitude_sq, positions), dim=-1)
        local = torch.cat((signature, features), dim=-1)
        signed = _complex_product(signature, signature) if self.value_kind == "axis" else signature
        query_key = self._project(features, self.query_key).tanh().reshape(*signature.shape[:-1], 2, 2, self.width)
        query, key = (part.transpose(-2, -3) for part in query_key.unbind(-3))
        value = self._project(torch.cat((signed, features), dim=-1), self.value).tanh()
        value = value.reshape(*signature.shape[:-1], 2, self.width).transpose(-2, -3)
        context = dense_context(query, key, value, self.order, self.neighbor_weight)
        context = context.transpose(-2, -3).flatten(-2)
        if self.value_kind == "local":
            context = context * 0
        return self._project(local, self.local) + 2 * self._project(context, self.remote)


def kernel_audit(generator):
    results = {}
    for dtype in (torch.float64, torch.float32):
        for order in ORDERS:
            maximum = 0.
            gradient_max = 0.
            for count, width, value_width in ((1, 1, 2), (2, 2, 4), (7, 3, 5), (32, 20, 20), (89, 8, 6)):
                q = torch.randn((2, 3, 2, count, width), dtype=dtype, generator=generator)
                k = torch.randn(q.shape, dtype=dtype, generator=generator)
                v = torch.randn((*q.shape[:-1], value_width), dtype=dtype, generator=generator)
                fast = ordered_remote_attention(q, k, v, order=order, neighbor_weight=.37)
                dense = dense_context(q, k, v, order, .37)
                error = (fast - dense).abs().max()
                assert fast[..., 0, 0, :].eq(0).all() and fast[..., 1, -1, :].eq(0).all()
                maximum = max(maximum, float(error))
                if count <= 7:
                    weights = torch.randn(fast.shape, dtype=dtype, generator=generator)

                    def compact_loss(x, y, z):
                        return (ordered_remote_attention(x, y, z, order=order, neighbor_weight=.37) * weights).sum()

                    def dense_loss(x, y, z):
                        return (dense_context(x, y, z, order, .37) * weights).sum()

                    compact_grad = grad(compact_loss, argnums=(0, 1, 2))(q, k, v)
                    dense_grad = grad(dense_loss, argnums=(0, 1, 2))(q, k, v)
                    gradient_error = max((x - y).abs().max() for x, y in zip(compact_grad, dense_grad))
                    gradient_max = max(gradient_max, float(gradient_error))
            tolerance = 2e-13 if dtype == torch.float64 else 2e-6
            assert max(maximum, gradient_max) < tolerance
            results[f"{dtype},{order}"] = {"max_reference_error": maximum, "max_gradient_error": gradient_max}
    q = torch.zeros((2, 7, 1), dtype=DTYPE)
    v = torch.zeros_like(q)
    v[0, 0], v[1, 6] = 1, 1
    prefix = ordered_remote_attention(q, q, v, order="prefix")
    neighbor = ordered_remote_attention(q, q, v, order="neighbor")
    blend = ordered_remote_attention(q, q, v, order="prefix_neighbor")
    assert torch.equal(prefix[0, 1:], torch.arange(1, 7, dtype=DTYPE).reciprocal()[:, None])
    assert torch.equal(prefix[1, :6], prefix[0, 1:].flip(0))
    assert neighbor[0, 1] == neighbor[1, 5] == 1 and neighbor.count_nonzero() == 2
    assert torch.equal(blend, .5 * prefix + .5 * neighbor)
    return results | {"edge_direction_support": {"prefix_nonzeros": int(prefix.count_nonzero()),
                                                 "neighbor_nonzeros": int(neighbor.count_nonzero()),
                                                 "blend_nonzeros": int(blend.count_nonzero())}}


def configured(model, generator):
    model = model.double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(.68 * torch.randn(parameter.shape, dtype=DTYPE, generator=generator))
        recipe = [.78, .51, -.51, .49, .62, -.55]
        model.local.bias.copy_(torch.tensor(recipe[:len(model.local.bias)], dtype=DTYPE))
    return model


class TwoSpans(nn.Module):
    def __init__(self, constructors):
        super().__init__()
        self.layers = nn.ModuleList(constructors)

    def forward(self, state):
        midpoint, first = self.layers[0](state)
        result, second = self.layers[1](midpoint)
        return result, first + second

    def inverse(self, outputs):
        midpoint, second = self.layers[1].inverse(outputs)
        state, first = self.layers[0].inverse(midpoint)
        return state, first + second


def flow_audit(generator):
    reports = {}
    for order in ORDERS:
        controls = {"width": 20, "detail_scale": .01, "independent_axes": True, "antipodal": "circular"}
        layers = [configured(CoherentOrderedPhaseWindowTransport(order=order, shift=shift, **controls), generator)
                  for shift in (0, 1)]
        references = [DenseOrdered(order=order, shift=shift, **controls).double() for shift in (0, 1)]
        initials = [CoherentOrderedPhaseWindowTransport(order=order, shift=shift, **controls).double()
                    for shift in (0, 1)]
        base = CoherentHybridPhaseWindowTransport(**controls).double()
        assert all(list(layer.state_dict()) == list(base.state_dict()) for layer in layers)
        model = TwoSpans(layers)
        count = sum(p.numel() for p in model.parameters())
        assert count == 2176
        dense_model = TwoSpans(references)
        for model_layer, dense_layer in zip(layers, references):
            dense_layer.load_state_dict(model_layer.state_dict())
        rows = []
        for length in (1, 2, 5, 16, 17):
            initial = .5 * torch.randn((length, 2), dtype=DTYPE, generator=generator)
            identity, ld_identity = TwoSpans(initials)(initial)
            assert torch.equal(identity, initial) and ld_identity == 0
            for direction in (1, -1):
                point = initial if direction == 1 else -.71 * initial.flip(0)
                transform, inverse = (model, model.inverse) if direction == 1 else (model.inverse, model)
                dense = dense_model if direction == 1 else dense_model.inverse
                output, ld = transform(point)
                expected, expected_ld = dense(point)
                recovered, reverse_ld = inverse(output)
                jac = jacrev(lambda v: transform(v.reshape_as(point))[0].flatten())(point.flatten())
                dual = jacrev(lambda v: inverse(v.reshape_as(point))[0].flatten())(output.flatten())
                sign, exact_ld = torch.linalg.slogdet(jac)
                assert sign == 1
                rows.append(torch.stack(((point - recovered).abs().max(), (ld + reverse_ld).abs(),
                                         (output - expected).abs().max(), (ld - expected_ld).abs(), (ld - exact_ld).abs(),
                                         (dual @ jac - torch.eye(point.numel(), dtype=DTYPE)).abs().max())))
        errors = torch.stack(rows).amax(dim=0).detach()
        assert errors.max() < 5e-13
        names = ("closure", "logdet_closure", "dense_state_error", "dense_logdet_error", "ambient_logdet_error",
                 "inverse_jacobian_defect")
        reports[order] = {name: float(error) for name, error in zip(names, errors)} | {"parameters": count}
    return reports


def conditional_weight_gradient(generator):
    reports = {}
    point = .6 * torch.randn((4, 16, 2), dtype=DTYPE, generator=generator)
    for order in ORDERS:
        model = configured(CoherentOrderedPhaseWindowTransport(order=order, width=8, independent_axes=True), generator)
        latent, logdet = model.inverse(point)
        objective = (latent.square().sum(dim=(-2, -1)) / 2 - logdet).mean()
        objective.backward()
        first = model.query_key.weight.grad
        query_key_norm = 0. if first is None else float(first.norm())
        value_norm = float(model.value.weight.grad.norm())
        assert (query_key_norm == 0 if order == "neighbor" else query_key_norm > 1e-5) and value_norm > 1e-5
        reports[order] = {"query_key_gradient_norm": query_key_norm, "value_gradient_norm": value_norm}
    return reports


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(6068371)
    report = {"dense_kernel_and_gradients": kernel_audit(generator), "full_flow": flow_audit(generator),
              "normalized_conditioner_activity": conditional_weight_gradient(generator)}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
