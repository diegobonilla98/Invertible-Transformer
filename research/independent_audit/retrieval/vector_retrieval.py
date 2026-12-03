import json
import math
import platform
import time
from pathlib import Path

import torch
from torch import nn


ADDRESS = 12
PAYLOAD = 8
ACTIVE = 2
STRENGTH = 0.45
BETA = 5.0
TRAIN_LENGTH = 6
TEST_LENGTHS = (6, 10)
SEEDS = (31, 47, 59)
TEST_SEEDS = (701, 702)
STEPS = 450
BATCH = 32
TEST_SIZE = 512
RATE = 0.035
MODELS = ("cayley", "restricted", "attention", "coupling")
OUTPUT = Path(__file__).with_name("results.json")


def frame(generator, shape, dtype):
    q, r = torch.linalg.qr(torch.randn(*shape, generator=generator, dtype=dtype))
    return q * r.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)


def reorder(values, order):
    return values.gather(1, order.unsqueeze(-1).expand(-1, -1, values.size(-1)))


def data(generator, count, n, rotation, width=PAYLOAD):
    dtype = rotation.dtype
    queries = frame(generator, (count, ADDRESS, n), dtype).transpose(1, 2)
    order = torch.rand(count, n, generator=generator, dtype=dtype).argsort(1)
    keys = reorder(queries @ rotation, order)
    payloads = torch.randn(count, 2 * n, width, generator=generator, dtype=dtype)
    return queries, keys, order, payloads


def teacher(payloads, order, reverse=False):
    n = order.size(1)
    u, v = payloads.chunk(2, dim=1)
    u_mean = u.mean(1, keepdim=True)
    v_mean = v.mean(1, keepdim=True)
    aligned_v = reorder(v - v_mean, order.argsort(1))
    aligned_u = reorder(u - u_mean, order)
    a = math.expm1(BETA) / (math.expm1(BETA) + n)
    theta_mean = 2 * math.atan(STRENGTH)
    theta_contrast = 2 * math.atan(STRENGTH * a)
    sign = -1 if reverse else 1
    u_out = (math.cos(theta_contrast) * (u - u_mean)
             + sign * math.sin(theta_contrast) * aligned_v
             + math.cos(theta_mean) * u_mean + sign * math.sin(theta_mean) * v_mean)
    v_out = (math.cos(theta_contrast) * (v - v_mean)
             - sign * math.sin(theta_contrast) * aligned_u
             + math.cos(theta_mean) * v_mean - sign * math.sin(theta_mean) * u_mean)
    return torch.cat((u_out, v_out), dim=1)


def joint_operator(weights, reverse=False):
    zeros = torch.zeros_like(weights)
    upper = torch.cat((zeros, weights), dim=2)
    lower = torch.cat((-weights.transpose(1, 2), zeros), dim=2)
    skew = torch.cat((upper, lower), dim=1) * (-STRENGTH if reverse else STRENGTH)
    identity = torch.eye(skew.size(1), dtype=weights.dtype, device=weights.device)
    return torch.linalg.solve(identity - skew, identity + skew)


class Retrieval(nn.Module):
    def __init__(self, mode, initial):
        super().__init__()
        self.mode = mode
        self.relation = nn.Parameter(initial.clone())
        if mode == "coupling":
            self.gains = nn.Parameter(initial.new_tensor([0.1, 0, -0.1, 0, 0.1, 0]))
        if mode == "attention":
            self.gains = nn.Parameter(initial.new_tensor([1, 0, 0.1, 0]))

    def scores(self, q, k):
        return (q @ self.relation) @ k.transpose(1, 2)

    def forward(self, q, k, payloads, reverse=False):
        scores = self.scores(q, k)
        a = scores.softmax(2)
        if self.mode in ("cayley", "restricted"):
            transform = joint_operator(a, reverse)
            if self.mode == "restricted":
                return torch.cat((transform @ payloads[:, :, :ACTIVE], payloads[:, :, ACTIVE:]), dim=2)
            return transform @ payloads
        b = scores.transpose(1, 2).softmax(2)
        mean = torch.ones_like(a) / a.size(2)
        if self.mode == "attention":
            c, d, e, f = self.gains
            same = c * torch.eye(a.size(1), dtype=a.dtype, device=a.device) + d * mean
            upper = torch.cat((same, e * a + f * mean), dim=2)
            lower = torch.cat((-e * b - f * mean, same), dim=2)
            operator = torch.cat((upper, lower), dim=1)
            return torch.linalg.solve(operator, payloads) if reverse else operator @ payloads
        left, right = payloads.chunk(2, dim=1)
        g = self.gains
        first = g[0] * a + g[1] * mean
        second = g[2] * b + g[3] * mean
        third = g[4] * a + g[5] * mean
        if reverse:
            left = left - third @ right
            right = right - second @ left
            left = left - first @ right
        else:
            left = left + first @ right
            right = right + second @ left
            left = left + third @ right
        return torch.cat((left, right), dim=1)


def fit(mode, initial, rotation, seed):
    model = Retrieval(mode, initial)
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    generator = torch.Generator().manual_seed(seed * 101)
    start = time.perf_counter()
    initial_loss = None
    for step in range(STEPS):
        q, k, order, x = data(generator, BATCH, TRAIN_LENGTH, rotation)
        target = teacher(x, order)
        prediction = model(q, k, x)
        loss = (prediction - target).square().mean()
        if step == 0:
            initial_loss = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, {"training_seconds": time.perf_counter() - start, "initial_batch_mse": initial_loss,
                   "last_batch_mse": loss.item(), "parameter_count": sum(p.numel() for p in model.parameters())}


def cut_spectrum(model, q, k):
    n = q.size(1)
    dim = n * PAYLOAD
    step = torch.eye(dim, dtype=q.dtype).reshape(dim, n, PAYLOAD)
    inputs = torch.cat((torch.zeros_like(step), step), dim=1)
    cut = model(q[:1].expand(dim, -1, -1), k[:1].expand(dim, -1, -1), inputs)[:, :n].flatten(1)
    return torch.linalg.svdvals(cut)


def risk_floors(x, y, n):
    norm_x = x.norm(dim=2)
    norm_y = y.norm(dim=2)
    direction = x / norm_x.unsqueeze(-1)
    residual = y - (y * direction).sum(2, keepdim=True) * direction
    risk = (y - x).square().mean()
    a = math.expm1(BETA) / (math.expm1(BETA) + n)
    c0, c1 = 2 * math.atan(STRENGTH), 2 * math.atan(STRENGTH * a)
    variance = (math.sin(c0) ** 2 + (n - 1) * math.sin(c1) ** 2) / n
    identity_mse = 2 * (1 - (math.cos(c0) + (n - 1) * math.cos(c1)) / n)
    return {"span_x_oracle_error_ratio": (residual.square().mean() / risk).item(),
            "token_norm_oracle_error_ratio": ((norm_y - norm_x).square().mean() / (PAYLOAD * risk)).item(),
            "two_dimensional_affine_floor_population_ratio": (1 - ACTIVE / PAYLOAD) * variance / identity_mse,
            "identity_population_mse": identity_mse, "identity_sample_mse": risk.item()}


@torch.no_grad()
def evaluate(model, batch):
    q, k, order, x = batch
    n = q.size(1)
    y = teacher(x, order)
    y_pred = model(q, k, x)
    x_pred = model(q, k, y, reverse=True)
    x_swap = x.clone()
    x_swap[:, [n, n+1]] = x[:, [n+1, n]]
    delta = (teacher(x_swap, order) - y)[:, :n]
    delta_pred = (model(q, k, x_swap) - y_pred)[:, :n]
    risk = (x - y).square().mean()
    singulars = cut_spectrum(model, q, k)
    directions = model.scores(q, k).argmax(2)
    return {"forward_ratio": ((y_pred - y).square().mean() / risk).item(),
            "inverse_ratio": ((x_pred - x).square().mean() / risk).item(),
            "swap_response_ratio": ((delta_pred - delta).square().sum() / delta.square().sum()).item(),
            "route_accuracy": (directions == order.argsort(1)).float().mean().item(),
            "inverse_after_forward_max": (model(q, k, y_pred, reverse=True) - x).abs().max().item(),
            "forward_after_inverse_max": (model(q, k, model(q, k, x, reverse=True)) - x).abs().max().item(),
            "cut_modes_above_point_two": int((singulars > 0.2).sum()), "cut_min": singulars.min().item(),
            "cut_max": singulars.max().item(),
            "conditional_gaussian_nll_change_abs_max": ((y_pred.square() - x.square()).sum((1, 2)) / 2).abs().max().item()
            if model.mode in ("cayley", "restricted") else None}


def verify(rotation):
    generator = torch.Generator().manual_seed(613)
    batch = data(generator, 7, 3, rotation)
    q, k, order, x = batch
    oracle = Retrieval("cayley", BETA * rotation)
    y = teacher(x, order)
    checks = {"oracle_forward_max": (oracle(q, k, x) - y).abs().max().item(),
              "oracle_inverse_max": (oracle(q, k, x, reverse=True) - teacher(x, order, True)).abs().max().item()}
    d, n, w = 3, 2, 3
    width = d + w
    for mode in MODELS:
        model = Retrieval(mode, torch.randn(d, d, generator=generator, dtype=rotation.dtype))
        z = torch.randn(2*n, width, generator=generator, dtype=rotation.dtype)
        v = torch.randn(2*n, width, generator=generator, dtype=rotation.dtype)

        def ambient(state, reverse=False):
            left, right = state[:, :d].unsqueeze(0).chunk(2, dim=1)
            transported = model(left, right, state[:, d:].unsqueeze(0), reverse)[0]
            return torch.cat((state[:, :d], transported), dim=1)

        jacobian = torch.autograd.functional.jacobian(ambient, z).reshape(z.numel(), z.numel())
        payload_j = torch.autograd.functional.jacobian(
            lambda p: model(z[:n, :d][None], z[n:, :d][None], p[None])[0], z[:, d:]).reshape(2*n*w, 2*n*w)
        forward_map = ambient(z)
        inverse_j = torch.autograd.functional.jacobian(lambda state: ambient(state, True), forward_map)
        eye = torch.eye(z.numel(), dtype=z.dtype)
        ambient_logdet = torch.linalg.slogdet(jacobian).logabsdet
        reference = torch.linalg.slogdet(payload_j).logabsdet if mode == "attention" else 0
        checks[mode] = {"ambient_logdet_error": float(abs(ambient_logdet - reference)),
                        "left_inverse_error": (ambient(forward_map, True) - z).abs().max().item(),
                        "right_inverse_error": (ambient(ambient(v, True)) - v).abs().max().item(),
                        "inverse_jacobian_error": (inverse_j.reshape_as(jacobian) @ jacobian - eye).abs().max().item()}
    return checks


def main():
    torch.set_num_threads(1)
    rotation = frame(torch.Generator().manual_seed(13017), (ADDRESS, ADDRESS), torch.float64)
    evidence = {"settings": {"address_width": ADDRESS, "payload_width": PAYLOAD, "active": ACTIVE, "beta": BETA,
                             "strength": STRENGTH, "lengths": TEST_LENGTHS, "training_length": TRAIN_LENGTH,
                             "seeds": SEEDS, "test_seeds": TEST_SEEDS, "test_size": TEST_SIZE, "batch": BATCH,
                             "steps": STEPS, "learning_rate": RATE, "torch": torch.__version__,
                             "platform": platform.platform(), "torch_threads": torch.get_num_threads()},
                "reference_checks_fp64": verify(rotation), "floors": {}, "fits": []}
    rotation = rotation.float()
    batches = [data(torch.Generator().manual_seed(seed), TEST_SIZE, n, rotation)
               for seed, n in zip(TEST_SEEDS, TEST_LENGTHS)]
    for n, (_, _, order, x) in zip(TEST_LENGTHS, batches):
        evidence["floors"][n] = risk_floors(x, teacher(x, order), n)
    for seed in SEEDS:
        initial = 0.02 * torch.randn(ADDRESS, ADDRESS, generator=torch.Generator().manual_seed(seed))
        for mode in MODELS:
            model, row = fit(mode, initial, rotation, seed)
            row.update({"model": mode, "seed": seed,
                        "test": {n: evaluate(model, batch) for n, batch in zip(TEST_LENGTHS, batches)}})
            evidence["fits"].append(row)
            OUTPUT.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            print(seed, mode, [round(v["forward_ratio"], 6) for v in row["test"].values()], flush=True)


if __name__ == "__main__":
    main()
