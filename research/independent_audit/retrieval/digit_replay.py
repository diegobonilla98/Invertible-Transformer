import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax
from sklearn.datasets import load_digits
from torch import nn

from research.independent_audit.digit_pilot import AttentionCoupling, scores
from src.candidates.addressed_matern import AddressedMatern


DIRECTORY = Path(__file__).resolve().parent
ARCHIVE = DIRECTORY.parent / "digit_results.json"
OUTPUT = DIRECTORY / "digit_replay_results.json"
BATCH = 32
REPEATS = 41


class ArchivedDigitFlow(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(8, 8))
        self.logscale = nn.Parameter(torch.zeros(8, 8))
        self.layers = nn.ModuleList()
        rotations = torch.linalg.qr(torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(410))).Q
        self.register_buffer("rotations", rotations)
        if kind != "shell":
            for _ in range(3):
                self.layers.append(AttentionCoupling() if kind == "coupling" else AddressedMatern(8, kind == "constant"))

    def forward(self, x, inverse=False):
        ld = x.new_zeros(len(x))
        if inverse:
            x = (x - self.bias) * (-self.logscale).exp()
            ld = ld - self.logscale.sum()
            for index in reversed(range(len(self.rotations))):
                if self.layers:
                    x, inc = self.layers[index](x, inverse=True)
                    ld = ld + inc
                x = x @ self.rotations[index].mT
            return x, ld
        for index, rotation in enumerate(self.rotations):
            x = x @ rotation
            if self.layers:
                x, inc = self.layers[index](x)
                ld = ld + inc
        return x * self.logscale.exp() + self.bias, ld + self.logscale.sum()


def independent_layer(x, p, kind, inverse):
    if kind == "coupling":
        address, v = np.split(x, 2, axis=-1)
        q, k = np.split(address @ p["qk"], 2, axis=-1)
        read = softmax(q * k.transpose(0, 2, 1), axis=-1) @ address
        a, b, c, d = p["coefficients"]
        logscale = np.tanh(a * read + b * address + p["offset"])
        shift = c * read + d * address
        if inverse:
            return np.concatenate((address, (v - shift) * np.exp(-logscale)), axis=-1), -logscale.sum((1, 2))
        return np.concatenate((address, v * np.exp(logscale) + shift), axis=-1), logscale.sum((1, 2))
    payload = x[:, :, 2:]
    chart = x[:, :, :2] + np.tanh(payload @ p["chart.weight"].T + p["chart.bias"])
    h, g = chart[:, :, 0], chart[:, :, 1]
    shift, scale, drift = np.tanh(p["motion"])
    if inverse:
        logscale = scale * np.tanh(h)
        v = (g - drift * np.tanh(h)) * np.exp(-logscale)
        u = h - shift * np.tanh(v)
        dest = np.stack((u, v), axis=-1)
        source = dest
    else:
        u = h + shift * np.tanh(g)
        logscale = scale * np.tanh(u)
        v = g * np.exp(logscale) + drift * np.tanh(u)
        source = chart
        dest = np.stack((u, v), axis=-1)
    if kind == "constant":
        source = np.zeros_like(source)
    q, k = np.split(source @ p["address.weight"].T + p["address.bias"], 2, axis=-1)
    distance = np.abs(q - k.transpose(0, 2, 1))
    kernel = (1 + distance) * np.exp(-distance)
    w = kernel / np.sqrt((0.001 + kernel.sum(2, keepdims=True)) * (0.001 + kernel.sum(1, keepdims=True)))
    wt = w.transpose(0, 2, 1)
    strength, divisor = 2 * np.tanh(p["gains"])
    if inverse:
        strength, divisor = -divisor, -strength
    s, t = np.split(payload, 2, axis=-1)
    first = s + strength * (w @ t)
    second = t - strength * (wt @ s)
    result_s = np.linalg.solve(np.eye(x.shape[1]) + divisor ** 2 * (w @ wt), first + divisor * (w @ second))
    result_t = second - divisor * (wt @ result_s)
    new_payload = np.concatenate((result_s, result_t), axis=-1)
    sv2 = np.linalg.svd(w, compute_uv=False) ** 2
    logdet = s.shape[2] * (np.log1p(strength ** 2 * sv2) - np.log1p(divisor ** 2 * sv2)).sum(1)
    result = np.concatenate((dest - np.tanh(new_payload @ p["chart.weight"].T + p["chart.bias"]), new_payload), axis=-1)
    return result, logdet + (-1 if inverse else 1) * logscale.sum(1)


def independent_flow(x, weights, rotations, kind, inverse=False, literal_rotation_inverse=False):
    shell_ld = float(weights["logscale"].sum())
    ld = np.full(len(x), -shell_ld if inverse else shell_ld)
    if inverse:
        x = (x - weights["bias"]) * np.exp(-weights["logscale"])
    for i in (range(2, -1, -1) if inverse else range(3)):
        if not inverse:
            x = x @ rotations[i]
        if kind != "shell":
            prefix = f"layers.{i}."
            params = {name[len(prefix):]: value for name, value in weights.items() if name.startswith(prefix)}
            x, inc = independent_layer(x, params, kind, inverse)
            ld += inc
        if inverse:
            x = x @ (np.linalg.inv(rotations[i]) if literal_rotation_inverse else rotations[i].T)
    if not inverse:
        x = x * np.exp(weights["logscale"]) + weights["bias"]
    return x, ld


def held_split():
    raw = torch.as_tensor(load_digits().images, dtype=torch.float32)
    ids = torch.randperm(len(raw), generator=torch.Generator().manual_seed(62017))
    train_ids, test_ids = ids.split([int(.7 * len(raw)), len(raw) - int(.7 * len(raw))])
    train = raw[train_ids].double().numpy()
    test = raw[test_ids]
    noise = torch.rand(test.shape, generator=torch.Generator().manual_seed(62018))
    scale = np.maximum(0.3, np.sqrt(np.mean((train - train.mean(0)) ** 2, axis=0) + 1/12))
    held = (test.double().numpy() + noise.double().numpy() - train.mean(0) - 0.5) / scale
    hashes = [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in (raw, ids)]
    return held, float(np.log(scale).mean()), hashes


def restore(run):
    module = ArchivedDigitFlow(run["model"])
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.copy_(torch.tensor(run["weights"][name], dtype=parameter.dtype))
    return module


@torch.no_grad()
def timing(model, batch):
    for _ in range(8):
        model(batch)
        model(batch, inverse=True)
    times = ([], [])
    for i in range(REPEATS):
        for direction in (i % 2, 1 - i % 2):
            start = time.perf_counter_ns()
            model(batch, inverse=bool(direction))
            times[direction].append((time.perf_counter_ns() - start) / 1e6)
    return [statistics.median(v) for v in times]


def training_memory(run, batch, correction):
    module = restore(run)
    optimizer = torch.optim.Adam(module.parameters(), lr=0.003)

    def step():
        optimizer.zero_grad(set_to_none=True)
        loss = scores(module, batch, correction).mean()
        loss.backward()
        optimizer.step()

    step()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        for name, parameter in module.named_parameters():
            parameter.copy_(torch.tensor(run["weights"][name]))
    persisted = [batch, correction, *module.parameters(), *module.buffers()]
    for state in optimizer.state.values():
        persisted.extend(v for v in state.values() if torch.is_tensor(v))
    start_bytes = sum(x.untyped_storage().nbytes() for x in {t.untyped_storage().data_ptr(): t for t in persisted}.values())
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as profiler:
        step()
    events = sorted((x.start_ns(), x.nbytes()) for x in profiler.profiler.kineto_results.events()
                    if x.name() == "[memory]" and x.device_type() == torch.autograd.DeviceType.CPU)
    live = peak = minimum = 0
    for _, size in events:
        live += size
        peak = max(peak, live)
        minimum = min(minimum, live)
    return {"preexisting_tensor_bytes": start_bytes, "peak_additional_tensor_bytes": peak,
            "peak_training_tensor_bytes": start_bytes + peak, "minimum_running_delta_bytes": minimum,
            "live_at_end_delta_bytes": live, "memory_event_count": len(events)}


def run():
    torch.set_num_threads(1)
    archive = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    held, correction, hashes = held_split()
    if hashes != [archive["sha256_images"], archive["split_sha256"]]:
        raise ValueError("Digit source or split changed.")
    rotations = torch.linalg.qr(torch.randn(3, 8, 8, generator=torch.Generator().manual_seed(410))).Q.double().numpy()
    targets = np.random.default_rng(12871).standard_normal(held.shape)
    batch = torch.tensor(held[:BATCH], dtype=torch.float32)
    archive_sha = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    result = {"archive_sha256": archive_sha, "hashes_verified": True, "held_images": len(held),
              "rotations_max_orthogonality_error": float(np.max(np.abs(rotations.transpose(0, 2, 1) @ rotations - np.eye(8)))),
              "rounded_rotation_joint_forward_logdet": float(8 * np.linalg.slogdet(rotations)[1].sum()),
              "torch": torch.__version__, "platform": platform.platform(), "processor": platform.processor(),
              "torch_threads": torch.get_num_threads(), "timing_repeats": REPEATS, "batch": BATCH,
              "runs": [], "comparisons": []}
    for item in archive["runs"]:
        weights = {k: np.asarray(v, dtype=np.float64) for k, v in item["weights"].items()}
        kind = item["model"]
        z, ld = independent_flow(held, weights, rotations, kind)
        recovered, ild = independent_flow(z, weights, rotations, kind, True)
        true_recovered, _ = independent_flow(z, weights, rotations, kind, True, True)
        independent, target_ild = independent_flow(targets, weights, rotations, kind, True)
        returned, target_ld = independent_flow(independent, weights, rotations, kind)
        true_inverse, _ = independent_flow(targets, weights, rotations, kind, True, True)
        true_returned, _ = independent_flow(true_inverse, weights, rotations, kind)
        scores = (np.einsum("bij,bij->b", z, z)/2 - ld) / 64 + math.log(2*math.pi)/2 + correction
        model = restore(item)
        with torch.no_grad():
            pz, pld = model(batch)
            px, pil = model(torch.tensor(targets[:BATCH], dtype=torch.float32), inverse=True)
        states = torch.tensor(held[0], dtype=torch.float64)
        full = restore(item).double()
        ambient = torch.func.jacrev(lambda t: full(t[None])[0][0])(states).reshape(64, 64)
        actual = torch.linalg.slogdet(ambient).logabsdet.item()
        row = {"kind": kind, "seed": item["seed"], "budget": item["budget"], "parameters": item["parameters"],
               "steps_archived": item["updates"], "seconds_archived": item["seconds"],
               "nats_pixel_independent": float(scores.mean()), "nats_pixel_archived": item["nats_pixel"],
               "max_per_image_nll_difference": float(np.max(np.abs(scores - item["held_nll"]))),
               "max_inverse_after_forward": float(np.abs(recovered - held).max()),
               "max_forward_after_inverse": float(np.abs(returned - targets).max()),
               "explicit_inverse_of_rounded_rotations_both_closures_max": float(max(np.abs(true_recovered - held).max(), np.abs(true_returned - targets).max())),
               "max_both_ld_closures": float(max(np.abs(ild + ld).max(), np.abs(target_ild + target_ld).max())),
               "max_forward_state_vs_production_fp32": float(np.abs(pz.numpy() - z[:BATCH]).max()),
               "max_inverse_state_vs_production_fp32": float(np.abs(px.numpy() - independent[:BATCH]).max()),
               "max_forward_ld_vs_production_fp32": float(np.abs(pld.numpy() - ld[:BATCH]).max()),
               "max_inverse_ld_vs_production_fp32": float(np.abs(pil.numpy() - target_ild[:BATCH]).max()),
               "ambient_64d_vs_arch_formula_logdet_difference": abs(actual - ld[0]),
               "ambient_64d_with_rotation_constant_error": abs(actual - ld[0] - result["rounded_rotation_joint_forward_logdet"]),
               "batch32_median_forward_inverse_ms": timing(model, batch)}
        if item["budget"] == "updates":
            row["memory"] = training_memory(item, batch, torch.tensor(correction, dtype=batch.dtype))
        result["runs"].append(row)
    for seed in sorted({r["seed"] for r in result["runs"]}):
        for budget in ("updates", "time"):
            runs = [r for r in result["runs"] if r["seed"] == seed and r["budget"] == budget]
            best = min((r for r in runs if r["kind"] != "matern"), key=lambda r: r["nats_pixel_independent"])
            full = next(r for r in runs if r["kind"] == "matern")
            result["comparisons"].append({"seed": seed, "budget": budget, "best_control": best["kind"],
                                          "matern_minus_best_nats_pixel": full["nats_pixel_independent"] - best["nats_pixel_independent"],
                                          "matern_steps": full["steps_archived"], "best_steps": best["steps_archived"]})
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["comparisons"])


if __name__ == "__main__":
    run()
