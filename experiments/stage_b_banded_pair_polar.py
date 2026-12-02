import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from experiments.pair_polar_transport_checks import bump_transform, log_volume, pair_coordinates, positive_root
from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport
from src.candidates.pair_polar_transport import PairPolarTransport
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "stage_b_banded_pair_polar_v1.json"
CONFIG = {"bands": 2, "band_width": 3, "tokens": 8, "transfer_tokens": 16, "train_examples": 1024,
          "test_examples": 256, "seeds": (41, 137, 231), "steps": 165, "batch": 40, "learning_rate": 0.008,
          "logdet_weight": 0.2, "threads": 2, "teacher_scale": 0.16}


class CrossBandTeacher:
    def __call__(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)

    @staticmethod
    def _transform(state, direction):
        bands, width = CONFIG["bands"], CONFIG["band_width"]
        pairs = state.unflatten(-1, (bands, width)).unflatten(-3, (-1, 2)).transpose(-3, -2)
        inner = state.new_tensor([0.65, 0.65, 0.60])
        outer = state.new_tensor([1.50, 1.50, 1.50])
        coordinates, valid = pair_coordinates(pairs, outer)
        ramps = ((outer - coordinates.abs()) / (outer - inner)).clamp(0, 1)
        guard = (ramps.square() * (3 - 2 * ramps)).prod(dim=-1) * valid
        _, inverse = positive_root(coordinates)
        frame = inverse @ torch.where(valid[..., None, None], pairs, 0)
        signals = torch.stack((frame[..., 0, 1], frame[..., 0, 2], frame[..., 1, 2]), dim=-1)
        donor = (guard[..., None] * signals).roll(-1, dims=-2).mean(dim=-3, keepdim=True)
        baseline = state.new_tensor([[0.032, -0.023, 0.020], [-0.030, 0.026, -0.018]])
        gain = (CONFIG["teacher_scale"] * donor + baseline) * inner * guard[..., None]
        changed, logdet = bump_transform(coordinates, gain, inner, direction)
        root, _ = positive_root(changed)
        mapped = torch.where(valid[..., None, None], root @ frame, pairs)
        volume = log_volume(changed, width) - log_volume(coordinates, width)
        return mapped.transpose(-3, -2).flatten(-2).flatten(-3, -2), (logdet + volume).sum(dim=(-2, -1))


class IndependentBands(nn.Module):
    def __init__(self):
        super().__init__()
        self.bands = nn.ModuleList(PairPolarTransport(CONFIG["band_width"], heads=2, width=6)
                                   for _ in range(CONFIG["bands"]))

    def _transform(self, inputs, direction):
        paired = zip(self.bands, inputs.split(CONFIG["band_width"], dim=-1))
        outputs = [(model(x) if direction == 1 else model.inverse(x)) for model, x in paired]
        return torch.cat(tuple(state for state, _ in outputs), dim=-1), sum(logdet for _, logdet in outputs)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


def build(mode):
    features = CONFIG["bands"] * CONFIG["band_width"]
    if mode == "independent_bands":
        return IndependentBands()
    if mode == "single_band":
        return PairPolarTransport(features, heads=3, width=5, inner=(1.1, 1.1, 0.6), outer=(1.8, 1.8, 1.5))
    return BandedPairPolarTransport(features, bands=CONFIG["bands"], heads=2, width=6)


def sequences(examples, tokens, seed, dtype=torch.float32):
    rng = torch.Generator().manual_seed(seed)
    bands, width = CONFIG["bands"], CONFIG["band_width"]
    shape = (examples, tokens // 2, bands)
    rotate = torch.linalg.qr(torch.randn(*shape, width, 2, generator=rng, dtype=dtype), mode="reduced").Q.mT
    signs = 2 * torch.randint(0, 2, (*shape, 2, 1), generator=rng) - 1
    coords = 0.34 * torch.randn(*shape, 3, generator=rng, dtype=dtype)
    root, _ = positive_root(coords)
    return ((root @ (rotate * signs)).transpose(-3, -2).flatten(-2)).flatten(-3, -2)


def preflight(teacher):
    x, y = sequences(2, 4, 9310, torch.float64)
    output, ld = teacher(x)
    reconstructed, ild = teacher.inverse(output)
    independent, independent_ld = teacher.inverse(y)
    f_j = jacobian(teacher, x)
    i_j = jacobian(teacher.inverse, y)
    metrics = {"roundtrip": float((reconstructed - x).norm()), "independent_roundtrip": float((teacher(independent)[0] - y).norm()),
               "logdet": float((ld - torch.linalg.slogdet(f_j)[1]).abs()),
               "independent_inverse_logdet": float((independent_ld - torch.linalg.slogdet(i_j)[1]).abs()),
               "closure": float((ld + ild).abs())}
    assert max(metrics.values()) < 1e-11
    return metrics


def fit(mode, seed, data, target, target_ld):
    torch.manual_seed(seed)
    model = build(mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"])
    rng = torch.Generator().manual_seed(seed + 50000)
    baseline = (data - target).square().mean()
    baseline_ld = target_ld.square().mean()
    start = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        batch = torch.randint(len(data), (CONFIG["batch"],), generator=rng)
        predicted, predicted_ld = model(data[batch])
        loss = (predicted - target[batch]).square().mean() / baseline
        loss = loss + CONFIG["logdet_weight"] * (predicted_ld - target_ld[batch]).square().mean() / baseline_ld
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, time.perf_counter() - start


@torch.no_grad()
def measure(model, teacher, tokens, seed):
    data = sequences(CONFIG["test_examples"], tokens, seed)
    independent = sequences(CONFIG["test_examples"], tokens, seed + 731)
    target, ld_target = teacher(data)
    target_inverse, ld_target_inverse = teacher.inverse(independent)
    y, ld = model(data)
    x, ild = model.inverse(independent)
    recovered, closure = model.inverse(y)
    other_recovered, other_closure = model(x)
    changed = data.clone()
    width = CONFIG["band_width"]
    changed[:, -2:, width:] *= -1
    target_remote = (teacher(changed)[0] - target)[:, :2, :width]
    actual_remote = (model(changed)[0] - y)[:, :2, :width]
    original_pairs = data.unflatten(-2, (-1, 2))
    target_pairs = target.unflatten(-2, (-1, 2))
    basis = torch.linalg.qr(original_pairs.mT, mode="reduced").Q
    span_gap = target_pairs - (target_pairs @ basis) @ basis.mT
    denominator = (data - target).square().sum()
    band_motion = (data - target).unflatten(-1, (CONFIG["bands"], width)).square().mean(dim=(0, 1, 3)).sqrt()
    band_defects = (y - target).unflatten(-1, (CONFIG["bands"], width)).square().mean(dim=(0, 1, 3)).sqrt()
    assert band_motion.min() > 0.001
    return {"forward_relative_mse": float((y - target).square().sum() / denominator),
            "independent_inverse_relative_mse": float((x - target_inverse).square().sum() / (independent - target_inverse).square().sum()),
            "logdet_rmse_per_token": float((ld - ld_target).square().mean().sqrt() / tokens),
            "inverse_logdet_rmse_per_token": float((ild - ld_target_inverse).square().mean().sqrt() / tokens),
            "remote_relative_mse": float((actual_remote - target_remote).square().sum() / target_remote.square().sum()),
            "remote_teacher_rms": float(target_remote.square().mean().sqrt()),
            "remote_learned_rms": float(actual_remote.square().mean().sqrt()),
            "unbanded_forward_mse_lower_bound": float(span_gap.square().sum() / denominator),
            "teacher_band_motion_min_rms": float(band_motion.min()), "teacher_band_motion_max_rms": float(band_motion.max()),
            "student_max_band_rmse": float(band_defects.max()),
            "roundtrip_relative_error": float((recovered - data).norm() / data.norm()),
            "independent_roundtrip_relative_error": float((other_recovered - independent).norm() / independent.norm()),
            "logdet_closure_max": float(torch.maximum((closure + ld).abs().max(), (other_closure + ild).abs().max()))}


def summarize(rows, modes):
    report = {}
    for mode in modes:
        items = [row for row in rows if row["model"] == mode]
        report[mode] = {"parameters": items[0]["parameters"]}
        for scenario in ("heldout", "transfer"):
            metrics = {key: [row[scenario][key] for row in items] for key in items[0][scenario]}
            report[mode][scenario] = {key: {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
                                      for key, values in metrics.items()}
    return report


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(CONFIG["threads"])
    teacher = CrossBandTeacher()
    checks = preflight(teacher)
    modes = ("independent_bands", "single_band", "joint_bands")
    rows = []
    for seed in CONFIG["seeds"]:
        data = sequences(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
        with torch.no_grad():
            target, target_ld = teacher(data)
        for mode in modes:
            model, latency = fit(mode, seed, data, target, target_ld)
            heldout = measure(model, teacher, CONFIG["tokens"], seed + 20000)
            transfer = measure(model, teacher, CONFIG["transfer_tokens"], seed + 30000)
            row = {"seed": seed, "model": mode, "parameters": sum(p.numel() for p in model.parameters()),
                   "seconds": latency, "heldout": heldout, "transfer": transfer}
            rows.append(row)
            print(seed, mode, f"state {heldout['forward_relative_mse']:.4f}",
                  f"remote {heldout['remote_relative_mse']:.4f}", flush=True)
    report = {"configuration": CONFIG, "torch": torch.__version__, "checks": checks, "rows": rows, "summary": summarize(rows, modes)}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
