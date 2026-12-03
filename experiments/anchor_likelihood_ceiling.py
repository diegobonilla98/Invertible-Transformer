import hashlib
import json
from pathlib import Path

import torch

from experiments import stage_d_anchor_capacity_fit as pair_study
from experiments import stage_d_multi_companion_fit as group_study
from experiments.chart_capacity_diagnostics import BATCH, HELD, JITTER, LOG_UNITS, SEEDS
from experiments.chart_capacity_diagnostics_likelihood import chart_weights
from experiments.stage_d_fashion import CACHE, FILES
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess


OUTPUT = Path(__file__).parent / "results" / "anchor_likelihood_ceiling.json"
ARMS = ((pair_study, "anchor_full", 2), (group_study, "group_full", 3))
ITERATIONS = 128


def chart(stored, name, seed):
    path = stored.OUTPUT / f"wall_time_{name}_{seed}.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    assert saved["name"] == name and saved["seed"] == seed and saved["budget"] == "wall_time"
    model = stored.build(name, "native").eval().requires_grad_(False)
    model.load_state_dict(saved["model"])
    return model, saved["logit_mean"], saved["logit_std"], hashlib.sha256(path.read_bytes()).hexdigest()


def gaussian_terms(coordinate, delta, band_width, factor):
    a, v = coordinate[..., :1], coordinate[..., 1:]
    da, dv = delta[..., :1], delta[..., 1:]
    anchor_scale = band_width * (2 * a).exp() / factor**2
    radial = band_width * da - 0.5 * anchor_scale * (2 * da).expm1()
    companion = -(v * dv + 0.5 * dv.square()) / factor**2
    derivative_a = band_width - anchor_scale * (2 * da).exp()
    derivative_v = -(v + dv) / factor**2
    return torch.cat((radial, companion), dim=-1), torch.cat((derivative_a, derivative_v), dim=-1)


def objective(values, coords, move, slope, band_width, factor):
    displacement = (move * values).sum(dim=-1)
    derivative = 1 + (slope * values).sum(dim=-1)
    energy, energy_gradient = gaussian_terms(coords, displacement, band_width, factor)
    return energy + derivative.log(), move * energy_gradient[..., None] + slope / derivative[..., None]


def optimize(coords, move, slope, band_width, factor):
    upper_a = coords[..., :1] + move[..., :1, :].abs().sum(dim=-1)
    radial = 2 * band_width * (2 * upper_a).exp() / factor**2
    ambient = torch.cat((radial, torch.full_like(coords[..., 1:], factor**-2)), dim=-1)
    curvature = ambient * move.square().sum(dim=-1) + slope.square().sum(dim=-1) / (
        1 - slope.abs().sum(dim=-1)
    ).square()
    step = curvature.clamp_min(1e-14).reciprocal()
    point = torch.zeros_like(move)
    for _ in range(ITERATIONS):
        _, tangent = objective(point, coords, move, slope, band_width, factor)
        point = (point + step[..., None] * tangent).clamp(-1, 1)
    score, tangent = objective(point, coords, move, slope, band_width, factor)
    gap = (tangent.abs() - tangent * point).sum(dim=-1)
    return score, score + gap


def independent_displacement_envelope(coords, limits, active, move, slope, band_width, factor):
    optimal = torch.full_like(coords, 0)
    optimal[..., 0] = torch.log(coords.new_tensor(factor))
    radius = move.abs().sum(dim=-1)
    desired = optimal - coords
    capped = torch.maximum(-radius, torch.minimum(radius, desired))
    interval = torch.maximum(-limits, torch.minimum(limits, optimal)) - coords
    unrestricted = torch.where(active, interval, 0)
    log_slope = slope.abs().sum(dim=-1).log1p()
    capped_energy = gaussian_terms(coords, capped, band_width, factor)[0]
    unrestricted_energy = gaussian_terms(coords, unrestricted, band_width, factor)[0]
    return capped_energy + log_slope, unrestricted_energy + log_slope


def group_sum(values):
    return values.sum(dim=(-1, -2, -3))


def stage_factors(lattice, pre):
    wrapper = lattice.fibre
    unit = wrapper.fibre
    _, pairs = unit._layout(lattice._chart(pre * wrapper.factor))
    _, _, stored, gate, signature = unit._chart(pairs)
    limits = torch.tensor([unit.radial[0]] + [unit.companion[0]] * (unit.table_width - 1), dtype=pre.dtype)
    if gate.ndim < stored.ndim:
        gate = gate[..., None]
    gate = gate * unit.active_axes.to(gate)
    active = (stored.abs() < 1) & (gate > 0)
    coords = stored * limits
    actual_response = unit._tables(signature).tanh()
    return coords, limits, gate, active, actual_response, unit, wrapper.factor


def direct_score(before, after, ld):
    return -0.5 * (after.double().square() - before.double().square()).sum(dim=(-1, -2)) + ld.double()


def batch_oracle(lattice, inputs, masked_axes):
    analytic, native_ld = lattice(inputs)
    native_gain = direct_score(inputs, analytic, native_ld)
    coords, limits, gate, active, responses, unit, factor = stage_factors(lattice, inputs)
    width = unit.band_width
    flags = torch.arange(unit.table_width)
    subset = (flags == 0) | ((flags - 1) % width < masked_axes)
    neutral = torch.ones_like(coords[..., 0])
    m, s = chart_weights(coords, limits, neutral, gate * active, unit.bins, unit.max_deviation)
    actual = objective(responses, coords, m, s, width, factor)[0]
    discrepancy = float((group_sum(actual) - native_gain).abs().max())
    assert discrepancy < 1e-10
    lower, upper = optimize(coords, m, s, width, factor)
    high_m, high_s = chart_weights(coords, limits, neutral, gate * active, unit.bins, 0.98)
    high_lo, high_hi = optimize(coords, high_m, high_s, width, factor)
    unit_m, unit_s = chart_weights(coords, limits, neutral, active, unit.bins, 0.98)
    unit_lo, unit_hi = optimize(coords, unit_m, unit_s, width, factor)
    independent, full_interval = independent_displacement_envelope(coords, limits, active, m, s, width, factor)
    assert float((group_sum(actual) - group_sum(upper)).max()) < 2e-8
    for stronger, weaker in ((high_hi, lower), (unit_hi, high_lo), (independent, lower), (full_interval, independent)):
        assert float((group_sum(weaker) - group_sum(stronger)).max()) < 1e-8
    return {
        "actual_score_gain": native_gain,
        "actual_masked_on_same_inputs": group_sum(actual * subset),
        "free_table_lower": group_sum(lower),
        "free_table_upper": group_sum(upper),
        "free_table_masked_lower": group_sum(lower * subset),
        "free_table_masked_upper": group_sum(upper * subset),
        "free_table_radial_lower": lower[..., 0].sum(dim=(-1, -2)),
        "free_table_radial_upper": upper[..., 0].sum(dim=(-1, -2)),
        "budget_098_same_gate_lower": group_sum(high_lo),
        "budget_098_same_gate_upper": group_sum(high_hi),
        "budget_098_unit_gate_lower": group_sum(unit_lo),
        "budget_098_unit_gate_upper": group_sum(unit_hi),
        "independent_slope_and_displacement_upper": group_sum(independent),
        "independent_slope_and_full_interval_upper": group_sum(full_interval),
    }, {
        "native_score_parity_max_nats": discrepancy,
        "active_ambient_fraction": float(active.sum() / inputs.numel()),
        "table_positive_gate_fraction": float((gate > 0).double().mean()),
        "active_masked_ambient_fraction": float((active & subset).sum() / inputs.numel()),
    }, analytic, native_ld


def audit_seed(study, name, masked, seed, data):
    model, mean, scale, digest = chart(study, name, seed)
    comparator, ref_mean, ref_scale, ref_digest = chart(study, "dense_coupling", seed)
    assert torch.equal(mean, ref_mean) and torch.equal(scale, ref_scale)
    inputs, correction = preprocess(data[HELD], torch.Generator().manual_seed(JITTER), mean, scale)
    totals, metrics, bpd = {}, [], {name: [], "dense_coupling": []}
    for first, jac in zip(inputs.split(BATCH), correction.split(BATCH), strict=True):
        mapped = first
        cumulative = first.new_zeros(len(first))
        for layer in model.layers[:-1]:
            mapped, increment = layer(mapped)
            cumulative = cumulative + increment
        last = model.layers[-1]
        pre, feature_logdet = last.features(mapped)
        scores, properties, actual, ld = batch_oracle(last.mixer, pre.double(), masked)
        metrics.append(properties)
        for label, batch in scores.items():
            totals.setdefault(label, []).append(batch)
        direct = (-0.5 * (actual.square() + torch.log(actual.new_tensor(2 * torch.pi)))).sum(dim=(-2, -1))
        bpd[name].append(8 - (direct + ld + cumulative + feature_logdet + jac) / LOG_UNITS)
        dense, dense_ld = comparator(first)
        dense_score = (-0.5 * (dense.double().square() + torch.log(direct.new_tensor(2 * torch.pi)))).sum(dim=(-2, -1))
        bpd["dense_coupling"].append(8 - (dense_score + dense_ld + jac) / LOG_UNITS)
    samples = {label: torch.cat(parts) for label, parts in totals.items()}
    means = {label: float(values.mean() / LOG_UNITS) for label, values in samples.items()}
    check = {
        label: (max(row[label] for row in metrics) if label.endswith("_nats") else
                sum(row[label] for row in metrics) / len(metrics))
        for label in metrics[0]
    }
    widths = {}
    for prefix in ("free_table", "free_table_masked", "budget_098_same_gate", "budget_098_unit_gate"):
        bounds = samples[prefix + "_upper"] - samples[prefix + "_lower"]
        widths[prefix] = {"max_nats": float(bounds.max()), "mean_bpd": float(bounds.mean() / LOG_UNITS)}
    return {
        "arm": name, "seed": seed, "checkpoint_sha256": digest, "dense_checkpoint_sha256": ref_digest,
        "kept_companion_axes_in_mask": masked,
        "score_gains_bpd": means, "certificate_interval_width": widths, "oracle_checks": check,
        "held_fitted_bpd": {label: float(torch.cat(values).mean()) for label, values in bpd.items()},
    }


def derivative_check():
    coords = torch.tensor([-0.37, 1.64, -0.93, 0.14, 1.1], dtype=torch.float64)
    limits = coords.new_tensor([1.1, 2.5, 2.5, 2.5, 2.5])
    gate = coords.new_tensor([0.3, 0.4, 1.0, 0.0, 0.99])
    m, s = chart_weights(coords, limits, coords.new_tensor(1), gate, 6, 0.8)
    point = torch.randn(m.shape, generator=torch.Generator().manual_seed(94153), dtype=coords.dtype).tanh().requires_grad_()
    value, derived = objective(point, coords, m, s, 4, 1)
    error = float((torch.autograd.grad(value.sum(), point)[0] - derived).abs().max().detach())
    assert error < 1e-15
    return error


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing anchor likelihood evidence at {OUTPUT}")
    torch.set_num_threads(2)
    filename = "train-images-idx3-ubyte.gz"
    path = CACHE / filename
    assert path.is_file() and hashlib.md5(path.read_bytes()).hexdigest() == FILES[filename]
    training, _, split_hash = load_split("cpu")
    records = []
    with torch.no_grad():
        for study, name, masked_axes in ARMS:
            for seed in SEEDS:
                records.append(audit_seed(study, name, masked_axes, seed, training))
                print(f"{name} {seed} completed", flush=True)
    result = {"device": "cpu", "scope": "exact-real pointwise ceiling on frozen Gaussian-base final chart, held training-only panel",
              "panel": [HELD.start, HELD.stop], "split_sha256": split_hash, "projected_gradient_steps": ITERATIONS,
              "derivative_parity_max": derivative_check(), "results": records}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
