import hashlib
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_fit as station
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


OUTPUT = Path(__file__).parent / "results" / "query_specific_station_routing.json"
ADDRESS = 16
FEATURES = ADDRESS + 2
TRAIN_WIDTH = 8
EVAL_WIDTHS = (8, 16)
MODELS = ("joint", "pooled", "local")
SEEDS = (53113, 53137, 53147)
BATCH = 48
STEPS = 300
TRAIN_PER_MONTH = 104
DEV_PER_MONTH = 56
ESCAPE = 0.05
PAYLOAD_SCALE = 0.35
RADIAL_INTERVAL = (0.45, 2.15)


def station_split():
    manifest, receipt_sha = data.receipt()
    if [period[0] for period in manifest["cells"]["train"]] != [2021, 2022]:
        raise ValueError("controlled routing must use the original NAPS 2021 and 2022 training sites only")
    panel = data._assemble_selected(("train",), manifest, 64)["train"]
    years = panel["start"].astype("datetime64[Y]").astype(str)
    raw = panel["windows"]
    development = [raw[years == str(year)] for year in (2021, 2022)]
    train_columns = development[0].flatten(0, -2)
    center = train_columns.median(dim=0).values
    dispersion = (train_columns - center).abs().quantile(0.7, dim=0).clamp_min(0.25)
    return [(x, panel["months"][years == str(year)]) for x, year in zip(development, (2021, 2022), strict=True)], center, dispersion, receipt_sha


def assemble_examples(raw, months, center, dispersion, slots, count, seed):
    rng = np.random.default_rng(seed)
    groups, labels = [], []
    for month in np.unique(months):
        examples = np.flatnonzero(months == month)
        indices = rng.choice(examples, (count, 2, slots), replace=True)
        times = rng.integers(raw.shape[1], size=(count, 2, slots))
        values = raw[indices, times]
        signals = ((values - center) / dispersion).tanh().float()
        address = rng.random((count, ADDRESS)).argsort(-1)[:, :slots]
        owners = rng.random((count, 2, slots)).argsort(-1)
        slots_by_address = np.take_along_axis(address[:, None, :], owners, axis=-1)
        signs = torch.from_numpy(rng.choice((-1, 1), size=(count, ADDRESS))).float()
        keys = nn.functional.one_hot(torch.from_numpy(slots_by_address), ADDRESS).float() * signs[:, None, None, :]
        fields = signals[..., 2:3] * PAYLOAD_SCALE
        encoded = direction_from(keys / np.sqrt(2), fields)
        radii = 1.30 + 0.48 * signals[..., :1] + 0.11 * signals[..., 3:4]
        groups.append(encoded * radii)
        labels.extend([month] * count)
    return torch.cat(groups), np.asarray(labels)


def direction_from(address, payload):
    filler = (1 - address.square().sum(dim=-1, keepdim=True) - payload.square()).sqrt()
    return torch.cat((address, payload, filler), dim=-1)


def invariant_direction(state):
    low, _ = RADIAL_INTERVAL
    radius = torch.linalg.vector_norm(state, dim=-1)
    fraction = (2 * radius / low - 1).clamp(0, 1)
    taper = fraction.square() * (3 - 2 * fraction)
    return radius, (state / radius.clamp_min(low / 2)[..., None]) * taper[..., None]


def teacher_routing(descriptor):
    address = descriptor[..., :ADDRESS] * np.sqrt(2)
    payload = descriptor[..., ADDRESS:ADDRESS + 1] / PAYLOAD_SCALE
    affinity = (address @ address.flip(1).mT).square()
    return (affinity @ payload.flip(1)).squeeze(-1) / (ESCAPE + affinity.sum(dim=-1))


def factor_second_moment(query, key, value):
    q = (query.unsqueeze(-1) * query.unsqueeze(-2)).flatten(-2)
    k = (key.unsqueeze(-1) * key.unsqueeze(-2)).flatten(-2)
    numerator = q @ (k.mT @ value)
    denominator = ESCAPE + q @ k.sum(dim=-2, keepdim=True).mT
    return numerator / denominator


class RouteModel(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.query = nn.Linear(ADDRESS, ADDRESS, bias=False)
        self.key = nn.Linear(ADDRESS, ADDRESS, bias=False)
        self.values = nn.Linear(FEATURES, 4, bias=False)
        self.readout = nn.Sequential(nn.Linear(FEATURES + 4, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.orthogonal_(self.query.weight)
        with torch.no_grad():
            self.key.weight.copy_(self.query.weight)
            self.values.weight[0].zero_()
            self.values.weight[0, ADDRESS] = 1.0 / PAYLOAD_SCALE

    def forward(self, descriptor, scramble=False):
        own_address = descriptor[..., :ADDRESS] * np.sqrt(2)
        query = self.query(own_address)
        if self.mode == "pooled":
            query = query.mean(dim=-2, keepdim=True).expand_as(query)
        elif scramble:
            query = query.roll(1, dims=-2)
        key = self.key(own_address.flip(1))
        value = self.values(descriptor.flip(1))
        context = factor_second_moment(query, key, value)
        if self.mode == "local":
            context = context * 0
        return self.readout(torch.cat((descriptor, context), dim=-1)).squeeze(-1).tanh()


def transform(state, conditioner, reverse=False):
    low, high = RADIAL_INTERVAL
    radius, descriptor = invariant_direction(state)
    coefficients = state.new_tensor((-1.15, 1.35, 0.75))
    logits = conditioner(descriptor)[..., None] * coefficients
    normalized_radius = (2 * radius - high - low) / (high - low)
    move, slopes = quadratic_spline_displacement(normalized_radius, logits, radius.new_ones((1,)), 1.0, 0.8,
                                                  -1 if reverse else 1)
    radial_ratio = move.squeeze(-1) * (0.5 * (high - low)) / radius.clamp_min(low)
    output = state * (1 + radial_ratio)[..., None]
    logdet = (slopes.squeeze(-1) + (state.shape[-1] - 1) * radial_ratio.log1p()).sum(dim=(-2, -1))
    return output, logdet


def fit(mode, seed, examples, factory=RouteModel):
    torch.manual_seed(seed)
    model = factory(mode)
    initial = hashlib.sha256(torch.cat([value.detach().reshape(-1) for value in model.parameters()]).numpy().tobytes()).hexdigest()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0)
    _, signature = invariant_direction(examples)
    outcome = teacher_routing(signature)
    random = torch.Generator().manual_seed(seed + 5003)
    for batch in torch.randint(len(examples), (STEPS, BATCH), generator=random):
        optimizer.zero_grad(set_to_none=True)
        loss = (model(signature[batch]) - outcome[batch]).square().mean()
        loss.backward()
        optimizer.step()
    return model.eval(), initial


def perturb_payload_only(state):
    radius, signature = invariant_direction(state)
    address = signature[..., :ADDRESS]
    changed = signature.clone()
    fields = changed[:, 0, :, ADDRESS:ADDRESS + 1].roll(1, dims=-2)
    changed[:, 0] = direction_from(address[:, 0], fields)
    return changed * radius[..., None]


def masked_bank(state):
    x = state.clone()
    x[:, 0, ::2] = 0
    return x


def rms(errors):
    return float(errors.square().mean().sqrt())


@torch.no_grad()
def evaluate(model, states, months):
    predictions, truth, forward_error, inverse_error = [], [], [], []
    scrambled, true_scrambled, true_swapped, observed_swapped, observed_masked, true_masked = [], [], [], [], [], []
    permutation_errors = []
    for sample in states.split(96):
        _, descriptor = invariant_direction(sample)
        estimates, target = model(descriptor), teacher_routing(descriptor)
        predictions.append(estimates)
        truth.append(target)
        ideal, _ = transform(sample, teacher_routing)
        result, _ = transform(sample, model)
        restoring, _ = transform(ideal, model, reverse=True)
        forward_error.append(torch.linalg.vector_norm(result, dim=-1) - torch.linalg.vector_norm(ideal, dim=-1))
        inverse_error.append(torch.linalg.vector_norm(restoring, dim=-1) - torch.linalg.vector_norm(sample, dim=-1))
        scrambled.append(model(descriptor, scramble=True) - target)
        true_scrambled.append(target.roll(1, dims=-1) - target)
        flipped_donors = descriptor.clone()
        flipped_donors[:, 0] = flipped_donors[:, 0].flip(1)
        permutation_errors.append(model(flipped_donors)[:, 1] - estimates[:, 1])
        _, swapped = invariant_direction(perturb_payload_only(sample))
        true_swapped.append(teacher_routing(swapped)[:, 1] - target[:, 1])
        observed_swapped.append(model(swapped)[:, 1] - estimates[:, 1])
        _, dropped = invariant_direction(masked_bank(sample))
        true_masked.append(teacher_routing(dropped)[:, 1] - target[:, 1])
        observed_masked.append(model(dropped)[:, 1] - estimates[:, 1])
    error = torch.cat(predictions) - torch.cat(truth)
    controls = {}
    for name, actual, ideal in (("donor_payload_reassignment", observed_swapped, true_swapped), ("donor_mask", observed_masked, true_masked)):
        actual = torch.cat(actual).flatten()
        ideal = torch.cat(ideal).flatten()
        controls[name] = {"teacher_response_rms": rms(ideal), "learned_response_rms": rms(actual), "response_error_rms": rms(actual - ideal),
                          "response_correlation": float(torch.corrcoef(torch.stack((actual, ideal)))[0, 1]) if rms(actual) > 1e-8 else 0.0}
    few = states[:12]
    encoded, forward_ld = transform(few, model)
    recovered, backward_ld = transform(encoded, model, reverse=True)
    random = torch.Generator().manual_seed(9716)
    independent = torch.randn(few.shape, generator=random) * 0.3
    inverse, inverse_ld = transform(independent, model, reverse=True)
    reverse_recovered, opposite_ld = transform(inverse, model)
    return {"routing_rmse": rms(error), "forward_radius_rmse": rms(torch.cat(forward_error)),
            "inverse_radius_rmse": rms(torch.cat(inverse_error)), "scrambled_query_rmse": rms(torch.cat(scrambled)),
            "teacher_query_scramble_response_rms": rms(torch.cat(true_scrambled)),
            "same_payload_and_key_donor_permutation_max": float(torch.cat(permutation_errors).abs().max()),
            "interventions": controls, "state_closure_max": max(float((recovered - few).abs().max()), float((reverse_recovered - independent).abs().max())),
            "logdet_closure_max": max(float((forward_ld + backward_ld).abs().max()), float((inverse_ld + opposite_ld).abs().max())),
            "windows": len(states), "monthly_mse": {month: float(error[months == month].square().mean()) for month in np.unique(months)}}


def audit_teacher(examples):
    inputs = examples[:8].double()
    _, signature = invariant_direction(inputs)
    key = signature[..., :ADDRESS] * np.sqrt(2)
    val = signature[..., ADDRESS:ADDRESS + 1] / PAYLOAD_SCALE
    routed = factor_second_moment(key, key.flip(1), val.flip(1)).squeeze(-1)
    factor_error = float((routed - teacher_routing(signature)).abs().max())
    outputs, outward = transform(inputs, teacher_routing)
    recovered, inward = transform(outputs, teacher_routing, reverse=True)
    match = (key[0, 0, :2] @ key[0, 1].mT).abs().argmax(dim=-1)
    fixture = torch.stack((inputs[0, 0, :2], inputs[0, 1, match])).unsqueeze(0).requires_grad_(True)
    matrix = torch.autograd.functional.jacobian(lambda x: transform(x, teacher_routing)[0], fixture).reshape(fixture.numel(), fixture.numel())
    exact = float((torch.linalg.slogdet(matrix).logabsdet - transform(fixture, teacher_routing)[1]).abs().item())
    cross = float(matrix.reshape(2, 2, FEATURES, 2, 2, FEATURES)[0, :, :, 1].abs().max())
    moved = float((transform(fixture, teacher_routing)[0] - fixture).detach().abs().max())
    masked = fixture.detach().clone()
    masked[0, 0, 0] = 0
    probe = torch.autograd.functional.jacobian(lambda x: transform(x, teacher_routing)[0], masked).reshape(masked.numel(), masked.numel())
    masked_error = float((torch.linalg.slogdet(probe).logabsdet - transform(masked, teacher_routing)[1]).abs().item())
    assert factor_error < 1e-12 and max(exact, masked_error) < 1e-9 and min(cross, moved) > 1e-4
    result = {"exact_addressed_moment_vs_dense_teacher_max": factor_error, "ambient_logdet_error": exact,
              "ambient_logdet_error_with_zero_donor": masked_error, "ambient_max_cross_bank_jacobian": cross,
              "ambient_fixture_max_state_change": moved,
              "state_closure_max": float((recovered - inputs).abs().max()), "logdet_closure_max": float((outward + inward).abs().max())}
    return result


def bootstrap(month_pairs):
    rng = np.random.default_rng(53543)
    differences = np.asarray(month_pairs).mean(axis=0)
    chosen = rng.integers(len(differences), size=(10000, len(differences)))
    return [float(x) for x in np.quantile(differences[chosen].mean(axis=-1), (0.025, 0.975))]


def main():
    torch.set_num_threads(3)
    partitions, center, dispersion, receipt_sha = station_split()
    fit_examples, _ = assemble_examples(*partitions[0], center, dispersion, TRAIN_WIDTH, TRAIN_PER_MONTH, 53201)
    dev = {slots: assemble_examples(*partitions[1], center, dispersion, slots, DEV_PER_MONTH, 53209 + slots) for slots in EVAL_WIDTHS}
    checks = audit_teacher(dev[TRAIN_WIDTH][0])
    result = {"protocol": {"fit_year": 2021, "development_year": 2022, "steps": STEPS, "batch": BATCH, "seed": list(SEEDS),
                           "train_slots": TRAIN_WIDTH, "development_slots": list(EVAL_WIDTHS), "source_receipt_sha256": receipt_sha,
                           "uses_real_readings_as_routing_payloads_in_resampled_windows": True, "native_future_year_read": False},
              "teacher_checks": checks, "runs": []}
    for seed in SEEDS:
        inits = []
        for mode in MODELS:
            model, digest = fit(mode, seed, fit_examples)
            inits.append(digest)
            metrics = {str(slots): evaluate(model, *part) for slots, part in dev.items()}
            result["runs"].append({"mode": mode, "seed": seed, "parameters": sum(p.numel() for p in model.parameters()),
                                   "initialization_sha256": digest, "metrics": metrics})
            print(seed, mode, {slots: out["routing_rmse"] for slots, out in metrics.items()}, flush=True)
        assert len(set(inits)) == 1
    index = {(entry["seed"], entry["mode"]): entry["metrics"] for entry in result["runs"]}
    result["paired_month_bootstrap_mse_control_minus_joint"] = {
        slots: {control: bootstrap([[month_error - index[(seed, "joint")][slots]["monthly_mse"][month]
                                     for month, month_error in index[(seed, control)][slots]["monthly_mse"].items()] for seed in SEEDS])
                for control in ("pooled", "local")} for slots in map(str, EVAL_WIDTHS)}
    station.write(OUTPUT, result)
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
