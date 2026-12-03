import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.adaptive_hyperedge_phase_checks import audited_case
from src.candidates.recoverable_metric_shear import RadialTaggedFactorReadout, RecoverableMetricShear


OUTPUT = Path(__file__).parent / "results" / "recoverable_metric_receiver_checks.json"
SEED = 67319


class LabeledPooledReadout(nn.Module):
    def __init__(self, feature_map, roles):
        super().__init__()
        self.feature_map = feature_map
        self.register_buffer("roles", torch.tensor(roles, dtype=torch.long))

    def forward(self, energies):
        query, key, values, receiver = self.feature_map.factors(energies)
        sender = key.index_select(-1, self.roles)
        decoder = query.index_select(-1, self.roles)
        labeled = sender.mT @ (values / values.shape[-2])
        return ((decoder @ labeled) * receiver).sum(dim=-1)


class ReceiverFixture:
    def __init__(self, width, envelope_damping=0):
        self.width = width
        self.count = width**2
        self.donor = torch.arange(self.count)
        self.receiver = self.count + 8 + 2 * torch.arange(self.count)
        self.groups = 3 * self.count + 17
        self.controller = RadialTaggedFactorReadout(width)
        self.shear = RecoverableMetricShear(self.controller, envelope_damping=envelope_damping)
        tags = torch.full((self.groups,), 0.25, dtype=torch.float64)
        tags[self.donor] = self.controller.donor_tags
        tags[self.receiver] = self.controller.receiver_tags
        self.energies = tags
        self.unit = torch.tensor(((1, 0), (2**-0.5, 2**-0.5)), dtype=tags.dtype)

    def state(self, payload):
        value = torch.full((*payload.shape[:-1], self.groups), 0.5, dtype=payload.dtype)
        value = value.index_copy(-1, self.donor, 0.5 + payload.atanh() / self.controller.payload_scale)
        tags = self.energies.expand_as(value)
        energy = torch.stack((tags, value), dim=-1)
        radius = (energy / (1 - energy)).sqrt()
        return ((radius.unsqueeze(-1)) * self.unit).flatten(-3, -2)

    def responses(self, state):
        theta = torch.atan2(state[..., 1], state[..., 0]).unflatten(-1, (-1, 2))
        plus, minus = theta.unbind(dim=-1)
        beta_difference = (plus - minus).roll(1, dims=-1)
        pair_sum = plus + minus
        return pair_sum + beta_difference, pair_sum - beta_difference

    def receiver_angles(self, states):
        raw = self.responses(states)[0].index_select(-1, self.receiver)
        return torch.atan2(raw.sin(), raw.cos())

    def analytic_message_map(self):
        identity = torch.eye(self.width, dtype=torch.float64)
        smoothing_squared = 0.25
        rho = self.controller.correlation / (1 + smoothing_squared)
        context = (torch.ones_like(identity) + rho * identity) / (self.groups + rho * self.width)
        return torch.kron(context, identity)

    def inverse_routing(self, message):
        zero = torch.zeros(self.count, dtype=torch.float64)
        delta, base, _ = self.shear._weight_and_shift(self.state(zero).unflatten(-2, (-1, 2)))
        d = delta[self.receiver]
        log_ratio = 0.5 * (base - base.roll(1, dims=-1))[self.receiver]
        centered = (message / d).atanh() - log_ratio
        return torch.linalg.solve(self.analytic_message_map(), (centered / self.shear.metric_gain).unsqueeze(-1)).squeeze(-1)


def forward_function(fixture, models, payload):
    result = fixture.state(payload)
    for model in models:
        result = model(result)[0]
    return fixture.receiver_angles(result)


def rank_defects(fixture):
    zero = torch.zeros(fixture.count, dtype=torch.float64)
    graph = (fixture.shear,)
    direct = torch.autograd.functional.jacobian(lambda v: forward_function(fixture, graph, v), zero, vectorize=True)
    delta, base, _ = fixture.shear._weight_and_shift(fixture.state(zero).unflatten(-2, (-1, 2)))
    kappa = (0.5 * (base - base.roll(1, dims=-1))).tanh()[fixture.receiver]
    derivative = ((1 - kappa.square()) * delta[fixture.receiver] * fixture.shear.metric_gain)
    expected = derivative[:, None] * fixture.analytic_message_map()
    mismatch = float((direct - expected).abs().max())
    assert mismatch < 1e-14
    labels = [tuple(range(i, min(fixture.width, i + 2))) for i in range(0, min(fixture.width, 4), 2)]
    pooled = tuple(RecoverableMetricShear(LabeledPooledReadout(fixture.controller, role),
                                        envelope_damping=fixture.shear.envelope_damping) for role in labels)
    ranks = []
    for count in range(1, len(pooled) + 1):
        selected = pooled[:count]
        jacobian = torch.autograd.functional.jacobian(lambda v: forward_function(fixture, selected, v), zero, vectorize=True)
        rank = int(torch.linalg.matrix_rank(jacobian, atol=1e-11))
        transcript = sum(map(len, labels[:count])) * fixture.width
        assert rank == transcript
        ranks.append({"layers": count, "labeled_transcript_width": transcript, "measured_rank": rank})
    singulars = torch.linalg.svdvals(direct)
    rank = int(torch.linalg.matrix_rank(direct, atol=1e-11))
    assert rank == fixture.count
    return {"factor_width": fixture.width, "physical_pairs": fixture.groups, "controlled_receivers": fixture.count,
            "factored_rank": rank, "smallest_singular": float(singulars[-1]),
            "largest_singular": float(singulars[0]), "analytic_derivative_max_error": mismatch, "pooled": ranks}


def controllability(envelope_damping=0):
    fixture = ReceiverFixture(5, envelope_damping)
    zero = torch.zeros(fixture.count, dtype=torch.float64)
    x = fixture.state(zero)
    origin = forward_function(fixture, (fixture.shear,), zero)
    shift, base, _ = fixture.shear._weight_and_shift(x.unflatten(-2, (-1, 2)))
    delta_min = shift[fixture.receiver].abs().min()
    kappa = (0.5 * (base - base.roll(1, dims=-1))).tanh()[fixture.receiver].abs().max()
    cap = 0.5 * (1 + kappa)
    sigma = torch.linalg.svdvals(fixture.analytic_message_map())[-1]
    safe = float(0.5 * min(delta_min * (cap - kappa), 0.3 * delta_min * fixture.shear.metric_gain * (1 - cap.square()) * sigma))
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    vectors = torch.randn(128, fixture.count, dtype=torch.float64, generator=generator)
    vectors = safe * vectors / vectors.norm(dim=-1, keepdim=True)
    target = origin + vectors
    payload = fixture.inverse_routing(target)
    assert payload.abs().max() < 0.3
    values = forward_function(fixture, (fixture.shear,), payload)
    routing_error = float((values - target).abs().max())
    permuted_state = fixture.state(payload).unflatten(-2, (-1, 2)).clone()
    permutation = torch.randperm(fixture.count, generator=generator)
    permuted_state[:, fixture.donor] = permuted_state[:, fixture.donor[permutation]]
    reordered = fixture.receiver_angles(fixture.shear(permuted_state.flatten(-3, -2))[0])
    permutation_error = float((reordered - values).abs().max())
    margin = float(safe * 2 / math.pi)
    assert max(routing_error, permutation_error) < 1e-13 and margin > 0
    return {"target_directions": len(target), "target_sphere_radius": safe, "pooled_uniform_chord_floor": margin,
            "maximum_payload": float(payload.abs().max()), "absolute_target_error": routing_error,
            "donor_permutation_error": permutation_error}


def matched_transcript():
    fixture = ReceiverFixture(4)
    values = torch.randn(5, fixture.count, dtype=torch.float64) * 0.12
    energies = fixture.state(values).unflatten(-2, (-1, 2)).square().sum(dim=-1)
    energies = energies / (1 + energies)
    query, key, value, receiver = fixture.controller.factors(energies)
    norm_q = query / (0.25 + query.square().sum(dim=-1, keepdim=True)).sqrt()
    norm_k = key / (0.25 + key.square().sum(dim=-1, keepdim=True)).sqrt()
    raw = norm_k.mT @ (value / value.shape[-2])
    key_summary = norm_k.mean(dim=-2, keepdim=True)
    value_summary = value.mean(dim=-2, keepdim=True)
    shared = (value_summary + fixture.controller.correlation * (norm_q @ raw))
    normalization = 1 + fixture.controller.correlation * (norm_q @ key_summary.mT)
    from_shared = ((shared / normalization) * receiver).sum(dim=-1)
    difference = float((from_shared - fixture.controller(energies)).abs().max())
    assert difference < 1e-13
    return {"width": fixture.width, "full_moment_transcript": fixture.width**2 + 2 * fixture.width,
            "absolute_receiver_message_error": difference}


def dense_composition(state, fixture):
    edges = state.numpy().reshape(fixture.groups, 2, 2)
    carrier = edges[..., 0] + 1j * edges[..., 1]
    radius = abs(carrier)
    theta = np.angle(carrier).flatten()
    sums = np.zeros((fixture.groups, 2 * fixture.groups))
    differences = np.zeros_like(sums)
    for j in range(fixture.groups):
        sums[j, 2 * j:2 * j + 2] = (1, 1)
        differences[j, 2 * j:2 * j + 2] = (1, -1)
    l = sums - np.roll(differences, 1, axis=0)
    base = 1 / (fixture.shear.floor**2 + np.mean(radius**2, axis=-1))
    mass = base + np.roll(base, 1)
    soft = base * radius.prod(axis=-1)
    amplitude = fixture.shear.center * mass / (math.sqrt(2) * (mass + fixture.shear.damping)) * soft * np.roll(soft, 1)
    pair_power = (radius**2).sum(axis=-1)
    amplitude = amplitude / np.sqrt(1 + fixture.shear.envelope_damping * (pair_power + np.roll(pair_power, 1)))
    descriptor = torch.from_numpy(radius**2 / (1 + radius**2))
    correction = fixture.controller(descriptor).numpy()
    weight = base * np.exp(2 * fixture.shear.metric_gain * correction)
    diagonal = ((l * np.repeat(weight, 2)) @ l.T).diagonal()
    weighted = np.repeat(weight, 2) * (l.T @ ((-2 * np.angle(1 + amplitude * np.exp(1j * (l @ theta)))) / diagonal))
    moved = theta + weighted
    inverse_fixed = 0.25 * l.T @ (-2 * np.angle(1 - amplitude * np.exp(1j * (l @ moved))))
    output = carrier.flatten() * np.exp(1j * (weighted + inverse_fixed))
    return torch.from_numpy(np.stack((output.real, output.imag), axis=-1))


def ambient_and_composition(envelope_damping=0):
    fixture = ReceiverFixture(2, envelope_damping)
    data = fixture.state(torch.tensor((0.2, -0.15, 0.25, 0.11), dtype=torch.float64))
    fresh = torch.randn_like(data)
    result = audited_case(fixture.shear, data, fresh)
    zeros = data.clone()
    zeros[2] = 0
    zero_case = audited_case(fixture.shear, zeros, fresh)
    expected = dense_composition(data, fixture)
    transported = fixture.shear(data)[0]
    error = float((transported - expected).abs().max())
    difference = fixture.responses(transported)[1] - fixture.responses(data)[1]
    untouched = float(2 * (0.5 * difference).sin().abs().max())
    assert max(error, untouched) < 1e-12
    return {"dense_two_layer_error": error, "preserved_l_phase_error": untouched,
            "ambient": result, "zero_plane_ambient": zero_case}


def run():
    if OUTPUT.exists():
        raise FileExistsError(f"existing receiver evidence at {OUTPUT}")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    report = {"device": "cpu", "seed": SEED, "rank_cases": [rank_defects(ReceiverFixture(width)) for width in (2, 3, 5, 7)],
              "routing": controllability(), "full_pool_control": matched_transcript(), "ambient": ambient_and_composition()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
