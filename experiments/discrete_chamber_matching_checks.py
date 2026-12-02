import json
import math
from pathlib import Path

import torch
from torch import nn

from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "discrete_chamber_matching_checks.json"


def softplus(x):
    return torch.logaddexp(x, x.new_zeros(()))


def inverse_softplus(x):
    return x + (-(-x).expm1()).log()


def chamber_chart(z, positive):
    first = torch.where(positive, softplus(z[..., 0]), -softplus(z[..., 0]))
    return torch.cat((first[..., None], z[..., 1:]), dim=-1)


def sign_bin_matching(positive):
    tokens = positive.shape[-1]
    indices = torch.arange(tokens, device=positive.device).expand_as(positive)
    negative = ~positive
    negative_count = negative.sum(dim=-1, keepdim=True)
    preceding = torch.where(positive, negative_count, 0)
    rank = torch.where(positive, positive.cumsum(dim=-1), negative.cumsum(dim=-1)) - 1
    slot = preceding + rank
    ordered = torch.empty_like(indices).scatter(-1, slot, indices)
    earlier = rank.remainder(2) == 0
    neighbor = slot + torch.where(earlier, 1, -1)
    last = torch.where(positive, tokens, negative_count)
    paired = (neighbor >= preceding) & (neighbor < last)
    partner = ordered.gather(-1, neighbor.clamp(0, tokens - 1))
    return torch.where(paired, partner, indices), earlier, paired


class ExperimentalChamberTransport(nn.Module):
    def __init__(self, features, inner=0.85, outer=4.0, deviation=0.45):
        super().__init__()
        self.inner = inner
        self.outer = outer
        self.deviation = deviation
        self.radius = math.sqrt(outer)
        self.chart_floor = math.log1p(math.exp(-self.radius))
        self.chart_ceiling = self.radius + self.chart_floor
        self.angle_weights = nn.Parameter(torch.full((features,), 0.25))

    def _chart(self, x):
        absolute = x[..., 0].abs()
        eligible = ((absolute > self.chart_floor) & (absolute < self.chart_ceiling)).all(dim=-1)
        eligible = eligible & (x[..., 1:].abs() < self.radius).all(dim=(-2, -1))
        safe = torch.where(eligible[..., None], absolute, math.log(2))
        first = inverse_softplus(safe)
        remaining = torch.where(eligible[..., None, None], x[..., 1:], 0)
        z = torch.cat((first[..., None], remaining), dim=-1)
        return z, eligible

    def _rotate(self, z, positive, direction):
        partner, earlier, paired = sign_bin_matching(positive)
        donor = z.gather(-2, partner[..., None].expand_as(z))
        energy = z.square().sum(dim=(-2, -1))
        ramp = ((self.outer - energy) / (self.outer - self.inner)).clamp(0, 1)
        collar = ramp.square() * (3 - 2 * ramp)
        weights = self.angle_weights.to(z).tanh() / math.sqrt(z.shape[-1])
        score = ((z.square() + donor.square()) * weights).sum(dim=-1)
        angle = direction * collar[..., None] * (math.pi / 2 + self.deviation * score.tanh())
        orientation = torch.where(earlier, 1, -1)
        rotated = angle.cos()[..., None] * z + (orientation * angle.sin())[..., None] * donor
        return rotated, paired, energy < self.outer

    def _transform(self, x, direction):
        positive = x[..., 0] > 0
        z, eligible = self._chart(x)
        rotated, paired, within = self._rotate(z, positive, direction)
        active = (eligible & within)[..., None] & paired
        y = torch.where(active[..., None], chamber_chart(rotated, positive), x)
        logdet = softplus(-z[..., 0]) - softplus(-rotated[..., 0])
        return y, torch.where(active, logdet, 0).sum(dim=-1)

    def forward(self, x):
        return self._transform(x, 1)

    def inverse(self, y):
        return self._transform(y, -1)


def matching_check():
    tensors = torch.rand(3, 5, 37) > 0.5
    predicted, earlier, paired = sign_bin_matching(tensors)
    expected = torch.arange(37).expand_as(predicted).clone()
    pair_members = torch.zeros_like(tensors)
    for batch_a in range(tensors.shape[0]):
        for batch_b in range(tensors.shape[1]):
            sequence = tensors[batch_a, batch_b].tolist()
            for label in (True, False):
                available = [i for i, current in enumerate(sequence) if current == label]
                for one, two in zip(available[::2], available[1::2]):
                    expected[batch_a, batch_b, one] = two
                    expected[batch_a, batch_b, two] = one
                    pair_members[batch_a, batch_b, one] = pair_members[batch_a, batch_b, two] = True
                    assert earlier[batch_a, batch_b, one] and not earlier[batch_a, batch_b, two]
    assert torch.equal(predicted, expected) and torch.equal(paired, pair_members)
    return {"sequences": tensors.shape[0] * tensors.shape[1], "tokens": tensors.shape[-1],
            "pair_members": int(paired.sum())}


def audits():
    result = {}
    fixtures = {"ordinary": (4, 3), "collar_transition": (5, 3), "one_feature": (4, 1), "one_token": (1, 3),
                "sign_zero": (4, 3), "inside_identity_collar": (4, 3), "outside_large": (4, 3),
                "energy_boundary": (4, 3)}
    for label, (tokens, features) in fixtures.items():
        model = ExperimentalChamberTransport(features).double()
        with torch.no_grad():
            model.angle_weights.normal_(std=0.7)
        pattern = torch.arange(tokens) % 4 < 2
        z = 0.10 * torch.randn(tokens, features, dtype=torch.float64)
        if label == "collar_transition":
            z[2, 1] = 1.15
        elif label == "energy_boundary":
            z.zero_()
            z[:, 1] = 1
        x = chamber_chart(z, pattern)
        if label == "sign_zero":
            x[0, 0] = 0
        elif label == "inside_identity_collar":
            x[-1, 0] = -model.chart_floor / 2
        elif label == "outside_large":
            x[-1, 2] = 1e200
        independently_sampled = chamber_chart(0.25 * torch.randn_like(z), ~pattern)
        evaluated = examine(model, x, independently_sampled)
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error", "inverse_logdet_error",
                "logdet_closure", "inverse_jacobian_product_error")
        row = {key: evaluated[key] for key in (*keys, "condition")}
        independent_j = jacobian(model.inverse, independently_sampled)
        row["independent_inverse_logdet_error"] = float((torch.linalg.slogdet(independent_j)[1]
                                                           - model.inverse(independently_sampled)[1]).abs().detach())
        assert max(row[key] for key in (*keys, "independent_inverse_logdet_error")) < 1e-11, (label, row)
        assert evaluated["forward_jacobian_sign"] == evaluated["inverse_jacobian_sign"] == 1
        if label == "collar_transition":
            row["forward_derivative"] = directional_check(model, x, 1)
            row["inverse_derivative"] = directional_check(model, independently_sampled, -1)
            assert max(max(row[key].values()) for key in ("forward_derivative", "inverse_derivative")) < 2e-6
        if label in ("one_token", "sign_zero", "inside_identity_collar", "outside_large", "energy_boundary"):
            assert torch.equal(model(x)[0], x)
            assert torch.equal(jacobian(model, x), torch.eye(x.numel(), dtype=x.dtype))
        result[label] = row
    return result


def full_rank_switch():
    features = 4
    model = ExperimentalChamberTransport(features).double()
    base = torch.zeros(4, features, dtype=torch.float64)
    records = []
    for label, pattern in (("adjacent", [True, True, False, False]), ("interleaved", [True, False, True, False])):
        signs = torch.tensor(pattern)
        partner, _, _ = sign_bin_matching(signs)
        x = chamber_chart(base, signs)
        ambient = jacobian(model, x).reshape(4, features, 4, features)
        receiver = ambient[0, :, partner[0], :]
        reference = torch.eye(features, dtype=x.dtype)
        error = float((receiver - reference).abs().max())
        assert error < 1e-12
        unused = 3 - int(partner[0])
        assert torch.count_nonzero(ambient[0, :, unused, :]) == 0
        altered = base.clone()
        altered[partner[0], 1] = 0.05
        actual = model(chamber_chart(altered, signs))[0][0, 1]
        assert (actual - 0.05).abs() < 1e-8
        records.append({"label": label, "partner": partner.tolist(), "receiver_zero_donor": int(partner[0]),
                        "minimum_cross_singular_value": float(torch.linalg.svdvals(receiver)[-1]),
                        "max_identity_block_error": error, "receiver_change": float(actual.detach())})
    return records


def gluing_check():
    model = ExperimentalChamberTransport(3).double()
    z = torch.tensor([[0.08, 0.03, 0.2], [0.2, 0.2, -0.1], [-0.1, 0.1, 0.02], [0.04, -0.2, 0.2]], dtype=torch.float64)
    pattern = torch.tensor([True, True, False, False])
    x = chamber_chart(z, pattern)
    records = []
    for first in (-model.chart_floor, -model.chart_floor / 2, 0.0, model.chart_floor / 2, model.chart_floor):
        trial = x.clone()
        trial[0, 0] = first
        actual, logdet = model(trial)
        identity = torch.eye(trial.numel(), dtype=x.dtype)
        error = float((jacobian(model, trial) - identity).abs().max())
        assert torch.equal(actual, trial) and logdet == 0 and error == 0
        partner, _, _ = sign_bin_matching(trial[:, 0] > 0)
        records.append({"crossing_coordinate": first, "partner": partner.tolist(), "identity_derivative_error": error})
    return records


def scaling_witnesses():
    observed = []
    for magn in (0.25, 1.0, 2.0, 4.0, 8.0, 12.0):
        z = torch.zeros(2, 2, dtype=torch.float64)
        z[0, 0] = -magn
        model = ExperimentalChamberTransport(2, inner=magn**2 + 0.1, outer=magn**2 + 0.5, deviation=0.0).double()
        x = chamber_chart(z, torch.ones(2, dtype=torch.bool))
        jf = jacobian(model, x)
        transfer = float(jf.reshape(2, 2, 2, 2)[1, 0, 0, 0].abs())
        logdet = float(model(x)[1].detach())
        expected = math.exp(magn)
        assert abs(transfer / expected - 1) < 1e-11 and abs(logdet - magn) < 1e-11
        observed.append({"latent_displacement": magn, "cross_derivative": transfer, "exp_latent_displacement": expected,
                         "ambient_condition": float(torch.linalg.cond(jf)), "ambient_logdet": logdet})
    return observed


def activation_sweep():
    outer = 4.0
    dimensions = 2
    trials = 2048
    tau = math.log1p(math.exp(-math.sqrt(outer)))
    gaussian_collar_mass = math.erf(tau / math.sqrt(2.0))
    data = []
    for tokens in (2, 4, 8, 16, 32, 64, 128):
        latent = torch.randn(trials, tokens, dimensions)
        latent_energy = latent.square().sum(dim=(-2, -1))
        ambient = torch.randn_like(latent)
        ambient_z = torch.cat((inverse_softplus(ambient[..., :1].abs()), ambient[..., 1:]), dim=-1)
        ambient_energy = ambient_z.square().sum(dim=(-2, -1))
        dof = tokens * dimensions
        exact = torch.special.gammainc(torch.tensor(dof / 2, dtype=torch.float64), torch.tensor(outer / 2, dtype=torch.float64))
        data.append({"tokens": tokens, "chart_gaussian_active_frequency": float((latent_energy < outer).float().mean()),
                     "chart_gaussian_exact_probability": float(exact),
                     "ambient_gaussian_active_frequency": float((ambient_energy < outer).float().mean()),
                     "ambient_gaussian_collar_upper_bound": (1 - gaussian_collar_mass)**tokens,
                     "chart_gaussian_linear_cutoff_frequency": float((latent_energy < 2 * dof).float().mean())})
    return {"outer_energy": outer, "trials": trials, "per_token_ambient_gaussian_collar_probability": gaussian_collar_mass,
            "records": data}


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    report = {"seed": 20261202, "torch": torch.__version__, "threads": torch.get_num_threads(), "matching": matching_check(),
              "ambient_audits": audits(), "full_rank_switch": full_rank_switch(), "sign_boundary_gluing": gluing_check(),
              "conditioning_scaling": scaling_witnesses(), "activation": activation_sweep()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"max_ambient_logdet_error": max(max(row["forward_logdet_error"], row["independent_inverse_logdet_error"])
                                                      for row in report["ambient_audits"].values()),
                      "full_rank_switch": report["full_rank_switch"], "long_activity": report["activation"]["records"][-1],
                      "last_conditioning_witness": report["conditioning_scaling"][-1]}, indent=2))


if __name__ == "__main__":
    main()
