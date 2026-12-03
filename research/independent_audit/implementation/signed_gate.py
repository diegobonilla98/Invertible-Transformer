import json
import math
from pathlib import Path

import torch
from torch import nn

from src.candidates.coherent_phase_window import CoherentPhaseWindowTransport


OUTPUT = Path(__file__).with_name("signed_gate.json")
SEEDS = (191, 367, 701)
PAIR_COUNT = 4
UPDATES = 320
WIDTH = 7
COEFFICIENT = 3 * math.atanh(.5)


def mean_other(values):
    if values.shape[-1] == 1:
        return torch.zeros_like(values)
    return (values.sum(-1, keepdim=True) - values) / (values.shape[-1] - 1)


class SignedGate(CoherentPhaseWindowTransport):
    def __init__(self):
        super().__init__(width=WIDTH)
        self.strength = nn.Parameter(torch.tensor(0.))

    def _parameters_at(self, signature):
        original = super()._parameters_at(signature)
        component = signature[..., 0]
        mixed = self.strength * component * mean_other(component)
        return torch.cat((original[..., :1] + mixed[..., None], original[..., 1:]), -1)


def states_from_heading(headings, energies):
    mean = headings * (2 * energies[..., None]).sqrt()
    return (mean / math.sqrt(2)).repeat_interleave(2, dim=-2)


def angular_gain(heading):
    return (COEFFICIENT * heading[..., 0] * mean_other(heading[..., 0])).tanh()


def reference(states, inverse):
    mean = states.unflatten(-2, (PAIR_COUNT, 2)).sum(-2) / math.sqrt(2)
    energy = mean.square().sum(-1) / 2
    heading = mean / mean.norm(dim=-1, keepdim=True)
    gain = .75 * angular_gain(heading)
    origin = .02 + .05 * ((4 - .02) / 2)
    corrected = (energy + gain * origin) / (1 + gain) if inverse else energy + gain * (energy - origin)
    original = corrected if inverse else energy
    coord = 2 * (original - .02) / (4 - .02) - 1
    assert torch.all((coord > -.9) & (coord < -.1))
    return states_from_heading(heading, corrected)


def example_angles(size, rng):
    angles = 2 * torch.pi * torch.rand(size, PAIR_COUNT, generator=rng, dtype=torch.float64)
    return torch.stack((angles.cos(), angles.sin()), -1)


def corners():
    return torch.tensor([[[q, 0.], [b, 0.], [0., 1.], [0., -1.]] for q in (1., -1.) for b in (1., -1.)],
                        dtype=torch.float64)


def simulate(model, headings, inverse=False):
    energies = torch.full_like(headings[..., 0], .5)
    states = states_from_heading(headings, energies)
    output = model.inverse(states)[0] if inverse else model(states)[0]
    target = reference(states, inverse)
    return float((target - output).square().mean())


def fit(model, seed):
    rng = torch.Generator().manual_seed(seed + 8109)
    optimizer = torch.optim.Adam(model.parameters(), lr=.025)
    for _ in range(UPDATES):
        headings = example_angles(64, rng)
        gain = model._parameters_at(headings)[..., 0].tanh()
        loss = (gain - angular_gain(headings)).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


@torch.no_grad()
def measure(model, test):
    headings = corners()
    controls = model._parameters_at(headings)[:, 0, 0]
    target = torch.tensor([.5, -.5, -.5, .5], dtype=torch.float64)
    signs = torch.tensor([1, -1, -1, 1], dtype=torch.float64)
    actual = model(states_from_heading(headings, torch.full_like(headings[..., 0], .5)))[0]
    energy = actual.unflatten(-2, (4, 2)).sum(-2).square().sum(-1) / 4
    stroke = .75 * (.5 - .02 - .05 * (4 - .02) / 2)
    wire_error = ((energy[:, 0] - .5) / stroke - controls.tanh()).abs().max()
    assert wire_error < 2e-13
    return {"mixed_logit_difference": float(controls @ signs),
            "corner_gains": controls.tanh().tolist(), "corner_sup_error": float((controls.tanh() - target).abs().max()),
            "held_gain_mse": float((model._parameters_at(test)[..., 0].tanh() - angular_gain(test)).square().mean()),
            "held_forward_coordinate_mse": simulate(model, test),
            "held_independent_inverse_coordinate_mse": simulate(model, test, True),
            "corner_energy_gain_formula_error": float(wire_error)}


def ambient_checks(model):
    results = {}
    rng = torch.Generator().manual_seed(458851)
    for label in ("forward", "inverse"):
        action, undo = (model, model.inverse) if label == "forward" else (model.inverse, model)
        errors = []
        for scale in (.08, .5, 1.5):
            x = scale * torch.randn(8, 2, dtype=torch.float64, generator=rng)
            mapped, ld = action(x)
            recovered, ild = undo(mapped)
            differential = torch.autograd.functional.jacobian(lambda v: action(v)[0], x, vectorize=True)
            sign, exact = torch.linalg.slogdet(differential.reshape(16, 16))
            assert sign == 1
            errors.append([float((recovered - x).abs().max().detach()),
                           float((ld - exact).abs().detach()), float((ld + ild).abs().detach())])
        maxima = torch.tensor(errors, dtype=torch.float64).amax(0)
        assert maxima.max() < 1e-11
        results[label] = dict(zip(("roundtrip", "ambient_logdet", "logdet_closure"), maxima.tolist(), strict=True))
    return results


def main():
    torch.set_num_threads(2)
    test = example_angles(2048, torch.Generator().manual_seed(98531))
    result = {"seeds": {}, "updates": UPDATES, "batch": 64, "test_headings": len(test), "pairs": PAIR_COUNT,
              "teacher_coefficient": COEFFICIENT, "native_minimax_gain_lower_bound": .5}
    for seed in SEEDS:
        row = {}
        for arm, factory in (("native", lambda: CoherentPhaseWindowTransport(width=WIDTH)), ("gate", SignedGate)):
            torch.manual_seed(seed)
            model = factory().double()
            fit(model, seed)
            row[arm] = measure(model, test)
            if arm == "native":
                assert abs(row[arm]["mixed_logit_difference"]) < 1e-12 and row[arm]["corner_sup_error"] + 1e-14 >= .5
            else:
                row[arm]["learned_strength"] = float(model.strength.detach())
        result["seeds"][seed] = row
    oracle = SignedGate().double()
    with torch.no_grad():
        oracle.strength.fill_(COEFFICIENT)
    result["oracle"] = measure(oracle, test)
    result["oracle_off_teacher_support"] = ambient_checks(oracle)
    assert result["oracle"]["corner_sup_error"] < 1e-14
    assert max(result["oracle"][key] for key in ("held_forward_coordinate_mse", "held_independent_inverse_coordinate_mse")) < 1e-25
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
