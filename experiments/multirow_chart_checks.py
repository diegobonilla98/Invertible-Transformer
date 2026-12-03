import json
import math
from pathlib import Path

import torch
from torch.func import functional_call, jacrev

from src.candidates.multirow_chart import MultirowFrameChart


DTYPE = torch.float64
OUTPUT = Path(__file__).parent / "results" / "multirow_chart_checks.json"


class ActiveDonorProbe(MultirowFrameChart):
    def __init__(self, rows):
        super().__init__(rows + 1, rows=rows)
        entries = [i * self.features + self.rows for i in range(rows)]
        entries.extend(i * self.features + j for i in range(rows) for j in range(i))
        self.register_buffer("slots", torch.tensor(entries))

    def _controls(self, signature):
        donor = signature[..., 1, :].index_select(-1, self.slots)
        return torch.stack((0.55 * donor, torch.zeros_like(donor)), dim=-2)


def frame(rows, features, scale):
    return scale * torch.eye(rows, features, dtype=DTYPE) / math.sqrt(rows)


def seeded_layer(rows, features, generator, **kwargs):
    layer = MultirowFrameChart(features, rows=rows, **kwargs).double()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.copy_(torch.randn(parameter.shape, dtype=DTYPE, generator=generator) * 0.65)
    return layer


def full_jacobian(layer, state, generator):
    independent = state + 0.025 * torch.randn(state.shape, dtype=state.dtype, generator=generator)
    moved, reported = layer(state)
    restored, reverse = layer.inverse(moved)
    latent, inverse_logdet = layer.inverse(independent)
    reencoded, independent_forward_logdet = layer(latent)
    jacobian = jacrev(lambda x: layer(x)[0])(state).reshape(state.numel(), state.numel())
    back = jacrev(lambda x: layer.inverse(x)[0])(moved).reshape_as(jacobian)
    inverse_jacobian = jacrev(lambda x: layer.inverse(x)[0])(independent).reshape_as(jacobian)
    sign, logdet = torch.linalg.slogdet(jacobian)
    inverse_sign, exact_inverse = torch.linalg.slogdet(inverse_jacobian)
    identity = torch.eye(state.numel(), dtype=DTYPE)
    errors = {
        "input_relative": float(((restored - state).abs() / (1 + state.abs())).max().detach()),
        "independent_output_relative": float(((reencoded - independent).abs() / (1 + independent.abs())).max().detach()),
        "forward_logdet": float((logdet - reported).abs().detach()),
        "independent_inverse_logdet": float((exact_inverse - inverse_logdet).abs().detach()),
        "inverse_jacobian_product": float((back @ jacobian - identity).abs().max().detach()),
        "logdet_closure": float(torch.maximum((reported + reverse).abs(),
                                              (inverse_logdet + independent_forward_logdet).abs()).detach()),
    }
    if sign != 1 or inverse_sign != 1 or max(errors.values()) > 6e-12:
        raise ValueError(f"full Jacobian check failed {errors}")
    return errors | {"condition": float(torch.linalg.cond(jacobian).detach())}


def capacity_checks(rows, generator):
    probe = ActiveDonorProbe(rows).double()
    features = probe.features
    receiver = frame(rows, features, 2.3)
    donor = frame(rows, features, 1.9)
    state = torch.cat((receiver, donor))
    packed = jacrev(lambda x: probe(x)[0])(state).reshape(state.numel(), state.numel())
    size = receiver.numel()
    cross = packed[:size, size:]
    singulars = torch.linalg.svdvals(cross)
    active = int((singulars > 1e-10).sum())
    assert active == probe.size
    jacobians = full_jacobian(probe, state, generator)
    random_direction = torch.zeros_like(state)
    random_direction[rows + 1, rows] = 1
    caps = []
    for radius in (2.3, 10.0, 1000.0, 1e6):
        case = torch.cat((frame(rows, features, radius), donor))
        response = torch.func.jvp(lambda x: probe(x)[0], (case,), (random_direction,))[1][:rows].norm()
        caps.append({"receiver_radius": radius, "guarded_context_derivative": float(response),
                     "undamped_context_derivative": float(response * math.hypot(radius, 1))})
    for entry in caps:
        assert entry["guarded_context_derivative"] < 1
    assert caps[-1]["undamped_context_derivative"] > 1e4
    return {"full_cross_group_rank": active, "minimum_nonzero_singular_value": float(singulars[active - 1]),
            "jacobians": jacobians, "tail_receiver": caps}


def tail_checks(rows):
    probe = ActiveDonorProbe(rows).double()
    features = probe.features
    local = frame(rows, features, 2.3)
    visible = []
    for scale in (10.0, 1e5, 1e100, 1e200):
        donor = frame(rows, features, scale)
        donor[0] = scale * torch.nn.functional.one_hot(torch.tensor(rows), features).double() / math.sqrt(rows)
        first = torch.cat((local, donor))
        second = torch.cat((local, -donor))
        y, determinant = probe(first)
        recovered, _ = probe.inverse(y)
        assert torch.isfinite(y).all() and torch.isfinite(determinant)
        visible.append({"donor_radius": scale,
                        "receiver_shift": float((y[:rows] - probe(second)[0][:rows]).norm()),
                        "relative_reconstruction": float(((recovered - first).abs() / (1 + first.abs())).max())})
    assert max(item["relative_reconstruction"] for item in visible) < 1e-12
    assert min(entry["receiver_shift"] for entry in visible) > 0.01
    collared = []
    for pivot in (1e-1, 1e-3, 1e-6, 1e-10):
        donor = torch.eye(rows, features, dtype=DTYPE)
        donor[-1] *= pivot
        donor[-1, 0] = 1
        state = torch.cat((local, donor))
        variation = torch.zeros_like(state)
        variation[-1, rows] = 1
        derivative = torch.func.jvp(lambda x: probe(x)[0], (state,), (variation,))[1][:rows].norm()
        collared.append({"last_row_pivot": pivot, "unguarded_frame_direction_derivative": 1 / pivot,
                         "guarded_receiver_derivative": float(derivative)})
    assert collared[-1]["guarded_receiver_derivative"] == 0
    return {"tail_donor": visible, "near_singular_donor": collared}


def parameter_checks(layer, reference):
    parameters = dict(layer.named_parameters())
    active = parameters["readout.bias"].detach()
    direction = torch.arange(1, active.numel() + 1, dtype=DTYPE).square().reciprocal()

    def objective(bias):
        moved, logdet = functional_call(layer, parameters | {"readout.bias": bias}, (reference,))
        return moved.square().sum() + logdet

    exact = torch.func.jvp(objective, (active,), (direction,))[1]
    h = 2e-6
    difference = (objective(active + h * direction) - objective(active - h * direction)) / (2 * h)
    error = float((exact - difference).abs().detach())
    assert error <= 1e-7
    return error


@torch.no_grad()
def occupancy_checks(rows, generator):
    results = {}
    for features in (rows, rows + 1, 2 * rows, 4 * rows):
        sample = torch.randn((4096, rows, features), dtype=DTYPE, generator=generator)
        common = torch.randn((len(sample), 1, features), dtype=DTYPE, generator=generator)
        model = MultirowFrameChart(features, rows=rows).double()
        states = {"independent": sample, "correlation_0p9": math.sqrt(.1) * sample + math.sqrt(.9) * common}
        metrics = {}
        for label, state in states.items():
            state = state / state.norm(dim=(-2, -1), keepdim=True) * math.sqrt(rows)
            maximum_radius = state.norm(dim=(-2, -1))
            assert (maximum_radius - math.sqrt(rows)).abs().max() < 1e-14
            _, _, _, shape, guard = model._extract(state)
            metrics[label] = {"nonzero_guard_fraction": float((guard > 1e-6).double().mean()),
                              "all_shape_coordinates_inside_fraction":
                                  float((shape.abs().lt(model.inner).all(dim=-1) & (guard > .99)).double().mean()),
                              "mean_guard": float(guard.mean())}
        results[str(features)] = metrics
    return results


@torch.no_grad()
def precision_checks(rows, generator):
    features = 2 * rows
    layers = [seeded_layer(rows, features, generator, positional=True, shift=i % rows) for i in range(8)]
    state = torch.randn((4, 8 * rows + 1, features), dtype=DTYPE, generator=generator)
    restore = lambda transformed, reference: float(
        ((transformed.double() - reference.double()).abs() / (1 + reference.double().abs())).max())
    results = {}
    for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
        if dtype == torch.float64:
            layers_at_precision = layers
        else:
            layers_at_precision = [MultirowFrameChart(features, rows=rows, positional=True, shift=i % rows).to(dtype)
                                   for i in range(len(layers))]
            for new, old in zip(layers_at_precision, layers, strict=True):
                new.load_state_dict(old.state_dict())
        cases = {}
        for amplitude in (1e-3, 1, 1e3):
            reference = (state * amplitude).to(dtype)
            transformed = reference
            logdet = torch.zeros(len(reference), dtype=DTYPE)
            for layer in layers_at_precision:
                transformed, correction = layer(transformed)
                logdet += correction
            for layer in reversed(layers_at_precision):
                transformed, correction = layer.inverse(transformed)
                logdet += correction
            assert torch.isfinite(transformed).all() and torch.isfinite(logdet).all()
            cases[str(amplitude)] = {"eight_layer_scaled_relative": restore(transformed, reference),
                                     "eight_layer_logdet_closure": float(logdet.abs().max())}
        results[str(dtype)] = cases
    return results


def main():
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(79743)
    results = {}
    for rows in (3, 4):
        features = rows + 1
        block = frame(rows, features, 1.13)
        tapered = block.clone()
        tapered[0] *= math.exp(0.9)
        degenerate = block.clone()
        degenerate[-1] = degenerate[0]
        partial = block * 0.4
        checkpoints = {
            "orthogonal_radial_transition": torch.cat((block, frame(rows, features, 2))),
            "shape_ramp_and_tiny_radius": torch.cat((tapered, partial)),
            "rank_loss_and_ragged": torch.cat((block, degenerate, torch.ones_like(block[:1]))),
            "small_radius_and_active": torch.cat((block * 1e-200, partial, block)),
        }
        layer = seeded_layer(rows, features, generator, positional=True)
        checks = {name: full_jacobian(layer, x, generator) for name, x in checkpoints.items()}
        shifted_layer = seeded_layer(rows, rows, generator, shift=1)
        square = torch.cat((frame(rows, rows, 2.1), frame(rows, rows, 2.4), torch.ones((1, rows), dtype=DTYPE)))
        checks["square_shifted"] = full_jacobian(shifted_layer, square.roll(1, dims=0), generator)
        results[str(rows)] = {
            "input_fixtures": checks,
            "parameter_directional_difference": parameter_checks(layer, checkpoints["orthogonal_radial_transition"]),
            "capacity": capacity_checks(rows, generator),
            "extreme_inputs": tail_checks(rows),
            "shape_guard_occupancy": occupancy_checks(rows, generator),
            "reduced_precision": precision_checks(rows, generator),
        }
    OUTPUT.write_text(json.dumps(results, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
