import json
import math
from pathlib import Path

import torch

from src.candidates.contextual_companion_frame import ContextualCompanionFrameTransport, ContextualMixedCompanionFrameTransport
from src.candidates.learned_companion_frame import LearnedFrameCharacterTransport
from src.evaluators.mathematics import jacobian, relative_error


SEED = 77186
OUTPUT = Path(__file__).parent / "results" / "contextual_companion_frame_checks.json"


def _fixture():
    anchor = torch.tensor([[1.1, -1.0, 0.9, 0.98], [0.86, 1.15, -0.75, 0.95]], dtype=torch.float64)
    partner = torch.tensor([[0.55, -0.25, 0.65, 0.37], [-0.48, 0.62, 0.21, 0.46]], dtype=torch.float64)
    rows = torch.stack((anchor - partner, anchor + partner), dim=-2).flatten(0, 1) / math.sqrt(2)
    return torch.cat((rows, torch.randn(1, 4, dtype=torch.float64)), dim=0)


def _activate(model):
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.72)
        model.base_table.normal_(0, 0.12)
    return model


def _chart_coefficients(model, x):
    _, pairs = model._layout(x)
    _, _, coords, gate, signature = model._chart(pairs)
    table, parameters = model._parameters_at(signature)
    return coords, gate, signature, table, parameters


def _full_audit(model, sample):
    y, ld = model(sample)
    recovered, inverse_ld = model.inverse(y)
    y_independent = sample + 0.2 * torch.randn_like(sample)
    reversed_, _ = model(model.inverse(y_independent)[0])
    jf = jacobian(model, sample)
    ji = jacobian(model.inverse, y.detach())
    sign, direct_ld = torch.linalg.slogdet(jf)
    inv_sign, direct_inv_ld = torch.linalg.slogdet(ji)
    parameter = model.readout.weight
    coordinate = model.band_width + model.scalar_channels
    probe = torch.randn_like(sample)

    def objective():
        moved, logdet = model(sample)
        return (moved * probe).sum() + 0.63 * logdet

    grad = torch.autograd.grad(objective(), parameter)[0]
    selection = grad.unflatten(0, (model.bands, model.readout_channels))[:, coordinate:, :]
    delta = torch.zeros_like(parameter)
    target = delta.unflatten(0, (model.bands, model.readout_channels))[:, coordinate:, :]
    target.copy_(torch.randn_like(target))
    delta /= delta.norm()
    epsilon = 2e-6
    with torch.no_grad():
        parameter.add_(epsilon * delta)
        plus = objective()
        parameter.add_(-2 * epsilon * delta)
        minus = objective()
        parameter.add_(epsilon * delta)
    reference = (plus - minus) / (2 * epsilon)
    errors = {
        "forward_relative_error": relative_error(recovered, sample),
        "independent_output_relative_error": relative_error(reversed_, y_independent),
        "forward_logdet_error": float((ld - direct_ld).abs().detach()),
        "inverse_logdet_error": float((inverse_ld - direct_inv_ld).abs().detach()),
        "logdet_closure": float((ld + inverse_ld).abs().detach()),
        "jacobian_composition_error": relative_error(ji @ jf, torch.eye(sample.numel(), dtype=sample.dtype)),
        "frame_readout_gradient_norm": float(selection.norm()),
        "frame_readout_vjp_error": float((reference - (grad * delta).sum()).abs()),
    }
    assert sign == inv_sign == 1
    assert max(value for name, value in errors.items() if name != "frame_readout_gradient_norm") < 3e-8
    assert errors["frame_readout_gradient_norm"] > 1e-8
    return errors


def _warm_start_parity(sample):
    settings = dict(features=4, bands=1, heads=1, width=3, geometry="mixed", order=1, fused=False)
    static = _activate(LearnedFrameCharacterTransport(
        **settings, placement="angular", angular_guard="torus", frame_init_scale=0.36
    ).double())
    contextual = ContextualCompanionFrameTransport(**settings, learn_core=True).double()
    source = static.state_dict()
    original_readout = source.pop("readout.weight")
    missing, unexpected = contextual.load_state_dict(source, strict=False)
    assert missing == ["readout.weight"] and not unexpected
    contextual.load_static_readout(original_readout)
    parity = []
    for direction in (1, -1):
        baseline = static(sample) if direction == 1 else static.inverse(sample)
        test = contextual(sample) if direction == 1 else contextual.inverse(sample)
        precision = [relative_error(first, second) for first, second in zip(test, baseline, strict=True)]
        assert max(precision) < 1e-12
        parity.append({"direction": direction, "state": precision[0], "logdet": precision[1]})
    return parity


def _frame_only_intervention(sample):
    model = ContextualCompanionFrameTransport(
        4, bands=1, heads=1, width=3, geometry="mixed", frame_cap=1.35, positional=False
    ).double()
    with torch.no_grad():
        model.projection.weight.zero_()
        model.projection.bias.zero_()
        model.readout.weight.zero_()
        model.projection.weight[2 * model.width, 0] = 2.0
        model.projection.bias[2 * model.width + 1] = 1.6
        model.readout.weight[model.scalar_channels, 1] = 2.0
        model.readout.weight[model.scalar_channels + model.band_width, 0] = 2.0
    donor = torch.tensor([-1.9, -0.2, 0.1, 0.5], dtype=sample.dtype)
    perturbation = torch.zeros_like(sample)
    perturbation[2:4] = donor / math.sqrt(2)
    remote = sample + 0.7 * perturbation
    original = _chart_coefficients(model, sample)
    modified = _chart_coefficients(model, remote)
    coords, gate, signature, table, parameters = original
    coords_remote, _, signature_remote, table_remote, parameters_remote = modified
    first = parameters[..., 0, :]
    second = parameters_remote[..., 0, :]
    fixed_center_error = float((first[..., :4] - second[..., :4]).abs().max().detach())
    recipient_signature_error = float((signature[..., 0, :] - signature_remote[..., 0, :]).abs().max())
    recipient_coordinate_error = float((coords[..., 0, :] - coords_remote[..., 0, :]).abs().max())
    rotation_first = model._contextual_basis(first[..., None, 4:])
    rotation_second = model._contextual_basis(second[..., None, 4:])
    y, ld = model(sample)
    y_remote, _ = model(remote)

    def response(state):
        return model(state)[0][:2]

    jf = torch.autograd.functional.jacobian(response, sample)
    donor_block_norm = float(jf[:, :, 2:4, :].norm())
    recipient_delta = float((y_remote[:2] - y[:2]).norm().detach())
    frame_delta = float((rotation_second - rotation_first).norm().detach())
    zero_tables = float(torch.maximum(table.abs().max(), table_remote.abs().max()).detach())
    recovered, reverse_ld = model.inverse(y)
    _, _, output_signature, _, output_parameters = _chart_coefficients(model, y)
    signature_error = float((output_signature - signature).abs().max().detach())
    recovered_parameters = float((parameters - output_parameters).abs().max().detach())
    assert max(fixed_center_error, recipient_coordinate_error, recipient_signature_error, zero_tables) < 1e-14
    assert donor_block_norm > 1e-5 and recipient_delta > 1e-5 and frame_delta > 1e-3
    assert max(signature_error, recovered_parameters) < 2e-14
    return {
        "recipient_input_coordinates_change": recipient_coordinate_error,
        "recipient_signature_change": recipient_signature_error,
        "recipient_center_change": fixed_center_error,
        "scalar_table_max": zero_tables,
        "frame_change_frobenius": frame_delta,
        "recipient_output_change_l2": recipient_delta,
        "nonlocal_output_jacobian_block_norm": donor_block_norm,
        "output_signature_recovery_error": signature_error,
        "output_parameter_recovery_error": recovered_parameters,
        "inverse_relative_error": relative_error(recovered, sample),
        "logdet_closure": float((ld + reverse_ld).abs().detach()),
    }


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    sample = _fixture()
    settings = dict(features=4, bands=1, heads=1, width=4, frame_cap=1.5)
    results = {
        "seed": SEED,
        "warm_start_parity": _warm_start_parity(sample),
        "frame_only_intervention": _frame_only_intervention(sample),
        "full_jacobians": {
            "mixed_character": _full_audit(_activate(ContextualCompanionFrameTransport(
                **settings, geometry="mixed", learn_core=True, frame_init_scale=0.21,
            ).double()), sample),
            "independent_character": _full_audit(_activate(ContextualCompanionFrameTransport(
                **settings, geometry="independent", order=2,
            ).double()), sample),
            "mixed_harmonic": _full_audit(_activate(ContextualMixedCompanionFrameTransport(
                **settings,
            ).double()), sample),
            "two_bands": _full_audit(_activate(ContextualCompanionFrameTransport(
                8, bands=2, heads=2, width=2, geometry="mixed",
            ).double()), torch.cat((sample, sample.flip(-1)), dim=-1)),
        },
    }
    with OUTPUT.open("x", encoding="utf-8") as file:
        file.write(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(OUTPUT, results["frame_only_intervention"])


if __name__ == "__main__":
    main()
