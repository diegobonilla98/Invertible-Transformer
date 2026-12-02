import copy
import json
import math
from pathlib import Path

import torch

from experiments.localized_chamber_transport_checks import chart, differential, verify
from src.candidates.localized_chamber_transport import LocalizedChamberTransport
from src.evaluators.mathematics import directional_check


SEED = 64042
OUTPUT = Path(__file__).parent / "results" / "localized_chamber_global_context_checks.json"


def controlled_model():
    model = LocalizedChamberTransport(3, context_heads=2, context_width=2).double()
    projector = (
        (0, 2, 0.45), (1, 2, -0.3), (2, 3, 0.3), (4, 3, 0.4), (5, 3, -0.2),
        (6, 2, 0.35), (8, 3, 0.4), (10, 2, 0.30),
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for row, column, value in projector:
            model.project.weight[row, column] = math.atanh(value * math.sqrt(model.project.in_features))
        model.readout.weight[0, 0] = math.atanh(0.42 * math.sqrt(model.readout.in_features))
        model.readout.weight[0, 2] = math.atanh(-0.27 * math.sqrt(model.readout.in_features))
    return model


def remote_context():
    model = controlled_model()
    local = LocalizedChamberTransport(3).double()
    query_ablation = copy.deepcopy(model)
    with torch.no_grad():
        query_ablation.project.weight[:model.context_heads * model.context_width].zero_()
    latent = torch.zeros(8, 3, dtype=torch.float64)
    latent[1, 1], latent[2, 2] = 0.2, 0.34
    latent[3, 1], latent[4, 2] = 0.7, 0.30
    latent[5, 2], latent[6, 2] = 0.45, 0.75
    state = chart(latent, [1] * 8, model)
    full = differential(model, state).reshape(8, 3, 8, 3)
    local_jacobian = differential(local, state).reshape(8, 3, 8, 3)
    distant = [(1, 6), (6, 1)]
    remote = [
        {"receiver": i, "donor": j, "block_norm": float(torch.linalg.matrix_norm(full[i, :, j, :], 2)),
         "local_block_norm": float(torch.linalg.matrix_norm(local_jacobian[i, :, j, :], 2))}
        for i, j in distant
    ]
    assert all(row["block_norm"] > 1e-6 and row["local_block_norm"] == 0 for row in remote)
    unsupported = state.clone()
    unsupported[0, 1:] += 500
    with torch.no_grad():
        output, logdet = model(state)
        perturbed_output, perturbed_logdet = model(unsupported)
        query_output, query_logdet = query_ablation(state)
    assert torch.equal(output[1:], perturbed_output[1:]) and logdet == perturbed_logdet
    query_effect = float((output - query_output).abs().max())
    assert query_effect > 1e-8
    assert torch.equal(model.gate(output), model.gate(state))
    return {
        "noncausal_blocks": remote, "query_ablation_max_output_difference": query_effect,
        "query_ablation_logdet_difference": float((logdet - query_logdet).abs()), "losing_edge_feature_change": 500,
        "output_difference_outside_losing_vertex": float((output[1:] - perturbed_output[1:]).abs().max()),
        "checked_full_jacobians": verify(model, state, state + 0.0001),
    }


def global_guard_transition():
    model = LocalizedChamberTransport(4, context_heads=2, context_width=3, context_positional=True).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0, 0.65)
    latent = 0.2 * torch.randn(9, 4, dtype=torch.float64)
    state = chart(latent, [1, 1, 1, -1, -1, -1, -1, 1, 1], model)
    state[2, 0] = 0.8 * model.chart_floor
    assert 0 < model.gate(state)[0] < 1
    destination = state + 0.002 * torch.randn_like(state)
    errors = verify(model, state, destination)
    derivatives = {"forward": directional_check(model, state), "inverse": directional_check(model, destination, -1)}
    assert max(value for row in derivatives.values() for value in row.values()) < 2e-6
    flat = torch.stack((state, destination, state.roll(1, dims=0)))
    output, ld = model(flat)
    recovered, ild = model.inverse(output)
    torch.testing.assert_close(recovered, flat, rtol=2e-13, atol=2e-13)
    torch.testing.assert_close(ld, -ild, rtol=2e-13, atol=2e-13)
    return {"checked_full_jacobians": errors, "directional_derivatives": derivatives,
            "batched_roundtrip_error": float((recovered - flat).abs().max().detach())}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    payload = {"seed": SEED, "device": "cpu", "torch": str(torch.__version__),
               "controlled_context": remote_context(), "positional_guard_transition": global_guard_transition()}
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
