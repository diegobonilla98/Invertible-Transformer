import json
import math
from pathlib import Path

import torch

from src.architectures.hybrid import Composition
from src.candidates.localized_chamber_transport import LocalizedChamberTransport
from src.evaluators.mathematics import examine


OUTPUT = Path(__file__).parent / "results" / "localized_multiscale_checks.json"
FEATURES = 3


def schedule(tokens, features=FEATURES):
    return Composition([
        LocalizedChamberTransport(features, inner=1, outer=4, plateau=1, phase=1, deviation=0,
                                  stride=2**i).double()
        for i in range(math.ceil(math.log2(tokens)))
    ])


def center(labels, model, features=FEATURES):
    x = torch.zeros(labels.shape[0], features, dtype=torch.float64)
    x[..., 0] = model.layers[0].chart_center * labels
    return x


def independent_path(labels, stride):
    tokens = len(labels)
    matching = list(range(tokens))
    for left in range(tokens - stride):
        right = left + stride
        if labels[left] != labels[right]:
            continue
        priority = (left // stride + 1) % 2
        if not priority:
            left_blocked = left >= stride and labels[left - stride] == labels[left]
            right_blocked = right + stride < tokens and labels[right + stride] == labels[right]
            if left_blocked or right_blocked:
                continue
        assert matching[left] == left and matching[right] == right
        matching[left], matching[right] = right, left
    return matching


def independent_permutation(labels, depth):
    routes = list(range(len(labels)))
    for i in range(depth):
        schedule_i = independent_path(labels, 2**i)
        routes = [routes[donor] for donor in schedule_i]
    return routes


def probe_receiver(model, x, receiver, expected):
    rows = []
    _, pullback = torch.func.vjp(lambda state: model(state)[0], x)
    for feature in range(x.shape[-1]):
        normal = torch.zeros_like(x)
        normal[receiver, feature] = 1
        rows.append(pullback(normal)[0])
    jacobian = torch.stack(rows).detach()
    donors = torch.linalg.vector_norm(jacobian, dim=(0, 2))
    found = int(donors.argmax())
    assert found == expected
    off_path = donors[torch.arange(x.shape[-2]) != found].max()
    singulars = torch.linalg.svdvals(jacobian[:, found, :])
    assert float(off_path) < 2e-14 and torch.allclose(singulars, torch.ones_like(singulars), atol=1e-14, rtol=0)
    return {"receiver": receiver, "donor": found, "max_off_path_norm": float(off_path),
            "minimum_singular_value": float(singulars.min())}


def main():
    torch.manual_seed(331706)
    torch.set_num_threads(2)
    results = []
    for tokens in (4, 8, 16, 64, 256):
        model = schedule(tokens)
        labels = torch.ones(tokens, dtype=torch.int64)
        path = independent_permutation(labels.tolist(), len(model.layers))
        assert path[0] == tokens - 1
        x = center(labels, model)
        result = probe_receiver(model, x, 0, path[0])
        changed = labels.clone()
        changed[-1] = -1
        alternate_path = independent_permutation(changed.tolist(), len(model.layers))
        assert alternate_path[0] != path[0]
        revised = center(changed, model)
        assert torch.equal(x[0], revised[0])
        second = probe_receiver(model, revised, 0, alternate_path[0])
        results.append({"tokens": tokens, "depth": len(model.layers), "all_same": result, "sign_switch": second})
    audits = []
    for tokens in (5, 9):
        model = schedule(tokens)
        x = center(torch.where(torch.rand(tokens) < 0.15, -1, 1), model) + 0.14 * torch.randn(tokens, FEATURES, dtype=torch.float64)
        independently_sampled = center(torch.where(torch.rand(tokens) < 0.30, -1, 1), model)
        independently_sampled += 0.17 * torch.randn(tokens, FEATURES, dtype=torch.float64)
        row = examine(model, x, independently_sampled)
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error",
                "inverse_logdet_error", "logdet_closure", "inverse_jacobian_product_error", "condition")
        observed = {key: row[key] for key in keys}
        assert max(observed[key] for key in keys if key != "condition") < 1e-11
        audits.append({"tokens": tokens, **observed})
    model = LocalizedChamberTransport(FEATURES, stride=7).double()
    state = torch.randn(4, FEATURES, dtype=torch.float64)
    assert torch.equal(model(state)[0], state) and torch.equal(model.inverse(state)[0], state)
    payload = {"receiver_derivative": results, "full_jacobian": audits}
    OUTPUT.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
