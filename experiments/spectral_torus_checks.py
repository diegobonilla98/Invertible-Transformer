import json
import math
from pathlib import Path

import torch

from src.architectures.hybrid import MixedTorus
from src.architectures.spectral_torus import SpectralTorus, SpectralTransport
from src.evaluators.mathematics import directional_check, examine, jacobian, relative_error


def ortho_check(tokens, rank, dtype):
    states = torch.randn(tokens, 3, dtype=dtype)
    model = SpectralTransport(3, rank).to(dtype)
    basis = model._basis(states)
    ident = torch.eye(min(rank, tokens), dtype=dtype)
    error = float((basis.mT @ basis - ident).abs().max())
    assert error < (2e-6 if dtype == torch.float32 else 2e-14)
    expected_mean = torch.full((tokens,), 1 / math.sqrt(tokens), dtype=dtype)
    assert torch.equal(basis[:, 0], expected_mean)
    if tokens % 2 == 0 and basis.shape[-1] == tokens:
        expected = (1 - 2 * (torch.arange(tokens) % 2)).to(dtype) / math.sqrt(tokens)
        assert torch.equal(basis[:, -1], expected)
    return {"length": tokens, "rank": basis.shape[-1], "max_orthogonality_error": error}


def rank_one_equivalence(tokens):
    spectral = SpectralTorus(4, rank=1, width=3, kernel="linear", positional=True).double()
    mean = MixedTorus(4, width=3, kernel="linear", positional=True).double()
    mean.mixer.load_state_dict(spectral.mixer.state_dict())
    with torch.no_grad():
        mean.mean_log_scale.copy_(spectral.chart.log_scale[0])
        x = torch.randn(2, tokens, 4, dtype=torch.float64)
        y = torch.randn_like(x)
        s_x, s_ld = spectral(x)
        m_x, m_ld = mean(x)
        s_y, s_ild = spectral.inverse(y)
        m_y, m_ild = mean.inverse(y)
        result = {
            "forward_relative": relative_error(s_x, m_x),
            "inverse_relative": relative_error(s_y, m_y),
            "forward_logdet_error": float((s_ld - m_ld).abs().max()),
            "inverse_logdet_error": float((s_ild - m_ild).abs().max()),
        }
    assert max(result.values()) < 2e-14
    return result


def rank_check(rank, local_context):
    tokens, feat = 9, 2
    x = torch.randn(tokens, feat, dtype=torch.float64)
    model = SpectralTorus(feat, rank=rank, width=4, positional=False, heads=1).double()
    if local_context:
        with torch.no_grad():
            model.mixer.output.weight.zero_()
            model.mixer.output.bias.copy_(torch.tensor([0.6, 0.3]))
    precharted = model.chart(x)[0].detach()
    spectral = jacobian(model.chart, x)
    tangent = jacobian(model.mixer, precharted)
    conjugated = jacobian(model, x)
    projector = conjugated - tangent
    correction_rank = int(torch.linalg.matrix_rank(projector, atol=1e-10))
    assert correction_rank <= 2 * min(rank, tokens) * feat
    static_rank = int(torch.linalg.matrix_rank(spectral - torch.eye(x.numel(), dtype=x.dtype), atol=1e-10))
    assert static_rank == min(rank, tokens) * feat
    cross = conjugated.reshape(tokens, feat, tokens, feat)[0, :, -1, :]
    receiver = conjugated[:2 * feat, 2 * feat:]
    return {
        "nonlocal_charts_only": local_context,
        "linear_departure_rank": static_rank,
        "rank_of_jacobian_departure_from_premixed_torus": correction_rank,
        "upper_bound_on_departure_rank": min(x.numel(), 2 * rank * feat),
        "first_last_block_singular_values": torch.linalg.svdvals(cross).tolist(),
        "disjoint_multi_token_receiver_rank": int(torch.linalg.matrix_rank(receiver, atol=1e-10)),
    }


def repeated_precision():
    model = SpectralTorus(6, rank=6, width=4, positional=True)
    reports = {}
    with torch.no_grad():
        for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            working_dtype = torch.float64 if dtype == torch.float64 else torch.float32
            model = model.to(working_dtype)
            state = torch.randn(2, 31, 6, dtype=dtype)
            independent = torch.randn_like(state)
            observations = []
            for scale in (0.01, 1, 100):
                x, y = state * scale, independent * scale
                f, g = x, y
                total = torch.zeros(x.shape[:-2], dtype=working_dtype)
                for _ in range(12):
                    f, addition = model(f)
                    total += addition
                    g, _ = model.inverse(g)
                for _ in range(12):
                    f, addition = model.inverse(f)
                    total += addition
                    g, _ = model(g)
                observations.append({
                    "depth": 12,
                    "scale": scale,
                    "roundtrip_relative_error": relative_error(f.double(), x.double()),
                    "independent_roundtrip_relative_error": relative_error(g.double(), y.double()),
                    "logdet_closure_max": float(total.abs().max()),
                })
            reports[str(dtype)] = observations
    return reports


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    basis = {
        str(dtype): [ortho_check(n, k, dtype) for n, k in
                     ((1, 8), (2, 8), (3, 8), (6, 4), (6, 8), (9, 9), (31, 8), (32, 32), (257, 12), (4096, 12))]
        for dtype in (torch.float32, torch.float64)
    }
    cases = {}
    for tokens, feat, rank, kernel in ((1, 2, 4, "linear"), (3, 5, 6, "softmax"),
                                       (4, 2, 4, "linear"), (6, 4, 3, "softmax")):
        x, y = (torch.randn(tokens, feat, dtype=torch.float64) for _ in range(2))
        x[0, :2] = 0
        models = {
            "static": SpectralTransport(feat, rank),
            "conjugate": SpectralTorus(feat, rank=rank, width=3, kernel=kernel),
            "pre_mix": SpectralTorus(feat, rank=rank, width=3, kernel=kernel, conjugate=False),
        }
        cases[f"{tokens}x{feat}r{rank}"] = subcases = {}
        for name, model in models.items():
            model = model.double()
            result = examine(model, x, y)
            measurements = ("inverse_forward_relative", "forward_inverse_independent_relative",
                            "forward_logdet_error", "inverse_logdet_error", "logdet_closure",
                            "inverse_jacobian_product_error")
            assert max(result[key] for key in measurements) < 1e-10, result
            result["gradient_forward"] = directional_check(model, x)
            result["gradient_inverse"] = directional_check(model, y, -1)
            assert max(max(result[key].values()) for key in ("gradient_forward", "gradient_inverse")) < 2e-6
            if name == "conjugate":
                with torch.no_grad():
                    x_mixed = model.chart(x)[0].unflatten(-1, (-1, 2)) if feat % 2 == 0 else None
                    y_mixed = model.chart(model(x)[0])[0].unflatten(-1, (-1, 2)) if feat % 2 == 0 else None
                    if x_mixed is not None:
                        result["mixed_radii_relative"] = relative_error(
                            y_mixed.square().sum(-1), x_mixed.square().sum(-1)
                        )
                        assert result["mixed_radii_relative"] < 1e-12
            subcases[name] = result
    report = {
        "device": "cpu",
        "torch": torch.__version__,
        "seed": 20261202,
        "basis": basis,
        "cases": cases,
        "rank_one_equivalence": {n: rank_one_equivalence(n) for n in (1, 2, 7, 32)},
        "rank_bounds": {rank: [rank_check(rank, fixed) for fixed in (True, False)] for rank in (1, 2, 3)},
        "repeated_precision": repeated_precision(),
    }
    path = Path(__file__).parent / "results" / "spectral_torus_checks.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, "spectral chart checks passed")


if __name__ == "__main__":
    main()
