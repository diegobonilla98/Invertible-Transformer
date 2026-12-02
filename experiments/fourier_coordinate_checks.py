import json
from pathlib import Path

import numpy as np
import torch
from torch.func import jacrev

from src.architectures.fourier_coordinate_transport import FourierCoordinateTransport, inverse_real_fourier_coordinates, real_fourier_coordinates
from src.baselines.coupling import AttentionSplineCoupling
from src.candidates.global_rms_radial import GlobalRMSRadialTransport
from src.candidates.overlap_cycle_phase import OverlapCyclePhase


OUTPUT = Path(__file__).parent / "results" / "fourier_coordinate_checks.json"


def reference_chart(tokens):
    positions = np.arange(tokens)
    basis = []
    for mode in range(1, (tokens + 1) // 2):
        angle = positions * (2 * np.pi * mode / tokens)
        basis.extend((np.sqrt(2 / tokens) * np.cos(angle), -np.sqrt(2 / tokens) * np.sin(angle)))
    basis.append(np.full(tokens, 1 / np.sqrt(tokens)))
    if tokens % 2 == 0:
        basis.append((-1.0)**positions / np.sqrt(tokens))
    return torch.from_numpy(np.stack(basis))


def real_chart(tokens, generator):
    x = torch.randn(4, tokens, 3, dtype=torch.float64, generator=generator)
    independent = torch.randn(4, tokens, 3, dtype=torch.float64, generator=generator)
    reference = reference_chart(tokens)
    forward = real_fourier_coordinates(x)
    inverse = inverse_real_fourier_coordinates(independent)
    errors = {"forward_reference": float((forward - reference @ x).abs().max()),
              "inverse_reference": float((inverse - reference.T @ independent).abs().max()),
              "forward_inverse": float((inverse_real_fourier_coordinates(forward) - x).abs().max()),
              "inverse_forward": float((real_fourier_coordinates(inverse) - independent).abs().max()),
              "relative_norm_error": float(abs(forward.norm() / x.norm() - 1))}
    assert max(errors.values()) < 4e-13, (tokens, errors)
    return {"tokens": tokens, **errors}


@torch.no_grad()
def nonlinear(mixer, tokens, generator, conjugate):
    if isinstance(mixer, GlobalRMSRadialTransport):
        mixer.base_table.normal_(0, 0.9, generator=generator)
        mixer.readout.weight.normal_(0, 0.3, generator=generator)
    elif isinstance(mixer, AttentionSplineCoupling):
        mixer.output.weight.normal_(0, 0.18, generator=generator)
    else:
        mixer.readout.weight.normal_(0, 0.6, generator=generator)
        mixer.readout.bias.fill_(0.4)
    model = FourierCoordinateTransport(mixer) if conjugate else mixer
    x = torch.randn(tokens, 2, dtype=torch.float64, generator=generator)
    y = torch.randn(tokens, 2, dtype=torch.float64, generator=generator)
    yx, ld = model(x)
    xx, il = model.inverse(yx)
    xy, opposite = model.inverse(y)
    yy, closing = model(xy)
    jac = jacrev(lambda state: model(state)[0])(x).reshape(x.numel(), x.numel())
    jac_inverse = jacrev(lambda state: model.inverse(state)[0])(yx).reshape(x.numel(), x.numel())
    expected = torch.linalg.slogdet(jac).logabsdet
    errors = {"forward_inverse": float((xx - x).abs().max()), "inverse_forward": float((yy - y).abs().max()),
              "logdet_error": float(abs(ld - expected)), "logdet_closure": max(float(abs(ld + il)), float(abs(opposite + closing))),
              "jacobian_chain": float((jac_inverse @ jac - torch.eye(x.numel())).abs().max())}
    assert max(errors.values()) < 3e-12, errors
    return {"mixer": type(mixer).__name__, "tokens": tokens, "conjugate": conjugate, **errors}


def main():
    torch.manual_seed(2293)
    torch.set_num_threads(2)
    generator = torch.Generator().manual_seed(2297)
    linear_rows = [real_chart(n, generator) for n in (1, 2, 3, 5, 16, 63, 128, 257)]
    wrapped = [lambda: GlobalRMSRadialTransport(2, width=3).double(),
               lambda: OverlapCyclePhase(width=3, geometry="banked").double(),
               lambda: AttentionSplineCoupling(2, width=4, positional=True).double()]
    nonlinear_rows = [nonlinear(factory(), n, generator, is_conjugate) for factory in wrapped
                      for n in (5, 8, 15) for is_conjugate in (False, True)]
    artifact = {"torch": torch.__version__, "numpy": np.__version__, "orthogonal_chart": linear_rows,
                "full_jacobians": nonlinear_rows}
    OUTPUT.write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(max(row["forward_reference"] for row in linear_rows), max(row["logdet_error"] for row in nonlinear_rows))


if __name__ == "__main__":
    main()
