import hashlib
import json
from pathlib import Path

import numpy as np
import scipy.linalg
import torch
import src.candidates.addressed_matern as implementation

from src.candidates.addressed_matern import AddressedMatern, dense_generator, guarded_transport, ordered_transport


SOURCE_SHA256 = hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest()
OUTPUT = Path(__file__).with_name("matern_checks_" + SOURCE_SHA256[:12] + ".json")
DTYPE = torch.float64
SEED = 880121


def cut_checks(generator):
    n = 27
    q, k = (torch.randn((1, n), generator=generator, dtype=DTYPE) * 2 for _ in range(2))
    values = torch.randn((1, 2 * n, 3), generator=generator, dtype=DTYPE)
    ids = torch.cat((q, k), dim=-1).argsort().squeeze(0).numpy()
    distance = np.abs(q.numpy().T - k.numpy())
    affinity = (1 + distance) * np.exp(-distance)
    normed = affinity / np.sqrt((.001 + affinity.sum(1, keepdims=True)) * (.001 + affinity.sum(0, keepdims=True)))
    small = np.zeros_like(affinity)
    matrix = np.block([[small, normed], [-normed.T, small]])
    ident = np.eye(2 * n)
    output = []
    for c, d in ((.8, .2), (0., .9), (.7, 0.), (-.25, .25)):
        rational = scipy.linalg.solve(ident - d * matrix, ident + c * matrix)
        ratio = np.linalg.slogdet(ident + c * matrix)[1] - np.linalg.slogdet(ident - d * matrix)[1]
        result, ld = ordered_transport(q, k, values, c, d)
        error = float(np.abs(result.numpy()[0] - rational @ values.numpy()[0]).max())
        det_error = float(np.abs(ld.numpy()[0] - 3 * ratio))
        assert max(error, det_error) < 1e-12
        cuts = []
        for split in (10, 25, 30, 42):
            part = np.ix_(ids[:split], ids[split:])
            g_spectrum = scipy.linalg.svdvals(matrix[part])
            spectrum = scipy.linalg.svdvals(rational[part])
            rank = int((spectrum > 1e-12).sum())
            expected = int((g_spectrum > 1e-12).sum()) if c + d else 0
            assert rank == expected <= 4
            cuts.append({"prefix": split, "rank": rank, "fifth_singular": float(spectrum[4])})
        output.append({"numerator": c, "denominator": d, "state_error": error, "logdet_error": det_error,
                       "cuts": cuts})
    return output


def guard_checks(generator):
    n, p = 4, 3
    q, k = (torch.randn((1, n), generator=generator, dtype=DTYPE) for _ in range(2))
    small = torch.zeros((1, 2 * n, p), dtype=DTYPE)
    strength = torch.tensor(.7, dtype=DTYPE)
    radial = torch.tensor(.8, dtype=DTYPE)
    eye = torch.eye(2 * n, dtype=DTYPE)
    gen = dense_generator(q, k).squeeze(0)
    s = (1 + .8 * radial.tanh()).sqrt()
    direct = torch.linalg.solve(eye - strength * gen, eye + strength * gen)
    records = []
    generic = torch.randn(small.shape, generator=generator, dtype=DTYPE)
    for inverse in (False, True):
        state_jac, logdet_jac = torch.func.jacrev(lambda u: guarded_transport(q, k, u, strength, radial, inverse))(small)
        expected = direct.mT / s if inverse else s * direct
        expected_ld = (1 - 2 * inverse) * small.numel() * s.log()
        state, logdet = guarded_transport(q, k, small, strength, radial, inverse)
        error = float((state_jac.reshape(small.numel(), small.numel()) -
                       torch.kron(expected.contiguous(), torch.eye(p, dtype=DTYPE))).abs().max())
        assert max(error, float(logdet_jac.abs().max()), float(state.abs().max()), abs(float(logdet - expected_ld))) < 1e-13
        parameter_errors = []
        for state_input, gain in ((small, radial), (small, radial * 0), (generic, radial * 0)):
            grad_state, grad_ld = torch.func.jacrev(lambda t: guarded_transport(q, k, state_input, strength, t, inverse))(gain)
            delta = .8 * gain.tanh()
            delta_grad = .8 * (1 - gain.tanh().square())
            reciprocal = (1 + state_input.square().sum()).reciprocal()
            predicted_ld_grad = (1 - 2 * inverse) * delta_grad * (
                .5 * (small.numel() - 2) * reciprocal / (1 + delta * reciprocal) +
                reciprocal.square() / (1 + delta * reciprocal.square()))
            step = 1e-5
            plus = guarded_transport(q, k, state_input, strength, gain + step, inverse)[0]
            minus = guarded_transport(q, k, state_input, strength, gain - step, inverse)[0]
            state_error = float((grad_state - (plus - minus) / (2 * step)).abs().max())
            ld_error = abs(float(grad_ld - predicted_ld_grad))
            assert state_error < 2e-9 and ld_error < 2e-13
            parameter_errors.append({"zero_payload": bool((state_input == 0).all()), "radial_gain": float(gain),
                                     "state_gradient_error": state_error, "logdet_gradient": float(grad_ld),
                                     "logdet_gradient_error": ld_error})
        records.append({"inverse": inverse, "origin_jacobian_error": error, "abs_origin_logdet_gradient": float(logdet_jac.abs().max()),
                        "origin_logdet": float(logdet), "radial_gain_gradient": parameter_errors})
    samples = []
    for dtype, magnitude in ((torch.float32, 1e6), (torch.float32, 1e20), (torch.float32, 1e36),
                             (torch.float64, 1e140), (torch.float64, 1e300)):
        state = torch.full((1, 2*n, p), magnitude, dtype=dtype)
        moved, forward_ld = guarded_transport(q.to(dtype), k.to(dtype), state, strength.to(dtype), radial.to(dtype))
        restored, inverse_ld = guarded_transport(q.to(dtype), k.to(dtype), moved, strength.to(dtype), radial.to(dtype), True)
        finite = bool(restored.isfinite().all() and inverse_ld.isfinite().all())
        samples.append({"dtype": str(dtype), "magnitude": magnitude, "forward_finite": bool(moved.isfinite().all() and forward_ld.isfinite().all()),
                        "inverse_finite": finite, "relative_round_trip": float((restored-state).abs().max()/magnitude) if finite else None})
    return {"origin": records, "range_probes": samples}


def address_shear():
    model = AddressedMatern(4).double()
    shift, scale, drift = model.motion.tanh().detach()
    values = torch.zeros((1, 1, 2), dtype=DTYPE)
    chart = model.chart(values).tanh().detach()
    measurements = []
    for magnitude in (1., 100., 1e4, 1e6):
        second = torch.tensor(magnitude, dtype=DTYPE)
        target = torch.stack((-shift * second.tanh(), second)).view(1, 1, 2)
        model_input = torch.cat((target - chart, values), dim=-1)
        jacobian = torch.func.jacrev(lambda z: model(z)[0])(model_input).reshape(4, 4).detach()
        expected = float(scale * magnitude + drift)
        assert abs(float(jacobian[1, 0]) - expected) < 1e-9
        measurements.append({"address_magnitude": magnitude, "cross_derivative": expected,
                             "singular_max": float(torch.linalg.svdvals(jacobian)[0])})
    return measurements


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    record = {"seed": SEED, "source_sha256": SOURCE_SHA256, "sorted_cuts": cut_checks(generator), "guard": guard_checks(generator),
              "full_layer_address_shear": address_shear()}
    OUTPUT.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
