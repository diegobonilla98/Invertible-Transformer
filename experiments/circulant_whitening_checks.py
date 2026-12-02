import json
from pathlib import Path

import numpy as np
import torch
from torch.func import jacrev

from src.architectures.circulant_whitening import CirculantWhitening


OUTPUT = Path(__file__).parent / "results" / "circulant_whitening_checks.json"


def reference(data, maximum_lag, floor):
    count, tokens, features = data.shape
    center = data.mean(axis=(0, 1))
    x = data - center
    rows = [np.einsum("bti,btj->ij", x[:, :tokens - lag], x[:, lag:]) / (count * tokens)
            for lag in range(maximum_lag + 1)]
    covariance = np.zeros((tokens, features, tokens, features))
    for t in range(tokens):
        covariance[t, :, t, :] += rows[0]
        for lag in range(1, maximum_lag + 1):
            weight = 1 - lag / (maximum_lag + 1)
            covariance[t, :, (t + lag) % tokens, :] += weight * rows[lag]
            covariance[t, :, (t - lag) % tokens, :] += weight * rows[lag].T
    values, vectors = np.linalg.eigh(covariance.reshape(tokens * features, tokens * features))
    values = np.maximum(values, floor * np.trace(rows[0]) / features)
    whitener = (vectors / np.sqrt(values)) @ vectors.T
    return center, whitener, -0.5 * np.log(values).sum()


@torch.no_grad()
def case(tokens, features, lag, generators):
    torch_random, np_random = generators
    train = np_random.normal(size=(64, tokens, features))
    train = train + 0.6 * np.roll(train, 1, axis=1)
    train[..., 0] += 0.4 * np.roll(train[..., -1], -1, axis=1)
    train += np.arange(features) / 5
    floor = 0.01
    model = CirculantWhitening(torch.from_numpy(train), lag=lag, floor=floor)
    x = torch.randn(tokens, features, dtype=torch.float64, generator=torch_random)
    y = torch.randn_like(x)
    z, ld = model(x)
    xp, il = model.inverse(z)
    yp, ld_y = model.inverse(y)
    yy, il_y = model(yp)
    center, dense, expected = reference(train, lag, floor)
    exact_output = torch.from_numpy((dense @ (x.numpy() - center).flatten()).reshape(tokens, features))
    jacobian = jacrev(lambda state: model(state)[0])(x).reshape(x.numel(), x.numel())
    errors = {"forward_inverse": float((xp - x).abs().max()), "inverse_forward": float((yy - y).abs().max()),
              "reference_error": float((z - exact_output).abs().max()), "logdet_error": float(abs(ld.item() - expected)),
              "jacobian_error": float((jacobian - torch.from_numpy(dense)).abs().max()),
              "autograd_logdet": float(abs(ld - torch.linalg.slogdet(jacobian).logabsdet)),
              "logdet_closure": max(float(abs(ld + il)), float(abs(ld_y + il_y)))}
    assert max(errors.values()) < 2e-12, errors
    model.to(dtype=torch.float32)
    typed_input = x.to(dtype=torch.float16)
    fp16_roundtrip = model.inverse(model(typed_input)[0])[0]
    error = float((fp16_roundtrip.float() - typed_input.float()).abs().max())
    assert error <= 0.005
    return {"tokens": tokens, "features": features, "lag": lag, **errors, "fp16_roundtrip": error}


def main():
    torch.manual_seed(2309)
    torch.set_num_threads(2)
    generators = torch.Generator().manual_seed(2311), np.random.default_rng(2317)
    rows = [case(n, d, lag, generators) for n, d, lag in ((1, 2, 0), (2, 1, 1), (7, 2, 3), (16, 3, 5), (17, 3, 16))]
    result = {"torch": torch.__version__, "numpy": np.__version__, "dense_audit": rows}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(max(row["reference_error"] for row in rows), max(row["logdet_error"] for row in rows))


if __name__ == "__main__":
    main()
