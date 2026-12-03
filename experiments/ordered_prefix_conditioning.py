import json
from pathlib import Path

import numpy as np


OUTPUT = Path(__file__).parent / "results" / "ordered_prefix_conditioning_v1.json"
LENGTHS = (4, 16, 64, 256, 1024, 4096, 32768)
POWER_STEPS = 300


def prefix(source):
    sizes = np.arange(1, len(source))
    return np.r_[0., np.cumsum(source[:-1]) / sizes]


def adjoint(receivers):
    sizes = np.arange(1, len(receivers))
    return np.r_[np.cumsum((receivers[1:] / sizes)[::-1])[::-1], 0.]


def estimate(length):
    source = 1 / np.sqrt(np.arange(1., length + 1))
    source /= np.linalg.norm(source)
    for _ in range(POWER_STEPS):
        direction = adjoint(prefix(source))
        source = direction / np.linalg.norm(direction)
    image = prefix(source)
    gain = np.linalg.norm(image)
    residual = np.linalg.norm(adjoint(image) - gain**2 * source)
    result = {
        "length": length,
        "uniform_prefix_gain_lower_bound": float(gain),
        "largest_singular_vector_residual": float(residual),
        "hardy_bound": 2.,
        "first_donor_only_gain": float(np.sqrt(length - 1)),
    }
    if length <= 256:
        rows = np.arange(length)[:, None]
        columns = np.arange(length)[None, :]
        dense = (columns < rows) / np.maximum(1, rows)
        reference = np.linalg.svd(dense, compute_uv=False)[0]
        result["dense_gain"] = float(reference)
        result["dense_disagreement"] = float(abs(reference - gain))
        if abs(reference - gain) > 1e-10:
            raise AssertionError("matrix-free and dense prefix norms disagree")
    if gain > 2.:
        raise AssertionError("finite prefix witness exceeds the analytic bound")
    return result


def main():
    rows = [estimate(length) for length in LENGTHS]
    with OUTPUT.open("w", encoding="utf-8", newline="\n") as file:
        json.dump({"power_steps": POWER_STEPS, "norm": "sequence Euclidean", "rows": rows}, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
