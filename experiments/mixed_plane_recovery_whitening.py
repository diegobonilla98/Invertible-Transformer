import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.mixed_harmonic_teacher_checks import draw
from experiments.mixed_plane_recovery_checks import FIT_COUNT, SEEDS, random_frame
from src.evaluators.mixed_harmonic_teacher import apply_teacher
from src.evaluators.mixed_plane_recovery import moment_features, recover_planes


OUTPUT = Path(__file__).parent / "results" / "mixed_plane_recovery_whitening.json"
CONDITION_NUMBERS = (1, 3, 10, 30)


def whiten(values):
    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / len(centered)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    square_root = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T
    inverse_square_root = (eigenvectors * np.sqrt(1 / eigenvalues)) @ eigenvectors.T
    return centered @ inverse_square_root, inverse_square_root, square_root


def pairwise_plane_error(candidate, reference):
    def projectors(basis):
        frames = [np.linalg.qr(part)[0] for part in np.split(basis, 2, axis=-1)]
        return [frame @ frame.T for frame in frames]

    measured = projectors(candidate)
    true = projectors(reference)
    errors = [max(np.linalg.norm(measured[i] - true[(i + permutation) % 2], ord=2) for i in range(2))
              for permutation in (0, 1)]
    return math.degrees(math.asin(min(min(errors), 1.0)))


def fit_frame(whitened, donor):
    weights = np.tanh(donor)
    return recover_planes(weights @ moment_features(whitened, "spherical") / len(whitened))[0]


def stress(seed):
    raw = apply_teacher(draw(FIT_COUNT, seed))[0].numpy()
    canonical = raw[:, 1:]
    donor = raw[:, 0]
    generator = np.random.default_rng(seed + 50000)
    left = random_frame(generator)
    right = random_frame(generator)
    ideal_whitened, _, canonical_root = whiten(canonical)
    canonical_recovered = canonical_root @ fit_frame(ideal_whitened, donor)
    rows = []
    for condition_number in CONDITION_NUMBERS:
        matrix = (left * np.geomspace(1, condition_number, 4)) @ right.T
        observed = canonical @ matrix.T
        coordinates, inverse, square_root = whiten(observed)
        rec = square_root @ fit_frame(coordinates, donor)
        pulled_back = np.linalg.solve(matrix, rec)
        orthogonal = inverse @ matrix @ canonical_root
        rows.append({"mixing_condition_number": condition_number,
                     "raw_subspace_error_degrees": pairwise_plane_error(rec, matrix),
                     "latent_subspace_error_degrees": pairwise_plane_error(pulled_back, np.eye(4)),
                     "latent_equivariance_disagreement_degrees": pairwise_plane_error(pulled_back, canonical_recovered),
                     "whitened_covariance_max_defect": float(np.max(np.abs(coordinates.T @ coordinates / len(raw) - np.eye(4)))),
                     "orthogonal_bridge_max_defect": float(np.max(np.abs(orthogonal.T @ orthogonal - np.eye(4))))})
    return {"seed": seed, "layout_seed": seed + 50000, "training_count": FIT_COUNT, "rows": rows}


def run():
    torch.set_num_threads(2)
    rows = [stress(seed) for seed in SEEDS[:6]]
    assert max(row["latent_equivariance_disagreement_degrees"] for trial in rows for row in trial["rows"]) < 1e-8
    data = {"device": "cpu", "dtype": "float64", "trials": rows}
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != data:
            raise AssertionError(f"mixed-plane whitening replay disagrees with {OUTPUT}")
        print("Mixed-plane whitening exactly matches the archive.", flush=True)
    else:
        OUTPUT.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
