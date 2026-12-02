import json
from pathlib import Path

import numpy as np

from experiments.stage_e_overlapping_phase_heads import CONFIG, OUTPUT as FIT_OUTPUT


OUTPUT = Path(__file__).parent / "results" / "overlapping_phase_diagnostics.json"


def oracle_moments(count, tokens, seed):
    rng = np.random.default_rng(seed)
    modes = rng.integers(0, 2, size=(count, 2))
    radius = rng.rayleigh(size=(count, tokens))
    for role in (0, 1):
        radius[:, role::2] *= np.asarray(CONFIG["scales"])[modes[:, role], None]
    energy = radius**2 / (1 + radius**2)
    grouped = np.stack((energy[:, ::2].mean(axis=-1), energy[:, 1::2].mean(axis=-1)), axis=-1)
    score = np.tanh(7 * (grouped - 0.42))
    mass = np.stack(((1 / radius[:, ::2]**2).sum(axis=-1), (1 / radius[:, 1::2]**2).sum(axis=-1)), axis=-1)
    guard = 1 / (1 + CONFIG["damping"] * (1 / radius + radius**2).mean(axis=-1))
    guard *= 2 / np.sqrt(mass.sum(axis=-1) * (1 / mass).sum(axis=-1))
    signed_center = np.asarray(CONFIG["strength"]) * guard[:, None] * score
    return signed_center.T @ np.sign(score) / count


def main():
    rows = json.loads(FIT_OUTPUT.read_text(encoding="utf-8"))["rows"]
    result = {}
    for size in (CONFIG["train_tokens"], *CONFIG["transfer_tokens"]):
        hold = [row for row in rows if row["model"] == "joint_hadamard"]
        expected = [oracle_moments(CONFIG["held_examples"], size, row["seed"] + 10009 + size) for row in hold]
        measured = [row["heldout"][str(size)]["sampled_signed_moment_matrix"] for row in hold]
        for row, matrix in zip(hold, expected):
            np.testing.assert_allclose(np.diag(matrix), row["heldout"][str(size)]["analytic_signed_moments"])
        result[str(size)] = {"oracle_mean_signed_moment_matrix": np.mean(expected, axis=0).tolist(),
                             "joint_model_mean_signed_moment_matrix": np.mean(measured, axis=0).tolist()}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
