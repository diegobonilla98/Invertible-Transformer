import json
from pathlib import Path

import torch

from src.candidates.stable_slot_transport import slot_weights


OUTPUT = Path(__file__).with_name("slot_alignment.json")
SPACING = 8.0
LENGTHS = (16, 32, 64, 128, 256)
DTYPE = torch.float64


def main():
    torch.set_num_threads(1)
    rows = []
    for length in LENGTHS:
        indices = torch.arange(length, dtype=DTYPE)
        centers = SPACING * (indices - (length - 1) / 2)
        alternating = (1 - 2 * indices.remainder(2)).unsqueeze(-1)
        for offset in (0., .5):
            weights = slot_weights((centers + offset * SPACING).unsqueeze(0), centers).squeeze(0)
            route = 4 * weights @ weights.T
            first = route @ alternating
            final = 2 * first - route @ (route.T @ first)
            rows.append({"length": length, "offset_in_slots": offset,
                         "first_shear_alternating_rms_gain": float(first.square().mean().sqrt()),
                         "full_quarter_turn_alternating_rms_gain_at_origin": float(final.square().mean().sqrt()),
                         "center_window_max_gain": float(final[length//4:3*length//4].abs().max()),
                         "minimum_singular_first_shear": float(torch.linalg.svdvals(route)[-1])})
    OUTPUT.write_text(json.dumps({"spacing": SPACING, "rows": rows}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
