import hashlib
import json
from pathlib import Path

import torch
import src.candidates.stable_slot_transport as implementation

from src.candidates.stable_slot_transport import slot_weights


OUTPUT = Path(__file__).with_name("slot_oversampling.json")
SPACINGS = (8., 16.)
LENGTHS = (64, 128)
PARITY_LENGTHS = (63, 64, 127, 128)
SUBDIVISIONS = 64
EDGE_PADDING = 3
DTYPE = torch.float64


def grid(length, spacing, factor):
    coarse_sites = length + 2 * EDGE_PADDING
    lattice = torch.arange((coarse_sites - 1) * factor + 1, dtype=DTYPE)
    return spacing * (lattice / factor - (coarse_sites - 1) / 2)


def response(positions, centers):
    count = positions.numel()
    weights = slot_weights(positions.unsqueeze(0), centers).squeeze(0)
    coupling = 4 * (weights @ weights.T)
    eigenvalues = torch.linalg.eigvalsh(coupling)
    alternating = (1 - 2 * torch.arange(count, dtype=DTYPE).remainder(2)).unsqueeze(-1)
    first = coupling @ alternating
    final = 2 * first - coupling @ (coupling.T @ first)
    return {"minimum_gain": float(eigenvalues[0]), "maximum_gain": float(eigenvalues[-1]),
            "alternating_quarter_turn_rms": float(final.square().mean().sqrt())}


def main():
    torch.set_num_threads(1)
    scan = []
    parity = []
    for spacing in SPACINGS:
        for factor in (1, 2):
            for length in LENGTHS:
                centers = grid(length, spacing, factor)
                roles = (torch.arange(length, dtype=DTYPE) - (length - 1) / 2) * spacing
                cases = []
                for step in range(SUBDIVISIONS + 1):
                    fraction = step / SUBDIVISIONS
                    metrics = response(roles + fraction * spacing, centers)
                    cases.append({"offset": fraction, **metrics})
                scan.append({"spacing": spacing, "slot_factor": factor, "roles": length, "slots": centers.numel(),
                             "offsets": cases})
            for length in PARITY_LENGTHS:
                centers = grid(length, spacing, factor)
                physical = (torch.arange(length, dtype=DTYPE) - length // 2) * spacing
                parity.append({"spacing": spacing, "slot_factor": factor, "roles": length,
                               **response(physical, centers)})
    source_hash = hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest()
    result = {"source_sha256": source_hash, "torch": torch.__version__, "offset_steps": SUBDIVISIONS,
              "extra_coarse_sites_per_end": EDGE_PADDING, "offset_sweep": scan, "fixed_address_parity": parity}
    OUTPUT.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
