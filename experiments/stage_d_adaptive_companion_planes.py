import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments import stage_d_anchor_capacity_fit as anchors
from experiments import stage_d_fused_companion_characters as source
from experiments import stage_d_sparse_banded_fit as study
from experiments.natural_companion_plane_probe import (
    CALIBRATION, DATA_SEED, NOISE_SEED, load_anchor, one_cross_matrix, recover_cross,
)
from experiments.stage_d_gram_lift import load_split
from experiments.stage_d_mnist import preprocess
from src.candidates.calibrated_terminal_character import companion_context, compact_relative_radius
from src.candidates.learned_companion_frame import LearnedFrameCharacterTransport
from src.evaluators.mixed_plane_recovery import plane_error


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = study.OUTPUT.parent / "stage_d_adaptive_companion_planes_v1"
PROTOCOL = ROOT / "research" / "adaptive_companion_planes_protocol.md"
ANCESTORS = {31903: 8123, 31907: 8147, 31919: 8161}
INITIALIZATION = OUTPUT / "initialization.json"
MODELS = ("anchor_full", "fixed_torus", "adaptive_sphere", "adaptive_torus",
          "spectral_torus", "permuted_torus", "independent_torus")
CANDIDATES = tuple(arm for arm in MODELS if arm not in ("anchor_full", "fixed_torus"))
COMPARISONS = (("adaptive_torus", "fixed_torus"), ("adaptive_torus", "adaptive_sphere"),
               ("spectral_torus", "adaptive_torus"), ("spectral_torus", "permuted_torus"),
               ("adaptive_torus", "independent_torus"), ("adaptive_torus", "anchor_full"),
               ("spectral_torus", "anchor_full"))
UPDATES = 800
SECONDS = 6.0
DEVICE = "cuda"
FRAMES = {}


def proper(frame):
    rotation = frame.copy()
    if np.linalg.det(rotation) < 0:
        rotation[:, 3] *= -1
    return rotation


@torch.no_grad()
def early_coordinates(model, images, mean, scale):
    last = model.layers[0]
    mixer = last.mixer
    anchor = mixer.fibre.fibre
    generator = torch.Generator(device=DEVICE).manual_seed(NOISE_SEED + 59)
    result = []
    for batch in images.split(192):
        state, _ = preprocess(batch, generator, mean, scale)
        prepared, _ = last.features(state)
        _, pairs = anchor._layout(mixer._chart(prepared))
        _, _, coordinates, gate, signature = anchor._chart(pairs)
        tables = anchor._tables(signature)
        change, _ = anchor.spline_builder(coordinates, tables, gate[..., None, None], 1, anchor.max_deviation, 1)
        companion = coordinates[..., 1:] + change[..., 1:, 0]
        _, radial_gate = compact_relative_radius(companion)
        donor = companion_context(signature, False)[..., 5:9]
        result.append(tuple(value.double().cpu().numpy() for value in (companion, donor, gate * radial_gate)))
    return tuple(np.concatenate(group, axis=0) for group in zip(*result, strict=True))


def initialize():
    if INITIALIZATION.exists():
        return json.loads(INITIALIZATION.read_bytes())
    train, _, split = load_split(DEVICE)
    selected = torch.randperm(len(train), generator=torch.Generator().manual_seed(DATA_SEED))[:CALIBRATION]
    state = train[selected.to(DEVICE)]
    source_rows = {}
    for seed, parent in ANCESTORS.items():
        model, mean, scale, checksum = load_anchor(parent)
        values, donors, gate = early_coordinates(model, state, mean, scale)
        scramble = np.random.default_rng(seed + 9151).permutation(len(values))
        bands = []
        for band in range(values.shape[1]):
            v, d, g = (tensor[:, band] for tensor in (values, donors, gate))
            frame, _, _, strength, eigen = recover_cross(one_cross_matrix(v, d, g))
            shuffled, _, _, scramble_strength, _ = recover_cross(one_cross_matrix(v, d[scramble], g))
            first = recover_cross(one_cross_matrix(v[:CALIBRATION // 2], d[:CALIBRATION // 2], g[:CALIBRATION // 2]))[0]
            last = recover_cross(one_cross_matrix(v[CALIBRATION // 2:], d[CALIBRATION // 2:], g[CALIBRATION // 2:]))[0]
            bands.append({"spectral": proper(frame).tolist(), "permuted": proper(shuffled).tolist(),
                          "split_degrees": plane_error(first, last), "matched_strength": float(strength[0]),
                          "permuted_strength": float(scramble_strength[0]), "eigenvalues": eigen.tolist()})
        source_rows[str(seed)] = {"parent_seed": parent, "checkpoint_sha256": checksum, "bands": bands}
    result = {"split_sha256": split, "selected_training_indices": selected.tolist(), "seeds": source_rows}
    study.write(INITIALIZATION, result)
    return result


def base_model(seed, backend):
    fit = FRAMES[str(seed)]
    path = source.OUTPUT / f"wall_time_anchor_full_{fit['parent_seed']}.pt"
    if hashlib.sha256(path.read_bytes()).hexdigest() != fit["checkpoint_sha256"]:
        raise ValueError(f"source checkpoint changed at {path}")
    model = source.build("anchor_full", backend)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    return model


def build(name, backend, source_seed=None):
    if source_seed is None:
        source_seed = torch.initial_seed()
        if source_seed not in ANCESTORS:
            source_seed = next(iter(ANCESTORS))
    model = base_model(source_seed, backend)
    if name == "anchor_full":
        return model
    conjugate = model.layers[0].mixer.fibre
    old = conjugate.fibre
    field = {"spectral_torus": "spectral", "permuted_torus": "permuted"}.get(name)
    initial = None if field is None else torch.tensor([row[field] for row in FRAMES[str(source_seed)]["bands"]],
                                                       dtype=torch.float64)
    replacement = LearnedFrameCharacterTransport(
        old.features, bands=old.bands, heads=old.heads, width=old.width, bins=old.bins, radial=old.radial,
        companion=old.companion, max_deviation=old.max_deviation, positional=old.positional,
        shift=old.shift, spline_builder=old.spline_builder, fused=backend == "fused",
        geometry="independent" if name == "independent_torus" else "mixed", order=2,
        placement="angular", angular_guard="sphere" if name == "adaptive_sphere" else "torus",
        initial_basis=initial, freeze_frame=name == "fixed_torus",
    )
    replacement.projection.load_state_dict(old.projection.state_dict())
    with torch.no_grad():
        replacement.base_table.copy_(old.base_table)
        rows = replacement.readout.weight.reshape(old.bands, -1, old.readout.in_features)
        rows[:, :replacement.scalar_channels].copy_(old.readout.weight.reshape(old.bands, -1, old.readout.in_features))
    conjugate.fibre = replacement
    return model


def readiness():
    result = anchors.readiness(build, CANDIDATES)
    records = []
    generator = torch.Generator(device=DEVICE).manual_seed(51951)
    state = torch.randn(4, 49, 16, device=DEVICE, generator=generator)
    with torch.no_grad():
        for seed in ANCESTORS:
            base = build("anchor_full", "fused", seed).cuda()(state)
            for name in MODELS[1:]:
                observed = build(name, "fused", seed).cuda()(state)
                state_delta, logdet_delta = (float((after - before).abs().max()) for before, after in zip(base, observed))
                assert max(state_delta, logdet_delta) < 3e-5
                records.append({"seed": seed, "arm": name, "state": state_delta, "logdet": logdet_delta})
    return {**result, "warm_start_continuity": records}


def main():
    torch.set_num_threads(3)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FRAMES.update(initialize()["seeds"])
    study.STEPS = UPDATES
    study.SECONDS = SECONDS
    study.SEEDS = tuple(ANCESTORS)
    study.run(OUTPUT, PROTOCOL, MODELS, build, readiness, COMPARISONS)


if __name__ == "__main__":
    main()
