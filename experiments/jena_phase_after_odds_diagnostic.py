import json
from pathlib import Path

import torch

from experiments import stage_e_jena_odds_transformer as temporal
from experiments.jena_wind_dependency_decomposition import load_development
from src.architectures.fourier_coordinate_transport import real_fourier_coordinates


OUTPUT = Path(__file__).parent / "results" / "jena_phase_after_odds_diagnostic.json"
SOFTENING = 0.15
DAMPING = 0.1
CAP = 0.9
LAYOUTS = ("adjacent", "adjacent_offset", "banked", "random_matching")
CHARTS = ("temporal", "packed_fourier")


def pair_data(state, layout):
    n = state.shape[-2]
    indices = torch.arange(n)
    if layout == "banked":
        order = indices.reshape(2, n // 2).T.reshape(-1)
    elif layout == "random_matching":
        order = torch.randperm(n, generator=torch.Generator().manual_seed(24973))
    elif layout == "adjacent_offset":
        order = indices.roll(1)
    else:
        order = indices
    paired = state.index_select(-2, order).unflatten(-2, (n // 2, 2))
    power = paired.square().sum(dim=-1)
    safe = torch.where(power > 0, power, 1).sqrt()
    normalized = paired / safe[..., None]
    real, imaginary = normalized.unbind(-1)
    a, b = torch.complex(real, imaginary).unbind(-1)
    character = torch.stack((a * b.conj(), a * b), dim=-1)
    total = power.sum(dim=-1)
    relative = power.amin(dim=-1) / torch.where(total > 0, total, 1)
    guard = (power / (power + SOFTENING**2)).prod(dim=-1).sqrt() / (1 + DAMPING * total).sqrt()
    return character, guard, torch.stack((total, relative), dim=-1)


def bin_codes(descriptor, thresholds):
    total = torch.bucketize(descriptor[..., 0].contiguous(), thresholds[0])
    relative = torch.bucketize(descriptor[..., 1].contiguous(), thresholds[1])
    return (3 * total + relative).long()


def fit_moment(data, layout):
    characters, guard, descriptor = pair_data(data, layout)
    quantiles = torch.tensor([1 / 3, 2 / 3], dtype=descriptor.dtype)
    thresholds = torch.quantile(descriptor.flatten(0, -2), quantiles, dim=0).T.contiguous()
    codes = bin_codes(descriptor, thresholds)
    total = characters.new_zeros(9, 2)
    total.index_add_(0, codes.flatten(), (characters * guard[..., None]).flatten(0, -2))
    norm = guard.new_zeros(9)
    norm.index_add_(0, codes.flatten(), guard.square().flatten())
    center = total / norm[:, None].clamp_min(1e-10)
    center = center * (CAP / center.abs().clamp_min(CAP))
    return thresholds, center


def evaluate(data, layout, parameters):
    character, guard, descriptor = pair_data(data, layout)
    cuts, center = parameters
    amplitude = center[bin_codes(descriptor, cuts)] * guard[..., None]
    power = amplitude.abs().square()
    ld = torch.log1p(-power) - torch.log1p(power - 2 * (amplitude.conj() * character).real)
    by_character = ld.sum(dim=-2) / (data.shape[-2] * data.shape[-1])
    return {"difference_gain": float(by_character[:, 0].mean()), "sum_gain": float(by_character[:, 1].mean()),
            "joint_gain": float(by_character.sum(dim=-1).mean()), "per_window_gain": by_character.sum(dim=-1).tolist(),
            "center_magnitudes": center.abs().tolist()}


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    temporal.DEVICE = "cpu"
    windows = load_development()
    training, validation, _, _, odds, baseline, _ = temporal.prepare_data(windows)
    training = odds(training[:len(windows["train"][0])])[0].double()
    validation = odds(validation)[0].double()
    rows = {}
    for chart in CHARTS:
        train = real_fourier_coordinates(training) if chart == "packed_fourier" else training
        held = real_fourier_coordinates(validation) if chart == "packed_fourier" else validation
        rows[chart] = {layout: evaluate(held, layout, fit_moment(train, layout)) for layout in LAYOUTS}
    results = {"dataset": "Jena 2014 development only", "baseline_nll": baseline["mixture_with_odds_mean"],
               "normalization": "The two integer characters are jointly Haar per disjoint pair before the product of two wrapped factors.",
               "rows": rows}
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print({chart: {key: value["joint_gain"] for key, value in records.items()} for chart, records in rows.items()})


if __name__ == "__main__":
    main()
