import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments import noaa_ndbc_data as data
from experiments import stage_e_noaa_wind as wind
from src.candidates.monomial_fibre import MonomialFibreTransport


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION = ROOT / "experiments" / "results" / "stage_e_monomial_noaa_v1" / "calibration.pt"
OUTPUT = Path(__file__).parent / "results" / "noaa_monomial_coherence_diagnostic.json"
SPLIT = {"train": (2012, 2020)}
PHYSICAL_SCALE_M_S = 8.0
DETAIL_SCALE_M_S = 1.0
COHERENT_THRESHOLD = .01
GAINS = (.85, 1.15)
PERCENTILES = np.array([.01, .05, .25, .50, .75, .90, .95, .99])
COHERENCE_LIMITS = (.001, .01, .025, .10, .25)


def numbers(vector):
    return {f"p{int(round(level * 100)):02d}": float(value) for level, value in zip(PERCENTILES, np.quantile(vector, PERCENTILES))}


def pairs(values, layout):
    if layout == "even":
        return values[:, 0::2], values[:, 1::2]
    if layout == "odd_contiguous":
        return values[:, 1:-1:2], values[:, 2::2]
    if layout == "odd_circular_seam":
        return values[:, -1:], values[:, :1]
    raise ValueError(f"unknown layout {layout}")


def pair_quantities(first, second):
    mean = (first + second) / math.sqrt(2)
    detail = (first - second) / math.sqrt(2)
    mean_norm = np.linalg.norm(mean, axis=-1)
    detail_norm = np.linalg.norm(detail, axis=-1)
    a = np.linalg.norm(first, axis=-1)
    b = np.linalg.norm(second, axis=-1)
    total = a*a + b*b
    share = np.divide(detail_norm**2, total, out=np.zeros_like(total), where=total > 0)
    return a, b, mean_norm, detail_norm, share


def profile_state(values, layout, stations, physical=False):
    first, second = pairs(values, layout)
    a, b, mean, detail, eta = pair_quantities(first, second)
    squared = a*a + b*b
    nonzero = squared > 0
    h = 1 + detail**2 / ((DETAIL_SCALE_M_S / PHYSICAL_SCALE_M_S)**2 + detail**2)
    q_magnitude = a*a*b
    by_station = {}
    for site in data.STATIONS:
        mask = stations == site
        subset = eta[mask][nonzero[mask]]
        by_station[site] = {"pairs": int(subset.size), "median_detail_energy_fraction": float(np.median(subset)),
                            "fraction_detail_energy_at_most_one_percent": float(np.mean(subset <= COHERENT_THRESHOLD))}
    report = {"pairs": int(a.size), "zero_pairs": int(np.count_nonzero(~nonzero)),
              "exact_nonzero_diagonal_pairs": int(np.count_nonzero((first == second).all(axis=-1) & nonzero)),
              "fraction_detail_energy_thresholds": {str(x): float(np.mean(eta[nonzero] <= x)) for x in COHERENCE_LIMITS},
              "detail_energy_fraction": numbers(eta[nonzero]), "mean_norm": numbers(mean), "detail_norm": numbers(detail),
              "raw_monomial_modulus": numbers(q_magnitude), "raw_monomial_modulus_reverse_roles": numbers(b*b*a),
              "mean_radius_times_soft_detail": numbers(mean * h), "mean_detail_monomial_modulus": numbers(mean*mean*detail),
              "by_station": by_station}
    if physical:
        report["norm_scale_m_s"] = PHYSICAL_SCALE_M_S
        report["physical_mean_plane_norm_m_s"] = numbers(mean * PHYSICAL_SCALE_M_S)
        report["physical_detail_plane_norm_m_s"] = numbers(detail * PHYSICAL_SCALE_M_S)
    with torch.no_grad():
        _, energy, product_gate, gate, _ = MonomialFibreTransport()._guard(torch.from_numpy(first), torch.from_numpy(second))
        radial = (energy > .04) & (energy < 8) & (product_gate > 0)
        report["legacy_guard_positive_fraction"] = float((gate > 0).double().mean())
        report["legacy_radial_active_fraction"] = float(radial.double().mean())
        report["legacy_guard_mean"] = float(gate.mean())
    return report


def nearest_scale(a, b, gain):
    lower = np.full(a.shape, min(gain, gain**-.5))
    upper = np.full(a.shape, max(gain, gain**-.5))
    for _ in range(60):
        middle = (lower + upper) / 2
        gradient = a*a * (middle - gain) - 2 * b*b * (middle**-2 - gain) * middle**-3
        higher = gradient < 0
        lower = np.where(higher, middle, lower)
        upper = np.where(higher, upper, middle)
    return (lower + upper) / 2


def controlled_scale(values, layout):
    first, second = pairs(values, layout)
    a, b, _, _, eta = pair_quantities(first, second)
    selected = (eta <= COHERENT_THRESHOLD) & (a > 0) & (b > 0)
    a, b, eta = a[selected], b[selected], eta[selected]
    outcome = {}
    for gain in GAINS:
        monomial_scale = nearest_scale(a, b, gain)
        raw_error = np.hypot(a * (monomial_scale - gain), b * (monomial_scale**-2 - gain))
        requested = abs(gain - 1) * np.hypot(a, b)
        diagonal_s = nearest_scale(np.ones(1), np.ones(1), gain)[0]
        diagonal = math.hypot(diagonal_s - gain, diagonal_s**-2 - gain) / (abs(gain - 1) * math.sqrt(2))
        tilted_detail = abs(gain**-.5 - gain) * np.sqrt(eta) / abs(gain - 1)
        monomial_detail = abs(gain**-2 - gain) * np.sqrt(eta) / abs(gain - 1)
        phase_only_signature_action = abs(1 - gain) * np.sqrt(eta) / abs(gain - 1)
        outcome[str(gain)] = {"exact_diagonal_relative_distance": diagonal,
                              "best_raw_monomial_relative_distance": numbers(raw_error / requested),
                              "mean_energy_detail_product_relative_distance": numbers(tilted_detail),
                              "mean_detail_monomial_relative_distance": numbers(monomial_detail),
                              "signed_mean_phase_scale_mean_only_relative_distance": numbers(phase_only_signature_action)}
    return {"coherent_nonzero_pairs": int(a.size), "gains": outcome}


def simulation():
    cases = []
    for scale, angle in ((1.0, .10), (1.0, .30), (1.05, 0.), (1.15, 0.), (1.08, .20)):
        first = scale * np.exp(1j * angle)
        second = scale**-2 * np.exp(2j * angle)
        measured = abs(first - second)**2 / (2 * (abs(first)**2 + abs(second)**2))
        predicted = .5 * (1 - math.cos(angle) / math.cosh(3 * math.log(scale)))
        assert abs(measured - predicted) < 1e-14
        cases.append({"source_scale": scale, "source_angle_radians": angle,
                      "induced_detail_energy_fraction": measured, "defect_formula_difference": abs(measured - predicted)})
    return cases


def run():
    torch.set_num_threads(2)
    if not CALIBRATION.is_file():
        raise FileNotFoundError(CALIBRATION)
    cohorts, audit = data._load_cohorts(data.CACHE, SPLIT, data._read_archive)
    receipt = json.loads(data.AUDIT.read_text(encoding="utf-8"))
    assert len(audit["files"]) == 24
    assert all(meta["sha256"] == receipt["files"][file]["sha256"] for file, meta in audit["files"].items())
    raw_windows = cohorts["train"]["windows"].double()
    stations = cohorts["train"]["stations"]
    archived = torch.load(CALIBRATION, map_location="cpu", weights_only=True)
    chart, _, prefix = wind.restore_calibration(archived)
    noisy = wind.jitter(raw_windows, wind.TRAIN_JITTER[0]).double()
    with torch.no_grad():
        spectral = chart.initial.forward(noisy)
        standardized, _ = chart.position(spectral)
        residual, _ = chart.lag(standardized)
        calibrated, _ = prefix(residual)
    states = {"raw_8m_s": raw_windows.numpy() / PHYSICAL_SCALE_M_S, "jittered_8m_s": noisy.numpy() / PHYSICAL_SCALE_M_S,
              "spectral": spectral.numpy(), "position_whitened": standardized.numpy(), "lag_whitened": residual.numpy(),
              "full_calibrated": calibrated.numpy()}
    records = {name: {layout: profile_state(value, layout, stations, name.endswith("8m_s"))
                      for layout in ("even", "odd_contiguous", "odd_circular_seam")} for name, value in states.items()}
    fixture = {name: controlled_scale(states[name], "even") for name in ("jittered_8m_s", "full_calibrated")}
    archived_hash = hashlib.sha256(CALIBRATION.read_bytes()).hexdigest()
    result = {"device": "cpu", "split": SPLIT, "windows": len(raw_windows), "jitter_seed": wind.TRAIN_JITTER[0],
              "calibration_sha256": archived_hash, "scope": "2012–2019 physical and archived train-fit calibrated coordinates",
              "normalization_m_s": PHYSICAL_SCALE_M_S, "soft_detail_scale_m_s": DETAIL_SCALE_M_S,
              "fixed_coherence_fixture_threshold": COHERENT_THRESHOLD, "target_common_scale_fixture": fixture,
              "diagonal_coherence_defects": simulation(), "profiles": records}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text(encoding="utf-8")) != json.loads(encoded):
            raise AssertionError(f"NDBC coherence replay differs from {OUTPUT}")
    else:
        OUTPUT.write_text(encoded, encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    run()
