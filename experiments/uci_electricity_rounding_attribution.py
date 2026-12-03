import json
import time

import numpy as np
import torch

from experiments import stage_e_uci_electricity as study
from experiments import stage_e_uci_electricity_confirmation as confirmation
from experiments import uci_electricity_data as data
from experiments import uci_electricity_release as release
from src.candidates.haar_energy_calibration import inverse_packed_haar, packed_haar


OUTPUT = study.OUTPUT / "rounding_attribution.json"
PATHS = (
    "updates_signed_fused_7331",
    "updates_signed_fused_7369",
    "updates_shared_dense_spline_7331",
    "wall_time_signed_fused_7331",
    "wall_time_signed_fused_7349",
    "wall_time_signed_pool_7349",
    "wall_time_signed_pool_7369",
    "wall_time_shared_linear_affine_7349",
)


def metrics(reference, delta):
    delta = delta.double()
    relative = delta / (1 + reference.double().abs())
    return {"max_abs": float(delta.abs().max()), "rms_abs": float(delta.square().mean().sqrt()),
            "max_scaled_relative": float(relative.abs().max())}


def spectral_energy(states):
    energy = torch.fft.rfft(states, dim=-2, norm="ortho").abs().square().sum(dim=-1)
    energy[..., 1:-1] *= 2
    mass = energy.sum(dim=-1).clamp_min(torch.finfo(energy.dtype).tiny)
    return energy, energy / mass[..., None]


def singular_summary(matrix):
    singulars = torch.linalg.svdvals(matrix)
    return {"minimum": float(singulars[-1]), "maximum": float(singulars[0]),
            "condition": float(singulars[0] / singulars[-1])}


class PhysicalResponse:
    def __init__(self, chart, physical, normalized):
        length, features = normalized.shape[-2:]
        basis = torch.eye(length * features, dtype=torch.float64).reshape(-1, length, features)
        zero = torch.zeros_like(basis[0])
        self.inverse_parts = (
            ("circulant", lambda x: chart.base.lag.inverse(x)[0]),
            ("position", lambda x: chart.base.position.inverse(x)[0]),
            ("initial_spectral", chart.base.initial.inverse),
        )
        self.maps = tuple((name, (apply(basis) - apply(zero)).flatten(-2))
                          for name, apply in self.inverse_parts)
        self.affine = torch.linalg.multi_dot([matrix for _, matrix in self.maps])
        self.affine_zero = chart.base.inverse(zero)[0]
        self.physical = physical
        self.normalized = normalized
        self.scale = chart.scale
        self.amplitude = torch.hypot(physical, torch.full_like(physical, self.scale))
        directions = torch.Generator(device="cpu").manual_seed(79441)
        fixed = torch.randn((256, length * features), generator=directions, dtype=torch.float64)
        fixed /= torch.linalg.vector_norm(fixed, dim=-1, keepdim=True)
        self.isotropic_projected = fixed @ self.affine

    def structure(self, chart):
        apply = self.normalized.flatten(-2) @ self.affine
        independently_recovered = apply.reshape_as(self.normalized) + self.affine_zero
        target = chart.base.inverse(self.normalized)[0]
        modal_circulant = torch.linalg.svdvals(torch.view_as_complex(chart.base.lag.colorer.contiguous()))
        positional_gain = torch.linalg.svdvals(chart.base.position.colorer)
        physical_gain = self.amplitude / (1 + self.physical.abs())
        actual = self.affine.norm(dim=0).reshape(self.physical.shape[-2:]) * physical_gain
        singulars = {name: singular_summary(matrix) for name, matrix in self.maps}
        return {"stages": singulars | {"all_affine": singular_summary(self.affine)},
                "normalized_to_asinh_affine_tracking_max_error": float((independently_recovered - target).abs().max()),
                "first_six_modes_max_circulant_gain": modal_circulant[:6, 0].tolist(),
                "circulant_nyquist_max_gain": float(modal_circulant[-1, 0]),
                "first_six_modes_spectral_gain": chart.base.initial.scale[:6].reciprocal().tolist(),
                "spectral_nyquist_gain": float(1 / chart.base.initial.scale[-1]),
                "position_min_max_l2_gain": [float(positional_gain.min()), float(positional_gain.max())],
                "median_training_reference_kw": self.scale,
                "physical_scaled_relative_sinh_derivative_min_max": [float(physical_gain.min()),
                                                                      float(physical_gain.max())],
                "coordinate_scaled_relative_row_gain_min_max": [float(actual.min()), float(actual.max())]}

    def response(self, state, physical, worst):
        batch, token, feature = worst
        flat = token * self.physical.shape[-1] + feature
        delta = state.double() - self.normalized
        physical_delta = physical - self.physical
        moved = delta.flatten(-2)
        traced = []
        window_gains = {}
        before_spectral = None
        for name, matrix in (("normalized", None), *self.maps):
            before = torch.linalg.vector_norm(moved[batch])
            if matrix is not None:
                moved = moved @ matrix
            after = torch.linalg.vector_norm(moved[batch])
            window_gains[name] = float(after / before) if before else 0.0
            row = moved[batch].reshape(delta.shape[-2:])
            _, power = spectral_energy(row)
            traced.append({"stage": name, "worst_window_error_l2": float(after),
                           "dc_energy_fraction": float(power[0]),
                           "first_four_modes_energy_fraction": float(power[:4].sum())})
            if name == "position":
                before_spectral = moved.reshape_as(delta)
        spectrum = torch.fft.rfft(before_spectral, dim=-2, norm="ortho")
        spectrum[..., 1:, :] = 0
        dc = torch.fft.irfft(spectrum, n=delta.shape[-2], dim=-2, norm="ortho").flatten(-2) @ self.maps[-1][1]
        linear_dc = dc.reshape_as(delta) * self.amplitude
        local = moved.reshape_as(delta) * self.amplitude
        linear_residual = (physical_delta - local).abs()
        observed_norm = torch.linalg.vector_norm(delta[batch])
        target_column = self.affine[:, flat]
        variation = target_column.norm() * observed_norm
        cosine = moved[batch, flat].abs() / variation if variation else torch.tensor(0.0)
        relative_gain = self.amplitude[worst] / (1 + self.physical[worst].abs())
        isotropic_target = (self.isotropic_projected[:, flat] * relative_gain).abs()
        isotropic_target *= observed_norm
        normalized_gain = float((moved[batch].norm() / observed_norm)) if observed_norm else 0.0
        isotropic_l2 = torch.linalg.vector_norm(self.isotropic_projected, dim=-1)
        physical_random = self.isotropic_projected.reshape(-1, *delta.shape[-2:]) * self.amplitude[batch]
        iso_worst = (physical_random.abs() / (1 + self.physical[batch].abs())).flatten(-2).amax(dim=-1)
        iso_worst *= observed_norm
        return {
            "worst_coordinate_local_linear_prediction_kw": float(local[worst]),
            "worst_coordinate_dc_component_linear_kw": float(linear_dc[worst]),
            "dc_removed_linear_scaled_relative_max": float(
                ((local - linear_dc).abs() / (1 + self.physical.abs())).max()),
            "linearization_residual_max_abs_kw": float(linear_residual.max()),
            "normalized_error_at_worst_physical_coordinate": float(delta[worst]),
            "physical_value_at_worst_coordinate_kw": float(self.physical[worst]),
            "physical_error_at_worst_coordinate_kw": float(physical_delta[worst]),
            "worst_coordinate_sinh_derivative_kw": float(self.amplitude[worst]),
            "worst_coordinate_scaled_relative_sinh_derivative": float(relative_gain),
            "worst_coordinate_normalized_to_scaled_relative_row_gain": float(target_column.norm() * relative_gain),
            "worst_coordinate_error_projection_absolute_cosine": float(cosine),
            "scale_matched_isotropic_target_error_q50_q95": isotropic_target.quantile(
                torch.tensor([.5, .95], dtype=torch.float64)).tolist(),
            "scale_matched_isotropic_max_coordinate_error_q50_q95": iso_worst.quantile(
                torch.tensor([.5, .95], dtype=torch.float64)).tolist(),
            "worst_window_normalized_to_asinh_l2_gain": normalized_gain,
            "fixed_isotropic_normalized_to_asinh_l2_gain_q50_q95": isotropic_l2.quantile(
                torch.tensor([.5, .95], dtype=torch.float64)).tolist(),
            "worst_window_stage_l2_gains": window_gains,
            "worst_window_modal_trace": traced,
        }


def stages(prefix, model):
    result = [
        ("chronological_odds", prefix.odds, prefix.odds.inverse),
        ("haar_odds", prefix.haar, prefix.haar.inverse),
    ]
    for level, block in reversed(list(enumerate(model.layers, 1))):
        result.extend(((f"block_{level}_mixer", block.mixer.inverse, block.mixer),
                       (f"block_{level}_feature", block.features.inverse, block.features)))
    return result


def trace(normalized, ordered):
    encoded = [normalized]
    for _, encode, _ in ordered:
        encoded.append(encode(encoded[-1])[0])
    return encoded


def undo(encoded, ordered):
    for _, _, decode in reversed(ordered):
        encoded = decode(encoded)[0]
    return encoded


def verify_staging(encoded, decoded, states, prefix, model):
    whole_latent = model.inverse(prefix(states)[0])[0]
    whole_recovery = prefix.inverse(model(whole_latent)[0])[0]
    if not torch.equal(whole_latent, encoded) or not torch.equal(whole_recovery, decoded):
        raise ValueError("the decomposed execution path differs from the frozen composed flow")


def precision_path(state, ordered, dtypes, encode, *, store_fp32=False):
    states = list(zip(ordered, dtypes, strict=True))
    for (name, encoder, decoder), dtype in (states if encode else reversed(states)):
        stage = encoder if encode else decoder
        state = stage(state.to(dtype))[0]
        if store_fp32:
            state = state.float()
    return state


def precision_plans(prefix32, prefix64, model32, model64):
    stages32, stages64 = stages(prefix32, model32), stages(prefix64, model64)
    modes = (
        ("all_fp32", lambda name: False, False),
        ("prefix_fp64_learned_fp32", lambda name: not name.startswith("block_"), False),
        ("prefix_fp32_learned_fp64", lambda name: name.startswith("block_"), False),
        ("all_fp64", lambda name: True, False),
        ("only_chronological_odds_computed_in_fp64", lambda name: name == "chronological_odds", False),
        ("only_haar_odds_computed_in_fp64", lambda name: name == "haar_odds", False),
        ("only_learned_features_computed_in_fp64", lambda name: name.endswith("_feature"), False),
        ("only_learned_mixers_computed_in_fp64", lambda name: name.endswith("_mixer"), False),
        ("learned_fp64_every_stage_stored_fp32", lambda name: name.startswith("block_"), True),
    )
    plans = {}
    for key, accept, force_fp32 in modes:
        selected = [(s64, torch.float64) if accept(s32[0]) else (s32, torch.float32)
                    for s32, s64 in zip(stages32, stages64, strict=True)]
        ordered, dtypes = zip(*selected, strict=True)
        plans[key] = (ordered, dtypes, force_fp32)
    return plans


def network_report(chart, response, prefix32, prefix64, model32, model64, positions, panel, independent):
    normalized, physical = response.normalized, response.physical
    steps32, steps64 = stages(prefix32, model32), stages(prefix64, model64)
    values32, values64 = trace(normalized.float(), steps32), trace(normalized, steps64)
    roundtrip32 = [undo(value, steps32[:index]).double() for index, value in enumerate(values32)]
    verify_staging(values32[-1], roundtrip32[-1].float(), normalized.float(), prefix32, model32)
    closed = chart.inverse(torch.cat(roundtrip32))[0].reshape(len(roundtrip32), *physical.shape)
    relative = (closed[-1] - physical).abs() / (1 + physical.abs())
    worst = tuple(int(i) for i in np.unravel_index(int(relative.argmax()), relative.shape))
    stage_numbers = list(range(1, len(roundtrip32)))
    deltas = [closed[0] - physical, *(closed[index] - closed[index - 1] for index in stage_numbers)]
    if not torch.allclose(torch.stack(deltas).sum(dim=0), closed[-1] - physical, rtol=0, atol=1e-14):
        raise ValueError("physical stage increments do not telescope")
    breakdown = {}
    stages_and_cast = [("chart_cast",), *steps32]
    for index, entry in enumerate(stages_and_cast):
        name = entry[0]
        delta = deltas[index]
        details = {"cumulative_physical_kw": metrics(physical, closed[index] - physical),
                   "increment_physical_kw": metrics(physical, delta),
                   "increment_kw_at_complete_path_worst_coordinate": float(delta[worst]),
                   "cumulative_normalized": metrics(normalized, roundtrip32[index] - normalized)}
        if index:
            local = entry[2](values32[index])[0].double() - values32[index - 1].double()
            local_error = torch.linalg.vector_norm(local.flatten(-2), dim=-1)
            restored_error = torch.linalg.vector_norm((roundtrip32[index] - roundtrip32[index - 1]).flatten(-2), dim=-1)
            details |= {"isolated_local_input_error_max_abs": float(local.abs().max()),
                        "isolated_local_input_error_worst_window_l2": float(local_error[worst[0]]),
                        "normalized_depth_increment_worst_window_l2": float(restored_error[worst[0]])}
        breakdown[name] = details
    quantized_only = {
        "only_chart_boundary_quantized": undo(trace(normalized.float().double(), steps64)[-1], steps64),
        "only_prefix_output_quantized": undo(values64[2].float().double(), steps64[:2]),
        "only_learned_output_quantized": undo(values64[-1].float().double(), steps64),
    }
    selective = {}
    for name, state in quantized_only.items():
        recovered = chart.inverse(state)[0]
        selective[name] = {"physical_kw": metrics(physical, recovered - physical),
                           "normalized": metrics(normalized, state - normalized),
                           "physical_error_at_all_fp32_worst_coordinate_kw": float((recovered - physical)[worst])}
    for name, (ordered, dtypes, force_fp32) in precision_plans(prefix32, prefix64, model32, model64).items():
        encoded = precision_path(normalized, ordered, dtypes, True, store_fp32=force_fp32)
        restored = precision_path(encoded, ordered, dtypes, False, store_fp32=force_fp32).double()
        if name == "all_fp32" and not torch.equal(restored, roundtrip32[-1]):
            raise ValueError("the precision plan changed the committed FP32 order")
        recovered = chart.inverse(restored)[0]
        stored_latent = independent.to(torch.float32 if force_fp32 else dtypes[-1])
        decode = precision_path(stored_latent, ordered, dtypes, False, store_fp32=force_fp32)
        physical_latent = chart.inverse(decode.double())[0]
        encoded_chart = chart.forward(physical_latent)[0]
        reverse = precision_path(encoded_chart, ordered, dtypes, True, store_fp32=force_fp32)
        selective[name] = {"physical_kw": metrics(physical, recovered - physical),
                           "normalized": metrics(normalized, restored - normalized),
                           "independent_latent": metrics(stored_latent, reverse.double() - stored_latent),
                           "fp64_stages_chart_to_latent_order": [stage[0] for stage, dtype in zip(ordered, dtypes)
                                                                if dtype == torch.float64],
                           "float32_storage_at_every_stage_boundary": force_fp32,
                           "physical_error_at_all_fp32_worst_coordinate_kw": float((recovered - physical)[worst])}
    row, token, channel = worst
    location = {"archived_closure_row": row, "canonical_window_position": int(positions[row]),
                "window_start_local": panel["civil_hour"][positions[row]],
                "meter_pair": panel["pair_ids"][positions[row]], "token": token, "channel": channel}
    normalized_residual = roundtrip32[-1] - normalized.float().double()
    return {
        "worst_coordinate": location,
        "cpu_original_normalized_fp32_reference": metrics(normalized.float(), normalized_residual),
        "chart_response": response.response(roundtrip32[-1], closed[-1], worst),
        "selective_precision": selective,
        "depth_breakdown": breakdown,
    }


def energy_drift(reference, moved):
    before = reference.double().square().sum((-2, -1))
    error = moved.double().square().sum((-2, -1)) - before
    return metrics(before, error)


def prefix_report(chart, prefix32, prefix64, physical, normalized):
    stored = normalized.float()
    chronological = prefix32.odds(stored)[0]
    after_haar = prefix32.haar(chronological)[0]
    chart_only = chart.inverse(stored)[0]
    no_rounding = chart.inverse(normalized)[0]
    chronology_closed = prefix32.odds.inverse(chronological)[0]
    haar_closed = prefix32.haar.inverse(after_haar)[0]
    prefix_closed = prefix32.inverse(after_haar)[0]
    prefix_closed64 = prefix64.inverse(prefix64(normalized)[0])[0]
    haar_chart_closed = inverse_packed_haar(packed_haar(chronological))
    return {
        "chart_only_fp64_physical_kw": metrics(physical, no_rounding - physical),
        "chart_only_float32_storage_physical_kw": metrics(physical, chart_only - physical),
        "prefix_only_full_fp32_physical_kw": metrics(physical, chart.inverse(prefix_closed)[0] - physical),
        "prefix_only_full_fp64_physical_kw": metrics(physical, chart.inverse(prefix_closed64)[0] - physical),
        "chronological_only_physical_kw": metrics(physical, chart.inverse(chronology_closed)[0] - physical),
        "chronological_local_roundtrip": metrics(stored, chronology_closed - stored),
        "haar_conjugate_local_roundtrip": metrics(chronological, haar_closed - chronological),
        "bare_haar_chart_local_roundtrip": metrics(chronological, haar_chart_closed - chronological),
        "chronological_global_root_squared_norm_drift": energy_drift(stored, chronological),
        "haar_conjugate_global_root_squared_norm_drift": energy_drift(chronological, after_haar),
    }


def registered_path(archived, name):
    for budget in study.BUDGETS:
        for model in study.MODELS:
            for seed in study.SEEDS:
                if name == f"{budget}_{model}_{seed}":
                    closure = archived["budgets"][budget]["closure"][model][str(seed)]
                    return model, {"registered_fp32_cuda_flag": not closure["meets_numerical_tolerances"],
                                   "registered_fp32_cuda_observed_scaled_relative":
                                       closure["observed_state_max_relative"]}
    raise ValueError(f"{name} is absent from the archived design")


@torch.no_grad()
def main():
    started = time.monotonic()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    if not confirmation.RESULT.is_file():
        raise FileNotFoundError("the post-release confirmation archive is required")
    _, commit = confirmation.verify_lock()
    original = json.loads(confirmation.RESULT.read_text(encoding="utf-8"))
    if original["lock_commit"] != commit:
        raise ValueError("confirmation archive and prospective lock disagree")
    outputs = {}
    for length in data.LENGTHS:
        archived = original["lengths"][str(length)]
        panel = archived["windows"]
        cohort, receipt = release.load_confirmation(verify_lock=confirmation.verify_lock, length=length)
        raw = data.jitter(cohort, data.CONFIRMATION_JITTER_SEED)
        checksum = confirmation.bytes_digest(raw.numpy(), "<f4")
        if checksum != panel["jittered_windows_sha256_le_f32"] or receipt != archived["release_receipt"]:
            raise ValueError("closure windows or release manifest differ from the archive")
        positions = np.asarray(panel["closure_window_positions"], dtype=np.int64)
        physical = raw[positions].double()
        saved = torch.load(study.OUTPUT / f"calibration_{length}.pt", map_location="cpu", weights_only=True)
        chart, prior, prefix64 = study.restore_calibration(saved)
        _, _, prefix32 = study.restore_calibration(saved)
        prefix32.float().eval()
        prefix64.double().eval()
        normalized = chart.forward(physical)[0]
        generator = torch.Generator(device="cpu").manual_seed(24919)
        independent = prior.double().sample(len(physical), length, physical.shape[-1], generator=generator)
        response = PhysicalResponse(chart, physical, normalized)
        checkpoints = {}
        for name in PATHS:
            arm, registered = registered_path(archived, name)
            state = torch.load(study.OUTPUT / f"{name}.pt", map_location="cpu", weights_only=True)
            model32, model64 = (study.wind.build(arm).to(device="cpu", dtype=dtype).eval()
                                for dtype in (torch.float32, torch.float64))
            for model in (model32, model64):
                model.load_state_dict(state)
            checkpoints[name] = registered | network_report(chart, response, prefix32, prefix64, model32, model64,
                                                              positions, panel, independent)
        outputs[str(length)] = {"verified_full_jittered_window_digest": checksum,
                                "archived_closure_window_positions": positions.tolist(),
                                "chart_structure": response.structure(chart),
                                "prefix": prefix_report(chart, prefix32, prefix64, physical, normalized),
                                "checkpoints": checkpoints}
    study.wind.write(OUTPUT, {"lock_commit": commit,
                              "scope": "CPU Torch reconstruction only on the archived windows and checkpoint panel",
                              "interpretation": "CPU arithmetic need not reproduce CUDA fused rounding or worst rows. "
                                                "Depth increments telescope through prior decoders and are order dependent. "
                                                "Modal energy refers to the worst physical-coordinate window. "
                                                "Isotropic directions use fixed equal normalized error norms. "
                                                "Selective precision uses the same archived weights and chooses the "
                                                "active operation dtype on each stage entry. The optional fixed FP32 "
                                                "storage control also casts after every operation. Independent latent "
                                                "closure uses seed 24919 on the original frozen prior, with one shared "
                                                "FP64 draw cast to the plan's storage dtype. "
                                                "DC removal uses the known closure residual as a diagnostic only. "
                                                "Raw/jitter preparation verifies the archived byte receipt. "
                                                "No likelihood or refit was executed.",
                              "arithmetic_seconds": time.monotonic() - started,
                              "torch_version": str(torch.__version__), "lengths": outputs})
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
