import json
from pathlib import Path

import numpy as np
import torch

from experiments import cross_site_naps_confirmation as registered
from experiments import cross_site_naps_data as data
from experiments import cross_site_naps_fit as study
from src.architectures.spline_transport import SplineTransport, rational_quadratic_spline
from src.candidates.compact_pair_radial import CompactPairRadialTransport
from src.candidates.grouped_quadratic_fibre import quadratic_spline_displacement


AUDIT = study.OUTPUT / "physical_score_audit_fp64.json"
SCORER_PATH = Path(__file__)


class PhysicalScoreFP64(registered.PhysicalScore):
    def __init__(self, path, arm, chart, prior, device, expected_checkpoint_sha):
        super().__init__(path, arm, chart, prior, device, expected_checkpoint_sha)
        self.model.double()
        for module in self.model.modules():
            if isinstance(module, SplineTransport):
                module.evaluator = rational_quadratic_spline
            if isinstance(module, CompactPairRadialTransport):
                module.spline_builder = quadratic_spline_displacement
        if any(value.dtype != torch.float64 for value in self.model.parameters()) or prior.log_weights.dtype != torch.float64:
            raise TypeError("the NAPS precision scorer requires full FP64 model and prior")

    def encode(self, physical):
        calibrated, correction = self.chart.forward(physical)
        latent, increment = self.model.inverse(calibrated.to(device=self.device, dtype=torch.float64))
        return latent, correction + increment.cpu()

    def measured_closure(self, physical):
        errors = self.closure(physical)
        calibrated = self.chart.forward(physical)[0].to(device=self.device, dtype=torch.float64)
        recovered = self.model(self.model.inverse(calibrated)[0])[0]
        errors["calibrated_absolute"] = float((recovered - calibrated).abs().max())
        errors["closure_pass"] = errors["closure_pass"] and 0 <= errors["calibrated_absolute"] < study.JACOBIAN_STATE_TOLERANCE
        return errors


def stage_list(model):
    return [(f"{index + 1}_{kind}", getattr(layer, kind), kind) for index, layer in enumerate(model.layers)
            for kind in ("features", "mixer")]


def layer_diagnosis(model, calibrated):
    stages = stage_list(model)
    model.float()
    y = calibrated.float()
    local = {}
    for label, operator, _ in reversed(stages):
        x, ld = operator.inverse(y)
        recovered, opposite = operator(x)
        local[label] = {"state": float((recovered - y).abs().max()), "logdet": float((ld + opposite).abs().max())}
        y = x

    def run_mixed(states, bits):
        for _, module, kind in stages:
            module.to(dtype=bits[kind])
        latent = states
        for _, module, kind in reversed(stages):
            latent = module.inverse(latent.to(bits[kind]))[0]
        for _, module, kind in stages:
            latent = module(latent.to(bits[kind]))[0]
        return float((latent.double() - states).abs().max())

    fp32 = torch.float32
    fp64 = torch.float64
    variants = {"all_fp32": (fp32, fp32), "features_fp64": (fp64, fp32),
                "mixer_fp64": (fp32, fp64), "all_fp64": (fp64, fp64)}
    mixed = {name: run_mixed(calibrated, {"features": feature_dtype, "mixer": mixer_dtype})
             for name, (feature_dtype, mixer_dtype) in variants.items()}
    return {"isolated_inverse_then_forward_on_stage_inputs": local, "mixed_state_error_absolute": mixed}


@torch.no_grad()
def audit_development():
    torch.set_num_threads(3)
    archive = registered.checked_archive()
    failed_body = registered.FAILED_DEV_AUDIT.read_bytes()
    fp32 = json.loads(failed_body)
    if not fp32["failures"] or registered.DEV_AUDIT.exists():
        raise ValueError("NAPS FP64 audit requires the preserved failed FP32 development audit")
    failing = {(row["length"], row["checkpoint"]) for row in fp32["failures"]}
    calibration = study.OUTPUT / "calibration.pt"
    calibration_sha = registered.sha(calibration.read_bytes())
    chart, prior = study.restore_calibration(registered.load_state(calibration, calibration_sha))
    prior = prior.double()
    report, failures, diagnoses = {}, [], {}
    for length, rows in archive.items():
        print(f"Auditing NAPS FP64 at length {length}", flush=True)
        cohorts = data.load_development(length)
        raw = torch.cat([data.jitter(cohorts[cell]["windows"], data.EVALUATION_JITTER[cell]) for cell in study.CELLS])
        offset, probes = 0, []
        for cell in study.CELLS:
            probes.extend((registered.spaced_windows(cohorts[cell]) + offset).tolist())
            offset += len(cohorts[cell]["windows"])
        physical_check = raw[probes]
        calibrated, preprocess_ld = chart.forward(physical_check)
        preprocess_back, inverse_ld = chart.inverse(calibrated)
        preprocess = {"state_absolute": float((preprocess_back - physical_check).abs().max()),
                      "logdet_absolute": float((preprocess_ld + inverse_ld).abs().max())}
        report[str(length)] = {}
        for row in rows:
            name = row["local_checkpoint"]
            path = study.OUTPUT / name
            checkpoint_sha = registered.sha(path.read_bytes())
            original = fp32["results"][str(length)][name]
            if original["checkpoint_sha256"] != checkpoint_sha or original["calibration_sha256"] != calibration_sha:
                raise ValueError(f"NAPS development checkpoint or calibration was replaced after the original audit: {name}")
            scorer = PhysicalScoreFP64(path, row["name"], chart, prior, "cpu", checkpoint_sha)
            observed = -torch.cat([scorer.score(chunk) for chunk in raw.split(study.architecture.BATCH)]).numpy() / (length * study.FEATURES)
            expected = np.asarray(row["validation"]["window_losses"], dtype=np.float64)
            difference = observed - expected
            deviation = float(np.max(np.abs(difference)))
            closure = scorer.measured_closure(physical_check)
            report[str(length)][name] = {"physical_score_gap": deviation, "physical_score_signed_mean_difference": float(difference.mean()),
                                         "score_samples": len(raw), "closure_samples": len(probes), "checkpoint_sha256": checkpoint_sha,
                                         "calibration_sha256": calibration_sha, **closure}
            if (length, name) in failing:
                diagnoses[name] = {"length": length, "preprocessing_closure": preprocess, **layer_diagnosis(scorer.model, calibrated)}
            if not 0 <= deviation < registered.DEV_SCORE_TOLERANCE or not closure["closure_pass"]:
                failures.append({"length": length, "checkpoint": name, **report[str(length)][name]})
        print(f"Completed {len(rows)} NAPS FP64 cases at length {length}", flush=True)
    study.write(AUDIT, {"cases": report, "failure_count": len(failures), "failures": failures, "localized_fp32_cases": diagnoses,
                        "precision_implementation_sha256": registered.sha(SCORER_PATH.read_bytes()),
                        "failed_fp32_audit_sha256": registered.sha(failed_body), "prospective_values_decoded": False})
    if failures:
        raise FloatingPointError(f"NAPS FP64 development exceeded the existing tolerance in {len(failures)} cases")
    print(AUDIT, flush=True)


if __name__ == "__main__":
    audit_development()
