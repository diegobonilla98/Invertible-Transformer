from pathlib import Path

import torch

from experiments import stage_e_jena_haar_residual as runner
from experiments import stage_e_jena_signed_radial as signed
from experiments.benchmark_fused_adaptive_overlap_cycle import difference, signatures
from src.architectures.fused_quadratic_spline import fused_quadratic_spline
from src.candidates.compact_pair_radial import CompactPairRadialTransport


OUTPUT = Path(__file__).parent / "results" / "stage_e_jena_fused_radial_v1"
MODELS = ("signed_fused", "signed_joint", "shared_linear_affine")
ACTIVE_SEED = None


def build(name):
    if name != "signed_fused":
        return signed.build(name)
    model = signed.build("signed_joint")
    for module in model.modules():
        if isinstance(module, CompactPairRadialTransport):
            module.spline_builder = fused_quadratic_spline
    return model


def parity():
    checkpoint = signed.OUTPUT / "wall_time_signed_joint_2417.pt"
    parameters = torch.load(checkpoint, map_location="cpu", weights_only=True)
    native, fused = build("signed_joint").cuda(), build("signed_fused").cuda()
    native.load_state_dict(parameters)
    fused.load_state_dict(parameters)
    generator = torch.Generator(device="cuda").manual_seed(63131)
    audits = []
    for tokens in (128, 257):
        state = torch.randn((8, tokens, 2), device="cuda", generator=generator)
        state[1, 0::13] = 0
        state[2, 1::9] *= 1e4
        probe = torch.randn(state.shape, device="cuda", generator=generator) / tokens
        dd = torch.randn(len(state), device="cuda", generator=generator) / (2 * tokens)
        for inverse in (False, True):
            original = signatures(native, state, inverse, probe, dd)
            replaced = signatures(fused, state, inverse, probe, dd)
            gaps = [difference(a, b) for a, b in zip(original, replaced, strict=True)]
            assert max(gaps[:2]) < 8e-6 and max(gaps[2:]) < 1e-4, gaps
            audits.append({"tokens": tokens, "inverse": inverse, "state": gaps[0], "logdet": gaps[1],
                           "input_vjp": gaps[2], "parameter_vjp": max(gaps[3:])})
    return {"checkpoint": str(checkpoint.name), "checks": audits}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    audit = OUTPUT / "fused_parity.json"
    if not audit.exists():
        runner.write(audit, parity())
    runner.main(factory=build, models=MODELS, output=OUTPUT, audit_names=("signed_fused",),
                phase_probe=False, active_seed=ACTIVE_SEED, budgets=("wall_time",))


if __name__ == "__main__":
    main()
