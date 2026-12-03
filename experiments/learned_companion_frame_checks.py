import json
import math
from pathlib import Path

import torch
from torch.func import functional_call

from src.candidates.ball_companion_transport import BallCompanionTransport
from src.candidates.companion_character_transport import CompanionCharacterTransport, companion_character_displacement
from src.candidates.learned_companion_frame import (
    LearnableCompanionBasis,
    LearnedFrameBallCompanionTransport,
    LearnedFrameCharacterTransport,
    LearnedFrameMixedHarmonicTransport,
)
from src.evaluators.mathematics import jacobian, relative_error


SEED = 64192
OUTPUT = Path(__file__).parent / "results" / "learned_companion_frame_checks_v2.json"


def _activate(model):
    with torch.no_grad():
        model.readout.weight.normal_(0, 0.72)
        model.base_table.normal_(0, 0.19)
        if hasattr(model, "companion_basis") and model.companion_basis.radial_slope is not None:
            model.companion_basis.radial_slope.normal_(0, 0.25)
    return model


def _fixture():
    anchors = torch.tensor([[1.3, -1.1, 0.95, 1.12], [0.8, 1.3, -0.75, 0.88]], dtype=torch.float64)
    partners = torch.tensor([[0.55, -0.25, 0.65, 0.37], [-0.48, 0.62, 0.21, 0.46]], dtype=torch.float64)
    first = (anchors - partners) / math.sqrt(2)
    second = (anchors + partners) / math.sqrt(2)
    paired = torch.stack((first, second), dim=-2).flatten(0, 1)
    return torch.cat((paired, torch.randn(1, 4, dtype=torch.float64)), dim=0)


def _complete_audit(model, sample):
    y, logdet = model(sample)
    undo, inverse_logdet = model.inverse(y)
    arbitrary = sample + 0.17 * torch.randn_like(sample)
    reconstructed, _ = model(model.inverse(arbitrary)[0])
    jf = jacobian(model, sample)
    ji = jacobian(model.inverse, y.detach())
    sign, direct = torch.linalg.slogdet(jf)
    inverse_sign, direct_inverse = torch.linalg.slogdet(ji)
    sym = torch.eye(sample.numel(), dtype=sample.dtype)
    spins = model.companion_basis.spins
    linear_probe = torch.randn_like(sample)

    def objective():
        output, ld = model(sample)
        return (output * linear_probe).sum() + 0.63 * ld

    spin_gradient = torch.autograd.grad(objective(), spins)[0]
    random_direction = torch.randn_like(spins)
    random_direction = random_direction / random_direction.norm()
    epsilon = 2e-6
    with torch.no_grad():
        spins.add_(epsilon * random_direction)
        plus = objective()
        spins.add_(-2 * epsilon * random_direction)
        minus = objective()
        spins.add_(epsilon * random_direction)
    sign_errors = (
        float((sign - 1).abs()), float((inverse_sign - 1).abs()),
    )
    results = {
        "state_roundtrip": relative_error(undo, sample),
        "independent_output_roundtrip": relative_error(reconstructed, arbitrary),
        "logdet_closure": float((logdet + inverse_logdet).abs().detach()),
        "forward_logdet_error": float((logdet.detach() - direct).abs()),
        "inverse_logdet_error": float((inverse_logdet.detach() - direct_inverse).abs()),
        "inverse_jacobian_product_error": relative_error(ji @ jf, sym),
        "spin_gradient_norm": float(spin_gradient.norm()),
        "spin_gradient_fd_error": float(((spin_gradient * random_direction).sum() - (plus - minus) / (2 * epsilon)).abs()),
        "jacobian_sign_errors": sign_errors,
    }
    assert max(sign_errors) == 0
    assert max(value for name, value in results.items() if name.endswith(("_error", "roundtrip", "closure"))) < 3e-8
    assert results["spin_gradient_norm"] > 2e-5
    return results


def _identity_parity(sample):
    trials = (
        (BallCompanionTransport, LearnedFrameBallCompanionTransport),
        (CompanionCharacterTransport, LearnedFrameCharacterTransport),
    )
    output = {}
    for reference_type, learned_type in trials:
        reference = _activate(reference_type(4, bands=1, heads=1, width=3).double())
        learned = learned_type(4, bands=1, heads=1, width=3).double()
        missing, extra = learned.load_state_dict(reference.state_dict(), strict=False)
        assert missing == ["companion_basis.spins"] and not extra
        rows = []
        for inverse in (False, True):
            xf, xl = reference.inverse(sample) if inverse else reference(sample)
            yf, yl = learned.inverse(sample) if inverse else learned(sample)
            rows.append({"inverse": inverse, "state": relative_error(yf, xf),
                         "logdet": float((yl - xl).abs().detach())})
        assert max(max(row["state"], row["logdet"]) for row in rows) < 1e-14
        output[reference_type.__name__] = rows
    return output


def _frame_audit():
    basis = LearnableCompanionBasis(1, radial_adaptive=True).double()
    point = torch.tensor([[[0.19, -0.3, 0.41, 0.25]]], dtype=torch.float64)
    origin = basis.spins.detach().requires_grad_()
    fixed_radius = point.square().sum(-1)
    frame_derivative = torch.autograd.functional.jacobian(
        lambda spins: functional_call(basis, {"spins": spins}, (point, fixed_radius)).flatten(),
        origin,
    ).reshape(16, 6)
    singular = torch.linalg.svdvals(frame_derivative)
    with torch.no_grad():
        basis.spins.normal_(0, 1.5)
        basis.radial_slope.normal_(0, 1)
    rotation = basis(point, fixed_radius)
    parity = float((rotation.mT @ rotation - torch.eye(4, dtype=torch.float64)).abs().max().detach())
    determinant = float(torch.linalg.det(rotation).detach())

    def twist(v):
        frame = basis(v, v.square().sum(-1))
        return (v[..., None, :] @ frame).squeeze(-2)

    twisted = twist(point)
    inverse = (twisted[..., None, :] @ basis(twisted, twisted.square().sum(-1)).mT).squeeze(-2)
    jf = torch.autograd.functional.jacobian(twist, point).reshape(4, 4)
    assert float(singular[-1]) > 1
    assert parity < 1e-14 and abs(determinant - 1) < 1e-14 and relative_error(inverse, point) < 1e-14
    assert abs(float(torch.linalg.det(jf)) - 1) < 1e-14
    return {"minimum_spin_tangent_singular_value": float(singular[-1]), "orthogonality_error": parity,
            "frame_determinant": determinant, "adaptive_chart_determinant": float(torch.linalg.det(jf)),
            "adaptive_chart_roundtrip": relative_error(inverse, point)}


def _cutoff_witness():
    shape = (2048, 4)
    values = (torch.rand(shape, dtype=torch.float64) - 0.5) * 0.6
    values[:, 0] = 1 - 1e-6
    axis = torch.eye(4, dtype=torch.float64)
    orientation = math.sqrt(0.5)
    axis[0, 0] = axis[2, 2] = axis[2, 0] = orientation
    axis[0, 2] = -orientation
    raw = torch.randn(shape, dtype=torch.float64) * 2
    gates = torch.ones(shape[0], dtype=torch.float64)
    rotated = values @ axis
    change, logdet = companion_character_displacement(rotated, raw, gates, 1)
    unguarded = values + change @ axis.mT
    radial = ((1 - values.square().sum(-1)) / (1 - 0.85**2)).clamp(0, 1)
    guarded, _ = companion_character_displacement(rotated, raw, gates * radial.square() * (3 - 2 * radial), 1)
    motion = values + guarded @ axis.mT
    idx = int(unguarded[:, 0].argmax())
    assert float(unguarded[idx, 0]) > 1 + 1e-4 and float(motion.abs().max()) <= 1
    return {"input": values[idx].tolist(), "unguarded_output": unguarded[idx].tolist(),
            "guarded_output": motion[idx].tolist(), "unguarded_logdet": float(logdet[idx]),
            "count_cube_crossings": int((unguarded.abs().amax(dim=-1) > 1).sum())}


def _torus_witness():
    settings = dict(features=4, bands=1, heads=1, width=3, placement="angular", geometry="mixed")
    torus = LearnedFrameCharacterTransport(**settings, angular_guard="torus").double()
    sphere = LearnedFrameCharacterTransport(**settings, angular_guard="sphere").double()
    values = torch.tensor([[[0.6, 0.45, -0.6, 0.45], [0.72, -0.635, 0.45, 0.3]]], dtype=torch.float64)
    control = torch.tensor([[[0.8, -1.2, 0.63, 1.48], [-1.4, 0.72, 0.8, -0.5]]], dtype=torch.float64)
    outer = values.new_ones((1, 2))
    absent, _ = sphere._companion_action(values, control, outer, 1)

    def transport(z, direction):
        delta, logdet = torus._companion_action(z, control, outer, direction)
        return z + delta, logdet.sum()

    output, ld = transport(values, 1)
    projection = torus.companion_basis(values)
    guard = torus._angle_profile(values, projection, values.square().sum(-1))
    inverse, inverse_ld = transport(output, -1)
    jf = jacobian(lambda z: transport(z, 1), values)
    direct = torch.linalg.slogdet(jf)[1]
    sphere_motion = float(absent.abs().max().detach())
    torus_motion = float((output - values).abs().max().detach())
    errors = {"roundtrip": relative_error(inverse, values), "logdet_closure": float((ld + inverse_ld).abs().detach()),
              "autograd_logdet_error": float((direct - ld).abs().detach())}
    assert sphere_motion == 0 and torus_motion > 1e-4 and max(errors.values()) < 2e-13
    assert 0 < float(guard[0, 1].detach()) < float(guard[0, 0].detach()) <= 1
    return {"sphere_motion": sphere_motion, "torus_motion": torus_motion, "gates": guard.detach().tolist(), **errors}


def _external_basis():
    basis = torch.eye(4, dtype=torch.float64)
    cosine, sine = math.cos(0.7), math.sin(0.7)
    basis[0, 0] = basis[2, 2] = cosine
    basis[0, 2], basis[2, 0] = -sine, sine
    fixed = LearnableCompanionBasis(2, initial_basis=basis, freeze_frame=True).double()
    learned = LearnableCompanionBasis(2, initial_basis=basis).double()
    expected = basis.expand(2, 1, 4, 4)
    first, second = fixed(basis), learned(basis)
    initial_error = float((first - expected).abs().max())
    freezing = not any(parameter.requires_grad for parameter in fixed.parameters())
    trainability = all(parameter.requires_grad for parameter in learned.parameters())
    state_recoverable = "initial_basis" in fixed.state_dict()
    assert initial_error < 2e-15 and torch.equal(first, second)
    assert freezing and trainability and state_recoverable
    return {"initial_rotation_error": initial_error, "all_fixed_parameters_frozen": freezing,
            "learnable_spin_parameters": trainability, "basis_in_state_dict": state_recoverable}


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    sample = _fixture()
    settings = dict(features=4, bands=1, heads=1, width=4, frame_init_scale=0.37)
    results = {"seed": SEED, "identity_frame_parity": _identity_parity(sample), "basis": _frame_audit(),
               "cutoff_counterexample": _cutoff_witness(), "invariant_torus_guard": _torus_witness(),
               "external_basis": _external_basis(), "full_layers": {}}
    cases = (
        ("ball_chart", LearnedFrameBallCompanionTransport(**settings)),
        ("character_chart", LearnedFrameCharacterTransport(**settings, geometry="mixed")),
        ("character_angular", LearnedFrameCharacterTransport(**settings, placement="angular", geometry="mixed")),
        ("character_radial", LearnedFrameCharacterTransport(
            **settings, placement="angular", radial_adaptive=True, geometry="mixed", order=2
        )),
        ("character_torus", LearnedFrameCharacterTransport(
            **settings, placement="angular", angular_guard="torus", geometry="mixed"
        )),
        ("ball_radial", LearnedFrameBallCompanionTransport(**settings, placement="angular", radial_adaptive=True)),
        ("mixed_harmonic_chart", LearnedFrameMixedHarmonicTransport(**settings)),
    )
    for name, model in cases:
        results["full_layers"][name] = _complete_audit(_activate(model.double()), sample)
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, results["basis"], results["cutoff_counterexample"])


if __name__ == "__main__":
    main()
