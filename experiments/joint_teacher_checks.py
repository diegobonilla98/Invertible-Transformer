import json
from pathlib import Path

import torch

from src.evaluators.joint_teacher import joint_teacher_forward, joint_teacher_inverse, undo_teacher_amplitudes
from src.evaluators.mathematics import jacobian, relative_error


RESULT = Path(__file__).parent / "results" / "joint_teacher_checks.json"


def main():
    torch.manual_seed(95861)
    torch.set_num_threads(2)
    measurements = []
    for tokens in (1, 4, 5, 9):
        x = torch.randn(tokens, 6, dtype=torch.float64)
        independent = torch.randn_like(x) * 1.8
        x[0, :2] = 0
        y, logdet = joint_teacher_forward(x)
        inv, inverse_ld = joint_teacher_inverse(y)
        reversed_y = joint_teacher_forward(joint_teacher_inverse(independent)[0])[0]
        jf = jacobian(joint_teacher_forward, x)
        ji = jacobian(joint_teacher_inverse, y.detach())
        entry = {
            "tokens": tokens,
            "roundtrip": relative_error(inv, x),
            "independent_roundtrip": relative_error(reversed_y, independent),
            "full_logdet_error": float((logdet - torch.linalg.slogdet(jf)[1]).abs()),
            "logdet_closure": float((logdet + inverse_ld).abs()),
            "inverse_jacobian_error": relative_error(ji @ jf, torch.eye(x.numel(), dtype=x.dtype)),
            "amplitude_change": relative_error(undo_teacher_amplitudes(y).norm(dim=-1), y.norm(dim=-1)),
        }
        assert max(entry[key] for key in ("roundtrip", "independent_roundtrip", "full_logdet_error",
                                         "logdet_closure", "inverse_jacobian_error")) < 2e-10
        measurements.append(entry)
    RESULT.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")
    print(measurements)


if __name__ == "__main__":
    main()
