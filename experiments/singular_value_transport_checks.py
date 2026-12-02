import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import sqrtm

from src.candidates.singular_value import SingularValueTransport
from src.evaluators.mathematics import jacobian, relative_error


SEED = 20261202
STEP = 3e-6
OUTPUT = Path(__file__).parent / "results" / "singular_value_transport_checks.json"


def _gram_reference(matrix, a, inverse=False):
    gram = matrix.T @ matrix
    identity = np.eye(gram.shape[-1])
    if not inverse:
        ratio = a * identity + (1 - a) * np.linalg.inv(identity + gram)
        return matrix @ sqrtm(ratio)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(0, eigenvalues)
    root = np.sqrt((1 - eigenvalues) ** 2 + 4 * a * eigenvalues)
    original = np.where(eigenvalues <= 1, 2 * eigenvalues / (root + 1 - eigenvalues),
                        (root - 1 + eigenvalues) / (2 * a))
    ratio_inverse = 1 / np.sqrt(a + (1 - a) / (1 + original))
    return matrix @ (eigenvectors * ratio_inverse) @ eigenvectors.T


def _finite_jacobian(matrix, a, inverse=False):
    columns = []
    for flat_index in range(matrix.size):
        tangent = np.zeros_like(matrix)
        tangent.flat[flat_index] = STEP
        upper = _gram_reference(matrix + tangent, a, inverse)
        lower = _gram_reference(matrix - tangent, a, inverse)
        columns.append(((upper - lower) / (2 * STEP)).ravel())
    return np.stack(columns, axis=1)


def _logdet_reference(matrix, a, inverse=False):
    if inverse:
        matrix = _gram_reference(matrix, a, inverse=True)
    p, q = sorted(matrix.shape[-2:])
    values = np.linalg.svd(matrix, compute_uv=False)
    reciprocal = 1 / (1 + values**2)
    ratio = a + (1 - a) * reciprocal
    pairs = a + (1 - a) * np.outer(reciprocal, reciprocal)
    logdet = np.log(pairs[np.triu_indices(p)]).sum() + 0.5 * (q - p - 1) * np.log(ratio).sum()
    return -logdet if inverse else logdet


def _scalar_checks(model, matrix, probe, inverse):
    x = matrix.detach().requires_grad_()
    operation = model.inverse if inverse else model
    y, logdet = operation(x)
    loss = (probe * y).sum() + 0.37 * logdet
    input_gradient, parameter_gradient = torch.autograd.grad(loss, (x, model.shape))
    raw = float(model.shape.detach())
    array = matrix.numpy()
    direction = np.arange(1, array.size + 1, dtype=array.dtype).reshape(array.shape)
    direction /= np.linalg.norm(direction)

    def objective(value, parameter):
        a = math.exp(model.log_bound * math.tanh(parameter))
        y = _gram_reference(value, a, inverse)
        return (y * probe.numpy()).sum() + 0.37 * _logdet_reference(value, a, inverse)

    numerical_input = (objective(array + STEP * direction, raw) - objective(array - STEP * direction, raw)) / (2 * STEP)
    numerical_parameter = (objective(array, raw + STEP) - objective(array, raw - STEP)) / (2 * STEP)
    return {
        "input_directional_error": abs(float((input_gradient * torch.from_numpy(direction)).sum()) - numerical_input),
        "parameter_directional_error": abs(float(parameter_gradient) - numerical_parameter),
    }


def _check(matrix, initial_a):
    model = SingularValueTransport(initial_a=initial_a).double()
    a = float((model.log_bound * model.shape.detach().tanh()).exp())
    y, logdet = model(matrix)
    recovered, inverse_logdet = model.inverse(y)
    independent = torch.randn_like(matrix)
    independent_x, _ = model.inverse(independent)
    independent_reconstruction, _ = model(independent_x)
    jf = jacobian(model, matrix)
    ji = jacobian(model.inverse, y.detach())
    true_jf = torch.from_numpy(_finite_jacobian(matrix.numpy(), a))
    true_ji = torch.from_numpy(_finite_jacobian(y.detach().numpy(), a, inverse=True))
    minimum = min(1.0, a) / math.sqrt(max(1.0, a))
    maximum = max(1.0, a) / math.sqrt(min(1.0, a))
    actual_spectrum = torch.linalg.eigvalsh(jf)
    left = torch.linalg.qr(torch.randn(matrix.shape[0], matrix.shape[0], dtype=matrix.dtype)).Q
    right = torch.linalg.qr(torch.randn(matrix.shape[1], matrix.shape[1], dtype=matrix.dtype)).Q
    rotated, rotated_logdet = model(left @ matrix @ right.mT)
    probe = torch.randn_like(matrix)
    record = {
        "a": a,
        "forward_relative_error": relative_error(recovered, matrix),
        "inverse_relative_error": relative_error(independent_reconstruction, independent),
        "forward_gram_reference_error": relative_error(y, torch.from_numpy(_gram_reference(matrix.numpy(), a))),
        "forward_jacobian_finite_difference_error": relative_error(jf, true_jf),
        "inverse_jacobian_finite_difference_error": relative_error(ji, true_ji),
        "forward_logdet_error": float((logdet.detach() - torch.linalg.slogdet(true_jf)[1]).abs()),
        "inverse_logdet_error": float((inverse_logdet.detach() - torch.linalg.slogdet(true_ji)[1]).abs()),
        "logdet_closure": float((logdet.detach() + inverse_logdet.detach()).abs()),
        "jacobian_product_error": relative_error(ji @ jf, torch.eye(matrix.numel(), dtype=matrix.dtype)),
        "equivariance_error": relative_error(rotated, left @ y @ right.mT),
        "equivariance_logdet_error": float((rotated_logdet.detach() - logdet.detach()).abs()),
        "symmetry_error": relative_error(jf, jf.mT),
        "minimum_eigenvalue": float(actual_spectrum[0]),
        "maximum_eigenvalue": float(actual_spectrum[-1]),
        "loose_lower_bound": minimum,
        "loose_upper_bound": maximum,
        "forward_vjp": _scalar_checks(model, matrix, probe, False),
        "inverse_vjp": _scalar_checks(model, y.detach(), probe, True),
    }
    assert all(value < 2e-7 for key, value in record.items() if key.endswith("error") or key == "logdet_closure")
    assert max(*record["forward_vjp"].values(), *record["inverse_vjp"].values()) < 2e-7
    assert minimum <= record["minimum_eigenvalue"] + 1e-12
    assert maximum >= record["maximum_eigenvalue"] - 1e-12
    return record


def _native_backward_warning():
    x = torch.eye(3, dtype=torch.float64, requires_grad=True)
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    sigma = s * ((1 + 1.3 * s.square()) / (1 + s.square())).sqrt()
    direct = (u * sigma) @ vh
    native_grad = torch.autograd.grad((direct * torch.arange(1, 10, dtype=x.dtype).reshape(3, 3)).sum(), x)[0]
    return bool(native_grad.isfinite().all())


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    tall = torch.randn(5, 3, dtype=torch.float64)
    repeated = torch.zeros_like(tall)
    repeated[:3] = torch.diag(tall.new_tensor([2.0, 2.0, 0.4]))
    rank_deficient = torch.zeros_like(tall)
    rank_deficient[0, 0] = 1.6
    nearby = repeated.clone()
    nearby[1, 1] += 1e-12
    cases = {
        "tall": (tall, 1.3),
        "wide_compression": (tall.mT, 0.63),
        "repeated": (repeated, 1.3),
        "rank_deficient": (rank_deficient, 1.5),
        "zero": (torch.zeros_like(tall), 1.3),
        "nearly_repeated": (nearby, 0.63),
        "vector": (tall[:, :1], 0.7),
        "identity_parameter": (tall[:3], 1.0),
    }
    checks = {name: _check(matrix, a) for name, (matrix, a) in cases.items()}
    native = _native_backward_warning()
    results = {"seed": SEED, "native_svd_gradient_finite_at_repeated": native, "checks": checks}
    OUTPUT.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, [(name, test["forward_jacobian_finite_difference_error"]) for name, test in checks.items()], native)


if __name__ == "__main__":
    main()
