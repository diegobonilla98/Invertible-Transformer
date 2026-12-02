import math

import torch


def relative_error(actual, reference, epsilon=1e-8):
    return float(((actual - reference).norm() / (reference.norm() + epsilon)).detach())


def jacobian(transform, x, create_graph=False):
    result = torch.autograd.functional.jacobian(lambda v: transform(v)[0], x, create_graph=create_graph)
    return result.reshape(x.numel(), x.numel())


def directional_check(model, x, direction=1):
    transform = model if direction == 1 else model.inverse
    tracked = x.detach().requires_grad_()
    parameters = tuple(model.parameters())
    parameter_directions = tuple(torch.randn_like(p) for p in parameters)
    input_direction = torch.randn_like(tracked)
    probe = torch.randn_like(x)
    step = 2e-6

    def objective(value):
        mapped, logdet = transform(value)
        return (mapped * probe).sum() + logdet.sum()

    grads = torch.autograd.grad(objective(tracked), (tracked, *parameters), allow_unused=True)
    input_ad = (grads[0] * input_direction).sum()
    with torch.no_grad():
        input_fd = (objective(x + step * input_direction) - objective(x - step * input_direction)) / (2 * step)
        initial = tuple(p.detach().clone() for p in parameters)
        parameter_ad = sum((g * d).sum() for g, d in zip(grads[1:], parameter_directions) if g is not None)
        for p, original, d in zip(parameters, initial, parameter_directions):
            p.copy_(original + step * d)
        upper = objective(x)
        for p, original, d in zip(parameters, initial, parameter_directions):
            p.copy_(original - step * d)
        lower = objective(x)
        for p, original in zip(parameters, initial):
            p.copy_(original)
        parameter_fd = (upper - lower) / (2 * step)
    return {
        "input_relative_discrepancy": float((input_ad - input_fd).abs() / (1 + input_fd.abs())),
        "parameter_relative_discrepancy": float((parameter_ad - parameter_fd).abs() / (1 + parameter_fd.abs())),
    }


@torch.no_grad()
def examine(model, x, independent_y):
    y, logdet = model(x)
    roundtrip_x, inverse_logdet = model.inverse(y)
    independent_x, _ = model.inverse(independent_y)
    roundtrip_y, _ = model(independent_x)
    jf = jacobian(model, x)
    ji = jacobian(model.inverse, y.detach())
    singular = torch.linalg.svdvals(jf)
    sign, full_logdet = torch.linalg.slogdet(jf)
    inverse_sign, inverse_full_logdet = torch.linalg.slogdet(ji)
    tokens, features = x.shape
    blocks = jf.reshape(tokens, features, tokens, features).permute(0, 2, 1, 3)
    changed = x.clone()
    changed[-1] += torch.linspace(-0.2, 0.3, features, dtype=x.dtype, device=x.device)
    shifted_jacobian = jacobian(model, changed)
    shifted_blocks = shifted_jacobian.reshape(tokens, features, tokens, features).permute(0, 2, 1, 3)
    gram_drift = relative_error(y.mT @ y, x.mT @ x)
    input_basis, spectrum, _ = torch.linalg.svd(x, full_matrices=False)
    basis = input_basis[:, spectrum > 1e-9 * spectrum.max()]
    span_drift = float((y - basis @ (basis.mT @ y)).norm() / (y.norm() + 1e-14))
    permutation = torch.randperm(tokens, device=x.device)
    inverse_identity = torch.eye(x.numel(), dtype=x.dtype, device=x.device)
    return {
        "inverse_forward_relative": relative_error(roundtrip_x, x),
        "forward_inverse_independent_relative": relative_error(roundtrip_y, independent_y),
        "forward_logdet_error": float((logdet - full_logdet).abs()),
        "forward_full_logdet": float(full_logdet),
        "inverse_logdet_error": float((inverse_logdet - inverse_full_logdet).abs()),
        "logdet_closure": float((logdet + inverse_logdet).abs()),
        "forward_jacobian_sign": float(sign),
        "inverse_jacobian_sign": float(inverse_sign),
        "inverse_jacobian_product_error": relative_error(ji @ jf, inverse_identity),
        "sigma_min": float(singular[-1]),
        "sigma_max": float(singular[0]),
        "condition": float(singular[0] / singular[-1]),
        "cross_token_blocks": blocks.norm(dim=(-2, -1)).detach().cpu().tolist(),
        "cross_token_change_first_from_last": float((shifted_blocks[0, -1] - blocks[0, -1]).norm()),
        "gram_drift": gram_drift,
        "column_span_drift": span_drift,
        "permutation_error": relative_error(model(x[permutation])[0], y[permutation]),
    }


def parameter_search(model, starts, steps, optimize_parameters):
    records = []
    initial_parameters = tuple(p.detach().clone() for p in model.parameters())
    for seed, start in enumerate(starts):
        x = torch.nn.Parameter(start.clone())
        parameters = tuple(model.parameters()) if optimize_parameters else ()
        optimizer = torch.optim.Adam((x, *parameters), lr=0.07)
        best = -math.inf
        initial_condition = None
        for iteration in range(steps + 1):
            jf = jacobian(model, x, create_graph=True)
            singular = torch.linalg.svdvals(jf)
            objective = singular[0].log() - singular[-1].log()
            score = float(objective.detach())
            if initial_condition is None:
                initial_condition = math.exp(score)
            if score > best:
                best = score
                y, logdet = model(x)
                roundtrip, _ = model.inverse(y)
                det_error = float((logdet - torch.linalg.slogdet(jf)[1]).abs().detach())
                record = {
                    "start": seed,
                    "initial_condition": initial_condition,
                    "step": iteration,
                    "condition": math.exp(score),
                    "sigma_min": float(singular[-1].detach()),
                    "sigma_max": float(singular[0].detach()),
                    "roundtrip_error": relative_error(roundtrip, x),
                    "logdet_error": det_error,
                    "input_norm": float(x.norm().detach()),
                    "input": x.detach().tolist(),
                    "parameters": {k: v.detach().tolist() for k, v in model.named_parameters()},
                }
            if iteration < steps:
                optimizer.zero_grad(set_to_none=True)
                gradients = torch.autograd.grad(-objective, (x, *parameters), allow_unused=True)
                for value, gradient in zip((x, *parameters), gradients):
                    value.grad = gradient
                optimizer.step()
                with torch.no_grad():
                    x.clamp_(-8, 8)
                    for parameter in parameters:
                        parameter.clamp_(-3, 3)
        records.append(record)
        with torch.no_grad():
            for parameter, initial in zip(model.parameters(), initial_parameters):
                parameter.copy_(initial)
    return records
