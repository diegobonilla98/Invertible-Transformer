import json
import math
from pathlib import Path
from time import perf_counter

import torch
from scipy.optimize import brentq

from src.candidates.energy_tree import EnergyTreeTransport
from src.candidates.global_rms_radial import GlobalRMSRadialTransport
from src.evaluators.mathematics import directional_check, jacobian


OUTPUT = Path(__file__).parent / "results" / "energy_tree_checks.json"


def build(features=2, **configuration):
    model = EnergyTreeTransport(features, heads=2, width=3, readout_scale=1.5, **configuration).double()
    with torch.no_grad():
        model.base_table.uniform_(-0.9, 0.9)
        model.project.weight.uniform_(-0.8, 0.8)
        model.project.bias.uniform_(-0.4, 0.4)
        model.readout.weight.uniform_(-0.8, 0.8)
    return model


def error(value, reference):
    return float((value - reference).abs().max().detach())


def jacobian_check(model, x, independent_y, gradients=False):
    y, log_f = model(x)
    source, log_i = model.inverse(y)
    inverse_y, independent_log_i = model.inverse(independent_y)
    check_y, independent_log_f = model(inverse_y)
    jf = jacobian(model, x)
    ji = jacobian(model.inverse, y)
    independent_ji = jacobian(model.inverse, independent_y)
    full_f = torch.linalg.slogdet(jf)
    full_i = torch.linalg.slogdet(ji)
    full_other_i = torch.linalg.slogdet(independent_ji)
    assert full_f.sign == full_i.sign == full_other_i.sign == 1
    rows = {"forward_then_inverse": error(source, x), "inverse_then_forward": error(check_y, independent_y),
            "logdet_closure": max(error(log_f, -log_i), error(independent_log_i, -independent_log_f)),
            "full_logdet": max(error(log_f, full_f.logabsdet), error(log_i, full_i.logabsdet),
                               error(independent_log_i, full_other_i.logabsdet)),
            "inverse_jacobian_product": error(ji @ jf, torch.eye(x.numel(), dtype=x.dtype))}
    assert max(rows.values()) < 2e-11, rows
    assert torch.equal(x.sign(), y.sign())
    inverse_spectrum = torch.linalg.svdvals(ji)
    rows.update(sigma_min=float(inverse_spectrum[0].reciprocal()), sigma_max=float(inverse_spectrum[-1].reciprocal()))
    if gradients:
        rows["forward_gradients"] = directional_check(model, x, 1)
        rows["inverse_gradients"] = directional_check(model, independent_y, -1)
        assert max(*rows["forward_gradients"].values(), *rows["inverse_gradients"].values()) < 5e-7
    return rows


def jacobian_cases():
    cases = {}
    for features, size, layout, movement in ((1, 4, "adjacent", False), (2, 4, "interleaved", True),
                                             (3, 8, "adjacent", True), (2, 2, "interleaved", False)):
        model = build(features, group_size=size, layout=layout, move_root=movement, shift=1, positional=True)
        x = torch.randn((2 * size + 2, features), dtype=torch.float64)
        y = torch.randn_like(x)
        case = f"d{features}_k{size}_{layout}_{movement}"
        cases[case] = jacobian_check(model, x, y, True)
        batched, logdet = model(x.expand(2, 3, *x.shape))
        unbatched, known_log = model(x)
        assert error(batched, unbatched) < 1e-12 and error(logdet, known_log) < 1e-12
        shifted_out = unbatched.roll(-1, dims=-2)
        shifted_in = x.roll(-1, dims=-2)
        used = x.shape[-2] - x.shape[-2] % size
        assert torch.equal(shifted_out[used:], shifted_in[used:])
    singulars = torch.tensor([[0.0, 0.0], [1e-190, 0.0], [0.51, 0.53], [-0.75, 0.61],
                              [0.51, 0.7], [-0.44, 0.52], [1e180, -1e180], [0, 0]], dtype=torch.float64)
    for move_root in (False, True):
        model = build(move_root=move_root)
        cases[f"mixed_extremes_{move_root}"] = jacobian_check(model, singulars, singulars.flip(-2))
        mapped = model(singulars)[0]
        assert torch.equal(mapped[4:], singulars[4:])
        assert torch.equal(model(singulars * 0.0)[0], singulars * 0.0)
        short = singulars[:3]
        assert torch.equal(model(short)[0], short) and model(short)[1] == 0
    return cases


def scalar_oracle(radius, logits, lower, upper, amount, direction):
    responses = logits.tanh()
    slopes = [1] + (1 + 0.5 * amount * (responses - responses.mean())).tolist() + [1]
    bins = len(slopes) - 1
    width = (upper - lower) / bins

    def forward(value):
        index = min(int((value - lower) / width), bins - 1)
        residual = (value - lower) - index * width
        prior = sum(width * (p + q) / 2 for p, q in zip(slopes[:index], slopes[1:index + 1]))
        increment = (slopes[index + 1] - slopes[index]) / width
        return lower + prior + slopes[index] * residual + increment * residual**2 / 2, slopes[index] + increment * residual

    if direction == 1:
        return forward(radius)
    inverse = brentq(lambda value: forward(value)[0] - radius, lower, upper, xtol=1e-14)
    return inverse, 1 / forward(inverse)[1]


def oracle_checks():
    model = EnergyTreeTransport(2, readout_scale=0, move_root=True).double()
    with torch.no_grad():
        model.base_table.uniform_(-0.8, 0.8)
    output = {}
    x = torch.tensor([[0.7, 0.6], [1.1, -0.5], [1.3, 0.3], [0.8, -0.9]], dtype=torch.float64)
    for direction in (1, -1):
        points = x if direction == 1 else x.flip(-2)
        left, right = points.square().sum(dim=-1).reshape(2, 2)
        total = left.sum() + right.sum()
        rms = float((total / 8).sqrt())
        old_shares = (float(left.sum() / total), float(left[0] / left.sum()), float(right[0] / right.sum()))
        new_shares, logs = [], []
        for row, share in enumerate(old_shares):
            new, slope = scalar_oracle(share, model.base_table[row], model.share_cutoff, 1-model.share_cutoff,
                                       model.max_deviation, direction)
            new_shares.append(new)
            logs.append(math.log(slope))
        new_rms, root_slope = scalar_oracle(rms, model.base_table[-1], *model.root_inner, model.max_deviation, direction)
        top, lower_left, lower_right = new_shares
        leaf_shares = points.new_tensor((top * lower_left, top * (1 - lower_left),
                                         (1 - top) * lower_right, (1 - top) * (1 - lower_right)))
        wanted = points * (8 * new_rms**2 * leaf_shares / points.square().sum(dim=-1)).sqrt()[:, None]
        wanted_log = math.log(root_slope) + 7 * math.log(new_rms / rms) + sum(logs)
        wanted_log += math.log((top * (1 - top))/(old_shares[0] * (1-old_shares[0])))
        actual, ld = model(points) if direction == 1 else model.inverse(points)
        errors = {"state": error(actual, wanted), "logdet": error(ld, wanted_log)}
        assert max(errors.values()) < 2e-12
        output[str(direction)] = errors
    return output


def transfer_checks():
    state = torch.tensor([[0.83, -0.61], [0.72, 0.8], [0.88, 0.44], [-0.57, 0.92],
                          [0.79, 0.40], [-0.85, 0.77], [0.92, 0.60], [0.75, -0.51]], dtype=torch.float64)
    model = EnergyTreeTransport(2, readout_scale=0).double()
    with torch.no_grad():
        model.base_table[0].copy_(torch.tensor([1.5, 0.8, 0.0, -0.6, -1.3]))
    out, _ = model(state)
    initial = state.square().sum(dim=-1).reshape(2, 2, 2)
    final = out.square().sum(dim=-1).reshape(2, 2, 2)
    local_share_error = error(initial / initial.sum(dim=-1, keepdim=True), final / final.sum(dim=-1, keepdim=True))
    group_total_error = error(initial.sum(dim=(-1, -2)), final.sum(dim=(-1, -2)))
    changed_pair_totals = error(initial.sum(dim=-1), final.sum(dim=-1))
    assert local_share_error < 1e-14 and group_total_error < 1e-14 and changed_pair_totals > 0.1
    intervention = state.clone()
    intervention[3] *= 1.2
    token = GlobalRMSRadialTransport(2, scope="token").double()
    with torch.no_grad():
        token.base_table.uniform_(-1, 1)
        token.readout.weight.uniform_(-1, 1)
    within_tree = error(model(intervention)[0][0], out[0])
    assert within_tree > 1e-4 and error(token(intervention)[0][0], token(state)[0][0]) < 1e-14

    context = EnergyTreeTransport(2, heads=1, width=1).double()
    with torch.no_grad():
        context.project.weight.zero_()
        context.project.bias.zero_()
        context.project.weight[2, -1] = 2.0
        context.readout.weight.fill_(0)
        context.readout.weight[0, 0] = 2.0
        context.readout.weight[4, 0] = -2.0
    donor = state.clone()
    donor[4:] *= 1.85
    remote = error(context(donor)[0][:4], context(state)[0][:4])
    assert remote > 1e-4
    extreme_leaf = state.clone()
    extreme_leaf[0] = 0
    with torch.no_grad():
        model.base_table[2].copy_(model.base_table[0])
    extreme_result = model(extreme_leaf)[0]
    sibling_initial = extreme_leaf[2:4].square().sum(dim=-1)
    sibling_final = extreme_result[2:4].square().sum(dim=-1)
    sibling_move = error(sibling_initial / sibling_initial.sum(), sibling_final / sibling_final.sum())
    assert sibling_move > 0.01 and torch.equal(extreme_result[0], extreme_leaf[0])
    return {"group_total_error": group_total_error, "within_pair_share_error": local_share_error,
            "cross_pair_total_change": changed_pair_totals, "active_donor_to_active_token": within_tree,
            "remote_invariant_group_energy_intervention": remote, "healthy_sibling_share_move_with_zero_leaf": sibling_move}


def accuracy_and_latency():
    report = {}
    for group_size in (4, 8):
        model = build(group_size=group_size, move_root=True).float()
        lengths = []
        for tokens in (128, 512, 2048):
            x = torch.randn((16, tokens, 2))
            with torch.no_grad():
                for _ in range(3):
                    model(x)
                start = perf_counter()
                for _ in range(20):
                    y, ld = model(x)
                forward_ms = (perf_counter() - start) * 50
                start = perf_counter()
                for _ in range(20):
                    recovered, back = model.inverse(y)
                inverse_ms = (perf_counter() - start) * 50
            reconstruction = error(recovered, x)
            closure = error(ld, -back)
            assert reconstruction < 2e-6 and closure < 1e-3
            lengths.append({"tokens": tokens, "fp32_roundtrip": reconstruction, "logdet_closure": closure,
                            "forward_ms": forward_ms, "inverse_ms": inverse_ms})
        report[str(group_size)] = lengths
    return report


def coarse_large_group():
    model = build(group_size=128, active_depths=(0, 1, 2), descriptor_groups=8, positional=True)
    assert model.rows == 7 and model.project.in_features == 30
    generator = torch.Generator().manual_seed(7171)
    state = torch.randn((128, 2), generator=generator, dtype=torch.float64)
    state = state * torch.linspace(0.61, 1.84, 128, dtype=state.dtype)[:, None]
    state[27] = 0
    state[81] *= 1e-80
    independent = torch.randn(state.shape, generator=generator, dtype=state.dtype)
    report = jacobian_check(model, state, independent)
    mapped, _ = model(state)
    before = state.square().sum(dim=-1).reshape(8, 16)
    after = mapped.square().sum(dim=-1).reshape(8, 16)
    skipped_shares = error(before / before.sum(dim=-1, keepdim=True), after / after.sum(dim=-1, keepdim=True))
    assert skipped_shares < 1e-14 and error(before.sum(), after.sum()) < 2e-12
    assert error(before.sum(dim=-1), after.sum(dim=-1)) > 0.1
    assert torch.equal(mapped[27], state[27])
    short = state[:4]
    default = build()
    explicit = build(active_depths=(1, 0), descriptor_groups=4)
    explicit.load_state_dict(default.state_dict())
    assert torch.equal(default(short)[0], explicit(short)[0]) and torch.equal(default(short)[1], explicit(short)[1])
    holes = build(group_size=8, active_depths=(0, 2), descriptor_groups=4)
    jacobian_check(holes, state[:8], independent[:8])
    radius_only = build(group_size=8, active_depths=(), move_root=True, descriptor_groups=1)
    jacobian_check(radius_only, state[:8], independent[:8])
    report.update(skipped_share_error=skipped_shares, coarse_total_changes=error(before.sum(dim=-1), after.sum(dim=-1)),
                  fitted_share_coordinates=model.rows, parameter_count=sum(p.numel() for p in model.parameters()))
    return report


def main():
    torch.manual_seed(7763)
    torch.set_num_threads(2)
    report = {"seed": 7763, "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
              "jacobians": jacobian_cases(), "independent_oracle": oracle_checks(), "energy_transfer": transfer_checks(),
              "fp32_and_cpu_latency_batch16": accuracy_and_latency(), "whole_window_coarse_splits": coarse_large_group()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
