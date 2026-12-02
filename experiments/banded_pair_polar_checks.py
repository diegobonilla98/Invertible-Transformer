import json
from pathlib import Path

import torch

from src.candidates.banded_pair_polar_transport import BandedPairPolarTransport
from src.candidates.pair_polar_transport import PairPolarTransport
from src.evaluators.mathematics import directional_check, examine, jacobian


OUTPUT = Path(__file__).parent / "results" / "banded_pair_polar_checks.json"


def repeated_frames(bands, band_width, pairs=2):
    local = torch.eye(2, band_width, dtype=torch.float64)
    return local.repeat(1, bands).repeat(pairs, 1)


def build(bands, band_width, **options):
    model = BandedPairPolarTransport(bands * band_width, bands=bands, heads=2, width=5, **options).double()
    with torch.no_grad():
        model.flow.projection.weight.normal_(std=0.65)
        model.flow.readout.weight.normal_(std=0.70)
        model.flow.base_table.normal_(std=0.45)
    return model


def jacobian_cases():
    result = {}
    for label, dimensions in {"one_band": (1, 4), "cross_band": (2, 3), "two_features_per_band": (3, 2),
                              "several_bands": (4, 3), "singular_donor_band": (2, 3), "odd_shift": (2, 3),
                              "large_inactive_band": (2, 3), "all_zero": (2, 3)}.items():
        bands, width = dimensions
        model = build(bands, width, shift=1 if label == "odd_shift" else 0, positional=True)
        x = repeated_frames(bands, width) + 0.13 * torch.randn(4, bands * width, dtype=torch.float64)
        if label == "singular_donor_band":
            x[3, width:] = x[2, width:]
        elif label == "odd_shift":
            x = torch.cat((x, torch.randn_like(x[:1])))
        elif label == "large_inactive_band":
            x[2:, width:] *= 1e200
        elif label == "all_zero":
            x.zero_()
        independent = torch.randn_like(x)
        summary = examine(model, x, independent)
        keys = ("inverse_forward_relative", "forward_inverse_independent_relative", "forward_logdet_error", "inverse_logdet_error",
                "logdet_closure", "inverse_jacobian_product_error")
        entry = {key: summary[key] for key in (*keys, "condition")}
        exact_inverse_logdet = torch.linalg.slogdet(jacobian(model.inverse, independent))[1]
        entry["independent_inverse_logdet_error"] = float((exact_inverse_logdet - model.inverse(independent)[1]).abs().detach())
        assert max(entry[key] for key in (*keys, "independent_inverse_logdet_error")) < 1e-11, (label, entry)
        assert summary["forward_jacobian_sign"] == summary["inverse_jacobian_sign"] == 1
        if label == "cross_band":
            entry["directional_forward"] = directional_check(model, x, 1)
            entry["directional_inverse"] = directional_check(model, independent, -1)
            assert max(max(entry[key].values()) for key in ("directional_forward", "directional_inverse")) < 2e-6
        if label in ("singular_donor_band", "large_inactive_band"):
            assert torch.equal(model(x)[0][2:, width:], x[2:, width:])
        if label == "odd_shift":
            assert torch.equal(model(x)[0][0], x[0])
        result[label] = entry
    return result


def single_band_parity():
    x = torch.randn(2, 3, 7, 4, dtype=torch.float64)
    model = build(1, 4, positional=True, shift=-1)
    reference = PairPolarTransport(4, heads=2, width=5, positional=True, shift=-1).double()
    with torch.no_grad():
        for name, parameter in reference.named_parameters():
            source = dict(model.flow.named_parameters())[name]
            parameter.copy_(source.squeeze(0) if name == "base_table" else source)
    error = 0.0
    for left, right in ((model, reference), (model.inverse, reference.inverse)):
        state_left, logdet_left = left(x)
        state_right, logdet_right = right(x)
        error = max(error, float((state_left - state_right).abs().max().detach()),
                    float((logdet_left - logdet_right).abs().max().detach()))
    assert error < 1e-13
    return error


def cross_pair_block(model, x):
    features = x.shape[-1]
    return jacobian(model, x).reshape(4, features, 4, features)[:2, :, 2:, :].reshape(2 * features, 2 * features)


def remote_rank():
    result = {}
    for bands, band_width in ((1, 3), (2, 3), (3, 3), (2, 2)):
        width = 3 * bands
        features = bands * band_width
        model = BandedPairPolarTransport(features, bands=bands, heads=1, width=width).double()
        with torch.no_grad():
            model.flow.projection.weight.zero_()
            model.flow.projection.bias.zero_()
            coordinates = (1, 2, band_width + 2) if band_width >= 3 else (1,)
            for receiver_band in range(bands):
                source_band = (receiver_band + 1) % bands
                for coordinate, source in enumerate(coordinates):
                    output_slot = 3 * receiver_band + coordinate
                    input_slot = source_band * (2 * band_width + 1) + source
                    model.flow.projection.weight[2 * width + output_slot, input_slot] = 1.25
                    model.flow.readout.weight[3 * output_slot, output_slot] = 1.5
                    model.flow.readout.weight[3 * output_slot + 2, output_slot] = -1.5
        fixture = repeated_frames(bands, band_width)
        block = cross_pair_block(model, fixture)
        rank = int(torch.linalg.matrix_rank(block, atol=1e-11))
        assert rank == len(coordinates) * bands
        singular = torch.linalg.svdvals(block)
        cross_band = block.reshape(2, bands, band_width, 2, bands, band_width)
        if bands > 1:
            cross_band_norm = float(cross_band[:, 0, :, :, 1, :].norm())
            assert cross_band_norm > 1e-4
        else:
            cross_band_norm = None
        result[f"{bands}x{band_width}"] = {"rank": rank, "minimum_nonzero_singular_value": float(singular[rank - 1]),
                                            "receiver_band_zero_from_remote_band_one_norm": cross_band_norm}
    return result


def fanout():
    result = []
    for bands in (1, 2, 4, 8):
        model = BandedPairPolarTransport(bands * 3, bands=bands, heads=1, width=1).double()
        with torch.no_grad():
            model.flow.projection.weight.zero_()
            model.flow.projection.bias.zero_()
            for band in range(bands):
                model.flow.projection.weight[2, 7 * band + 1] = 1.25
                model.flow.readout.weight[9 * band, 0] = 1.5
                model.flow.readout.weight[9 * band + 2, 0] = -1.5
        x = repeated_frames(bands, 3)
        differential = cross_pair_block(model, x)
        spectral = float(torch.linalg.svdvals(differential)[0])
        result.append({"bands": bands, "remote_operator_norm": spectral, "remote_operator_norm_over_sqrt_bands": spectral / bands**0.5})
    normalized = [row["remote_operator_norm_over_sqrt_bands"] for row in result]
    assert max(normalized) - min(normalized) < 1e-13
    return result


def row_span_control():
    model = BandedPairPolarTransport(6, bands=2).double()
    with torch.no_grad():
        model.flow.base_table[0, 0] = torch.tensor([1, 0, -1], dtype=torch.float64)
    x = repeated_frames(2, 3, pairs=1)
    basis = torch.linalg.qr(x.mT, mode="reduced").Q
    transformed = model(x)[0]
    relative_residual = (transformed - transformed @ basis @ basis.mT).norm() / transformed.norm()
    assert relative_residual > 1e-2
    return float(relative_residual.detach())


def main():
    torch.manual_seed(20261202)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    report = {"seed": 20261202, "threads": torch.get_num_threads(), "torch": torch.__version__,
              "jacobians": jacobian_cases(), "single_band_parity_error": single_band_parity(),
              "remote_rank": remote_rank(), "fanout": fanout(), "row_span_relative_defect": row_span_control()}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"maximum_forward_logdet_error": max(r["forward_logdet_error"] for r in report["jacobians"].values()),
                      "remote_rank": report["remote_rank"], "fanout": report["fanout"],
                      "row_span_relative_defect": report["row_span_relative_defect"]}, indent=2))


if __name__ == "__main__":
    main()
