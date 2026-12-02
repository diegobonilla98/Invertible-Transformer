import json
import statistics
import time
from pathlib import Path

import torch

from experiments.pair_polar_transport_checks import ExperimentalPairPolar, positive_root
from src.candidates.pair_polar_transport import PairPolarTransport
from src.evaluators.mathematics import jacobian


OUTPUT = Path(__file__).parent / "results" / "stage_b_pair_polar_v1.json"
CONFIG = {"seeds": (41, 137, 231), "teacher_seed": 3413, "features": 4, "tokens": 8, "transfer_tokens": 16,
          "train_examples": 1280, "test_examples": 320, "steps": 175, "batch": 48, "lr": 0.008,
          "logdet_weight": 0.2, "heads": 2, "width": 6, "threads": 2}


class StaticPairPolar(PairPolarTransport):
    def _tables(self, frame, guard):
        return self.base_table.to(frame).expand(*guard.shape, 3, self.bins - 1)


def build_teacher():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CONFIG["teacher_seed"])
        teacher = ExperimentalPairPolar(CONFIG["features"])
        with torch.no_grad():
            teacher.projection.weight.normal_(std=0.9)
            teacher.projection.bias.uniform_(-0.2, 0.2)
            teacher.readout.weight.normal_()
            teacher.readout.weight.mul_(0.36 / teacher.readout.weight.abs().sum(dim=-1, keepdim=True))
            teacher.readout.bias.uniform_(-0.115, 0.115)
    return teacher.requires_grad_(False)


def random_sequences(examples, tokens, seed):
    generator = torch.Generator().manual_seed(seed)
    shape = (examples, tokens // 2, CONFIG["features"], 2)
    basis = torch.linalg.qr(torch.randn(shape, generator=generator), mode="reduced").Q.mT
    signs = 2 * torch.randint(0, 2, (*shape[:2], 2, 1), generator=generator) - 1
    coordinates = 0.39 * torch.randn(*shape[:2], 3, generator=generator)
    root, _ = positive_root(coordinates)
    return (root @ (basis * signs)).flatten(-3, -2)


def fit(mode, seed, x, target, target_ld):
    torch.manual_seed(seed)
    factory = StaticPairPolar if mode == "static" else PairPolarTransport
    model = factory(CONFIG["features"], heads=CONFIG["heads"], width=CONFIG["width"], mean_query=mode == "mean_query")
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"])
    rng = torch.Generator().manual_seed(seed + 50000)
    baseline = (x - target).square().mean()
    baseline_logdet = target_ld.square().mean()
    start = time.perf_counter()
    for _ in range(CONFIG["steps"]):
        indices = torch.randint(len(x), (CONFIG["batch"],), generator=rng)
        predicted, predicted_ld = model(x[indices])
        loss = (predicted - target[indices]).square().mean() / baseline
        loss = loss + CONFIG["logdet_weight"] * (predicted_ld - target_ld[indices]).square().mean() / baseline_logdet
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model, time.perf_counter() - start


@torch.no_grad()
def evaluate(model, teacher, tokens, seed):
    x = random_sequences(CONFIG["test_examples"], tokens, seed)
    output = random_sequences(CONFIG["test_examples"], tokens, seed + 731)
    target, target_ld = teacher(x)
    target_inverse, target_ild = teacher.inverse(output)
    estimated, estimated_ld = model(x)
    estimated_inverse, estimated_ild = model.inverse(output)
    reconstructed, inverse_ld = model.inverse(estimated)
    reconstructed_output, forward_ld = model(estimated_inverse)
    altered = x.clone()
    altered[:, -2:] = -altered[:, -2:]
    remote = (teacher(altered)[0] - target)[:, :2]
    estimated_remote = (model(altered)[0] - estimated)[:, :2]
    guard, active = model.pair_guards(x)
    metrics = {"relative_state_mse": float((estimated - target).square().sum() / (x - target).square().sum()),
               "relative_independent_inverse_mse": float((estimated_inverse - target_inverse).square().sum() / (output - target_inverse).square().sum()),
               "logdet_rmse_per_token": float((estimated_ld - target_ld).square().mean().sqrt() / tokens),
               "inverse_logdet_rmse_per_token": float((estimated_ild - target_ild).square().mean().sqrt() / tokens),
               "teacher_logdet_rms_per_token": float(target_ld.square().mean().sqrt() / tokens),
               "relative_roundtrip": float((reconstructed - x).norm() / x.norm()),
               "relative_independent_roundtrip": float((reconstructed_output - output).norm() / output.norm()),
               "max_logdet_closure": float(torch.maximum((estimated_ld + inverse_ld).abs().max(), (estimated_ild + forward_ld).abs().max())),
               "remote_response_rms": float(estimated_remote.square().mean().sqrt()),
               "teacher_remote_response_rms": float(remote.square().mean().sqrt()),
               "relative_remote_mse": float((estimated_remote - remote).square().sum() / remote.square().sum()),
               "guard_mean": float(guard.mean()), "active_coordinates": float(active.float().mean())}
    return metrics, x[:2]


def trained_jacobians(model, fixtures):
    model = model.double()
    output = []
    for x in fixtures.double():
        jf = jacobian(model, x)
        singular = torch.linalg.svdvals(jf)
        full = torch.linalg.slogdet(jf)[1]
        error = float((model(x)[1] - full).abs().detach())
        assert error < 1e-10
        output.append({"condition": float(singular[0] / singular[-1]), "logdet_error": error})
    return output


def summarize(rows):
    report = {}
    for mode in ("static", "mean_query", "full"):
        group = [row for row in rows if row["model"] == mode]
        report[mode] = {"parameters": group[0]["parameters"]}
        for scenario in ("same_length", "double_length"):
            metrics = {key: [row[scenario][key] for row in group] for key in group[0][scenario]}
            report[mode][scenario] = {key: {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
                                      for key, values in metrics.items()}
    return report


def main():
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(CONFIG["threads"])
    teacher = build_teacher()
    rows = []
    for seed in CONFIG["seeds"]:
        x = random_sequences(CONFIG["train_examples"], CONFIG["tokens"], seed + 10000)
        with torch.no_grad():
            target, target_ld = teacher(x)
        for mode in ("static", "mean_query", "full"):
            model, latency = fit(mode, seed, x, target, target_ld)
            test, fixtures = evaluate(model, teacher, CONFIG["tokens"], seed + 20000)
            transfer, _ = evaluate(model, teacher, CONFIG["transfer_tokens"], seed + 30000)
            record = {"seed": seed, "model": mode, "parameters": sum(p.numel() for p in model.parameters()),
                      "seconds": latency, "same_length": test, "double_length": transfer,
                      "trained_jacobians": trained_jacobians(model, fixtures)}
            rows.append(record)
            print(seed, mode, f"state {test['relative_state_mse']:.4f}", f"remote {test['relative_remote_mse']:.4f}", flush=True)
    report = {"configuration": CONFIG, "torch": torch.__version__, "rows": rows, "summary": summarize(rows)}
    OUTPUT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
