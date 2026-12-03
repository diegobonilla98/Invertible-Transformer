import json
from pathlib import Path

import numpy as np
import torch

from experiments.signed_fibre_transport_checks import CONFIG, OUTPUT as BASELINE, fit_one, normalized_loss, scores, teacher
from src.candidates.signed_fibre_transport import SignedFibreTransport
from src.evaluators.mathematics import directional_check


OUTPUT = Path(__file__).parent / "results" / "signed_fibre_gauge_learning.json"


def build():
    return SignedFibreTransport(heads=CONFIG["heads"], width=CONFIG["width"], gauge=0,
                                positional=True, learn_gauge=True)


def run():
    torch.set_num_threads(CONFIG["threads"])
    references = json.loads(BASELINE.read_text(encoding="utf-8"))["summary"]
    rows = []
    for label, strength in (("curved_teacher", CONFIG["gauge"]), ("raw_teacher", 0.0)):
        original = teacher(strength)
        for seed in CONFIG["seeds"]:
            generator = torch.Generator().manual_seed(seed)
            train = torch.randn(CONFIG["train_windows"], CONFIG["tokens"], 2, generator=generator)
            dev = torch.randn(CONFIG["development_windows"], CONFIG["tokens"], 2, generator=generator)
            with torch.no_grad():
                train_target = original(train)[0]
                dev_target, teacher_logdet = original(dev)
                oracle = normalized_loss(dev, -teacher_logdet)
            for objective in ("paired", "density"):
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(seed + 810)
                    model = build()
                model = fit_one(model, train, train_target, objective, seed + 123040)
                with torch.no_grad():
                    gauge = float(model._gauge_strength(dev))
                measured = scores(model, dev, dev_target, oracle)
                rows.append({"teacher": label, "true_gauge": strength, "seed": seed, "objective": objective,
                             "learned_gauge": gauge, "stored_parameters": sum(p.numel() for p in model.parameters()),
                             **measured})
                print(label, objective, seed, round(gauge, 6), round(measured["excess_vs_oracle"], 7), flush=True)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(8391)
        model = model.double()
        check = torch.randn(7, 2, dtype=torch.float64)
        ad = {"forward": directional_check(model, check), "inverse": directional_check(model, check, -1)}
    assert max(max(deltas.values()) for deltas in ad.values()) < 2e-8, ad
    result = {}
    for label in ("curved_teacher", "raw_teacher"):
        for objective in ("paired", "density"):
            runs = [r for r in rows if (r["teacher"], r["objective"]) == (label, objective)]
            summary = {k: {"mean": float(np.mean([r[k] for r in runs])), "seed_sd": float(np.std([r[k] for r in runs], ddof=1))}
                       for k in ("learned_gauge", "excess_vs_oracle", "forward_rmse", "inverse_rmse")}
            for comparison in ("signed_curved", "signed_raw"):
                summary[f"{comparison}_excess_vs_oracle"] = references[f"{label}/{objective}/{comparison}"]["excess_vs_oracle"]
            result[f"{label}/{objective}"] = summary
    output = {"config": CONFIG, "gauge_initialized_at": 0.0, "rows": rows, "summary": result,
              "autodiff_vs_fd_including_gauge": ad}
    OUTPUT.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    run()
