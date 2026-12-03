from pathlib import Path

import torch

from experiments import query_specific_station_routing as routing


OUTPUT = Path(__file__).parent / "results" / "query_specific_station_routing_untied.json"


class UntiedRoutes(routing.RouteModel):
    def __init__(self, mode):
        super().__init__(mode)
        torch.nn.init.orthogonal_(self.key.weight)


def main():
    torch.set_num_threads(3)
    panel, center, dispersion, mask_sha = routing.station_split()
    examples, _ = routing.assemble_examples(*panel[0], center, dispersion, routing.TRAIN_WIDTH, routing.TRAIN_PER_MONTH, 53201)
    dev = {slots: routing.assemble_examples(*panel[1], center, dispersion, slots, routing.DEV_PER_MONTH, 53209 + slots)
           for slots in routing.EVAL_WIDTHS}
    results = []
    for seed in routing.SEEDS:
        initial = []
        for mode in ("joint", "pooled"):
            model, digest = routing.fit(mode, seed, examples, factory=UntiedRoutes)
            initial.append(digest)
            metrics = {str(slots): routing.evaluate(model, *part) for slots, part in dev.items()}
            results.append({"mode": mode, "seed": seed, "initialization_sha256": digest, "metrics": metrics})
            print(seed, mode, {slots: values["routing_rmse"] for slots, values in metrics.items()}, flush=True)
        assert len(set(initial)) == 1
    routing.station.write(OUTPUT, {"initial_query_and_key_projections_independent": True, "steps": routing.STEPS,
                                   "training_seed": list(routing.SEEDS), "source_receipt_sha256": mask_sha, "runs": results})
    print(OUTPUT, flush=True)


if __name__ == "__main__":
    main()
