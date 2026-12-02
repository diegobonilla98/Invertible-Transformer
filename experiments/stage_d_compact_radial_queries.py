from functools import partial

from experiments.stage_d_compact_radial import TIME_CONFIG as BASE_CONFIG
from experiments.stage_d_compact_radial import build_model as radial_model
from experiments.stage_d_compact_radial import build_radial_primitive
from experiments.stage_d_gram_lift import ROOT, run
from src.candidates.compact_pair_radial import CompactPairRadialTransport


UPDATE_OUTPUT = ROOT / "stage_d_compact_radial_queries_update_v1"
TIME_OUTPUT = ROOT / "stage_d_compact_radial_queries_time_v1"
TIME_CONFIG = {**BASE_CONFIG, "models": ["full_query", "mean_query", "static_chart"], "seeds": [859, 877, 883]}
UPDATE_CONFIG = {key: value for key, value in TIME_CONFIG.items() if key != "wall_time_seconds"} | {"steps": 1000}


class StaticRadialChart(CompactPairRadialTransport):
    def __init__(self, *values, **settings):
        super().__init__(*values, **settings)
        del self.project
        del self.readout

    def _tables(self, signature):
        return self.base_table.to(signature).expand(*signature.shape[:-1], self.features, self.bins - 1)


def build_model(name):
    options = {"full_query": {}, "mean_query": {"mean_query": True}, "static_chart": {"chart": StaticRadialChart}}
    return radial_model("radial_only", radial_factory=partial(build_radial_primitive, **options[name]))


def main():
    for name in TIME_CONFIG["models"]:
        print(f"{name} {sum(p.numel() for p in build_model(name).parameters()):,} parameters", flush=True)
    run(UPDATE_CONFIG, UPDATE_OUTPUT, build_model)
    run(TIME_CONFIG, TIME_OUTPUT, build_model)


if __name__ == "__main__":
    main()
