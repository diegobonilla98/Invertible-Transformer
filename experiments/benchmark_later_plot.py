from experiments.benchmark_plot import ROOT, render


COLORS = {
    "relative_linear_static": "#236754",
    "relative_softmax_static": "#cf6b1a",
    "relative_linear_sorted": "#a83855",
    "projective_pair": "#176fc4",
    "spectral_torus_premix": "#7955a1",
    "ordinary_sdpa": "#283747",
}
LABELS = {
    "relative_linear_static": "Relative static (linear)",
    "relative_softmax_static": "Relative static (softmax)",
    "relative_linear_sorted": "Relative sorted (linear)",
    "projective_pair": "Projective pair (linear)",
    "spectral_torus_premix": "SpectralTorus (premix)",
    "ordinary_sdpa": "Ordinary SDPA",
}


def main():
    source = sorted(path for path in (ROOT / "results").glob("benchmark_later_cuda_*.json")
                    if not path.stem.endswith("_numerics"))[-1]
    output = render(source, COLORS, LABELS, ("ordinary_sdpa",))
    print(output)


if __name__ == "__main__":
    main()
