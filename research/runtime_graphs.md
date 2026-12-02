# CUDA graph replay and fused spline knots

The two microbenchmarks isolate training-update overhead after preprocessing. Fixed-shape CUDA graph replay accelerated both four-block flows. The optional Triton knot builder also accelerated three of four captured positional workloads. The 2.4% median difference for positional coupling at batch 256 fell within overlapping timing ranges.

## What was measured

Both experiments used FP32 models, PyTorch 2.11.0+cu130, CUDA 13.0 and an NVIDIA GeForce RTX 4050 Laptop GPU with 6140.5 MiB on Windows build 26300. The recorded FP32 matrix multiplication precision was highest. Each example had 49 tokens and 16 features per token. Batch sizes were 64 and 256. Each row used a seed-227 trained checkpoint and synthetic Gaussian tensors already resident on the GPU. The graph study loaded the nonpositional spline coupling and grouped RQS checkpoints. The fusion study loaded the corresponding positional variants and compared two graphs of each identical checkpoint.

An update evaluates the Gaussian flow objective with its analytical log-determinant, averages per example and divides by 784 coordinates. It then backpropagates, clips the global gradient norm to 8, and applies AdamW with learning rate \(10^{-3}\), weight decay \(10^{-4}\), and \(\texttt{capturable=True}\) in both eager and replay paths. The replay path copies each batch into a static input buffer before launch. Setup times measure optimizer construction, buffer allocation, three eager state-initialization updates on a side stream, restoration of starting parameters and zeroed AdamW state, capture of forward, backward and optimizer operations with private gradient buffers, and a final synchronization. Setup excludes checkpoint loading and precedes timed replay. The fusion harness runs knot and flow parity before timing, so its setup measurements are from a warmed kernel cache. [Implementation](../experiments/captured_flow_update.py) · [PyTorch CUDA graph semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-graphs)

Each timed path executes three untimed warm-up updates and five bursts of six updates. Within a path, the timing loop reuses a fixed input batch and advances the optimizer each call. Wall time is the synchronized Python timer for a burst divided by six. CUDA event time is the elapsed stream interval divided by six and can include periods when the GPU is waiting for eager submission. Each entry below reports medians of the five bursts. The generic environment metadata says four calls per burst. The benchmark-specific loop uses six. [Timing harness](../experiments/benchmark_captured_training.py)

## Graph replay against eager updates

| Model | Batch | Eager wall / CUDA event (ms) | Replay wall / CUDA event (ms) | Wall speedup | Capture setup (s) |
|---|---:|---:|---:|---:|---:|
| Spline coupling | 64 | 63.217 / 63.203 | 4.122 / 4.100 | 15.34× | 1.072 |
| Grouped RQS | 64 | 238.471 / 238.460 | 15.782 / 15.748 | 15.11× | 1.143 |
| Spline coupling | 256 | 61.545 / 61.531 | 11.986 / 11.962 | 5.13× | 0.269 |
| Grouped RQS | 256 | 244.012 / 243.997 | 39.579 / 39.552 | 6.17× | 0.952 |

Optimizer parity starts both paths from the same parameters and fresh AdamW state and verifies six updates on distinct shared batches. Every captured optimizer step counter reached six. Across all four configurations and all six checks, the largest loss difference was \(4.77\times10^{-7}\) and the largest raw parameter difference was \(1.20\times10^{-4}\). Excluding the coupling's shared softmax key bias, the largest parameter difference was \(9.50\times10^{-6}\). That bias adds \(q_i^\top b_K\), up to a common scale, to every key score for query \(i\), so its contribution cancels from the exact softmax. The raw comparison includes this numerically weakly identified direction. These checks cover loss, parameters and counters over six updates. [All timing bursts and optimizer checks](../experiments/results/benchmark_captured_training_cuda_20261202T194609Z.json) · [Coupling implementation](../src/baselines/coupling.py)

Under replay, grouped RQS took 3.83× the coupling wall time at batch 64 and 3.30× at batch 256. End-to-end positional density runs have a separate protocol whose training time includes data preparation, with capture setup measured separately and evaluation run eagerly. [Positional density protocol](positional_spline_protocol.md)

## Optional fused knot builder

For a row with \(B\) bins and fixed positive bound \(L\), let \(t_j=\tanh(x_j/3)\), \(z_j=3t_j\), and \(\ell_j=gz_j\) with optional row gate \(g\) and \(g=1\) if absent. Define \(p=\operatorname{softmax}(\ell)\) and \(\phi_j=0.84p_j+0.16/B\). Native FP32 and FP64 and the optional kernel all evaluate the same real-valued law

\[
K_0=-L,\qquad K_B=L,\qquad K_i=L\left(2\sum_{j=0}^{i-1}\phi_j-1\right),\quad 1\le i<B.
\]

For incoming knot cotangent \(d_i\), the derivative of the prefix sum sends \(1.68L d_i\) to each \(p_j\) with \(j<i\). Endpoints are constant. The following reverse sum followed by the softmax and tanh adjoints yields the first-order VJP

\[
s_j=1.68L\sum_{i=j+1}^{B-1}d_i,\qquad
\overline{\ell}_j=p_j\left(s_j-\sum_k p_k s_k\right),\qquad
\overline{x}_j=g(1-t_j^2)\overline{\ell}_j,\qquad
\overline{g}=\sum_j z_j\overline{\ell}_j.
\]

The wrapper expands a broadcast gate across rows outside the custom function, so PyTorch sums \(\overline g\) back to its original shape. The kernel uses 32-row tiles, a power-of-two bin tile with masks, max-shifted softmax, and a single prefix scan for knot construction. The backward pass recomputes probabilities and uses a reverse scan and row reductions. The builder is opt-in and accepts nonempty CUDA FP32 and FP64 tensors, with native fallback for other inputs. The custom backward supports first derivatives. Native Torch retains higher-order differentiation for audits that need it. The optimization replaces only knot construction and its adjoint in the feature and grouped moving-fibre splines. The spline evaluation, inverse formula and log-determinant remain those of the native model. [Native builder](../src/architectures/spline_transport.py) · [Optional Triton builder](../src/architectures/fused_spline_knots.py)

| Positional model | Batch | Native wall / CUDA event (ms) | Fused wall / CUDA event (ms) | Wall speedup | Native / fused setup (s) |
|---|---:|---:|---:|---:|---:|
| Coupling | 64 | 5.686 / 5.666 | 3.573 / 3.551 | 1.59× | 1.488 / 0.475 |
| Grouped RQS | 64 | 16.622 / 16.602 | 12.630 / 12.610 | 1.32× | 0.561 / 0.788 |
| Coupling | 256 | 8.469 / 8.446 | 8.270 / 8.252 | 1.02× | 0.170 / 0.153 |
| Grouped RQS | 256 | 41.975 / 41.953 | 25.732 / 25.713 | 1.63× | 0.536 / 0.497 |

In the positional coupling batch-256 row, the five native bursts spanned 8.325–8.632 ms per update and the fused bursts spanned 7.905–8.455 ms. The two tables use different model variants and checkpoints, so speedups apply within rows of each table. [All timing bursts and setup times](../experiments/results/benchmark_fused_knots_cuda_20261202T195217Z.json)

Scalar parity checks used rows of 4, 7, 8 and 16 bins in tensors of shape \(2\times5\times37\times B\) with and without a gate of shape \(5\times37\times1\). With random upstream knot covectors, maximum knot and VJP differences were \(1.43\times10^{-6}\) and \(3.70\times10^{-6}\) in FP32, and \(2.66\times10^{-15}\) and \(6.22\times10^{-15}\) against native FP64. For the FP32 four-block models, maxima across all rows were \(1.87\times10^{-5}\) for forward outputs, \(3.23\times10^{-5}\) for inverse outputs on independently supplied states, and \(4.58\times10^{-5}\) for the fused round trip. Forward and inverse log-determinant differences were \(1.53\times10^{-4}\) and \(6.10\times10^{-4}\) per full example, with fused round-trip log-determinant closure \(4.43\times10^{-4}\). The largest matched loss discrepancy during six updates was \(2.86\times10^{-6}\). Fused update parity records losses only. [Scalar and model parity](../experiments/results/benchmark_fused_knots_cuda_20261202T195217Z.json)

## Reproduction and scope

Run \(\texttt{python -m experiments.benchmark_captured_training}\) and \(\texttt{python -m experiments.benchmark_fused_knots}\) from the repository with CUDA PyTorch, plus Triton for the second command. The first loads the seed-227 checkpoints from the [Gram lift](../experiments/stage_d_gram_lift.py) and [grouped fibres](../experiments/stage_d_grouped_fibre.py) studies. The second loads the positional seed-227 checkpoints from the [positional spline study](../experiments/stage_d_positional_spline.py). These checkpoints are local generated files. The benchmark writes timestamped records under \(\texttt{experiments/results}\).

The latency evidence covers two static FP32 shapes, one GPU, four blocks and short optimizer trajectories. A new shape requires a compatible graph and its own setup. Neither benchmark measured preprocessing, peak memory, reduced-precision training or long-run likelihood parity. FP64 evidence covers the knot operation and its VJP only. Capture and fusion change execution overhead and floating-point reduction order, with the FIT architecture and real-arithmetic likelihood fixed within each comparison.

## Fused bounded quadratic pair charts

For table width \(B-1\), let \(d=2L/B\) be bin width and \(p=(x+L)/d\). Interior deviations \(v_j\) are the centered tanh responses times the scalar guard and slope cap. With \(\varphi_j(p)=(1-|p-j|)_+\) and \(H_j(p)=\int_0^p\varphi_j(u)\,du\), the map is

\[
f(x)=x+d\sum_j v_jH_j(p),\qquad f'(x)=1+\sum_j v_j\varphi_j(p).
\]

In the inverse, transformed bin boundaries are the original knots plus these integrated deviations evaluated at integer \(p\). The fused kernel finds the bin in parallel across the small table and applies the same stable quadratic root. The loaded forward branch uses the corresponding input bin directly. Let \(\ell=\log f'\) and \(A,B_\ell\) be cotangents on displacement and logdet. The contribution to the table VJP for forward displacement is \(A dH_j+B_\ell\varphi_j/f'\). For inverse displacement it is \((-A/f'+B_\ell f''/(f')^2)dH_j-B_\ell\varphi_j/f'\). The input VJP uses \(f'-1\) and \(f''/f'\) forward, and \(1/f'-1\) and \(-f''/(f')^2\) inverse. A final adjoint subtracts the mean table cotangent before the tanh derivative, accounting for centered responses. Gates expand under PyTorch broadcast so their gradients sum over chart coordinates. Tails are identity. At exact knot boundaries the derivative of the log slope can depend on the selected one-sided bin. The custom evaluator is opt-in and first-order only.

The bounded quadratic parity suite covered FP32 and FP64, six bin counts, normal and saturated tables, and both directions with broadcast gates. Max state-displacement and logdet discrepancies were \(1.05\cdot10^{-7}\) and \(1.64\cdot10^{-6}\). The largest value VJP discrepancy was \(6.49\cdot10^{-5}\) near stronger slope variation. Captured full optimizer steps for the pure pair-polar stack fell from 8.372 to 6.314 ms at batch 64, length 49, and from 20.244 to 14.577 ms at batch 256. At batch eight and length 1,024 they fell from 14.988 to 11.619 ms. The corresponding spectral hybrid speedups were smaller. [Implementation](../src/architectures/fused_quadratic_spline.py) · [Raw parity and timings](../experiments/results/benchmark_fused_quadratic_cuda_20261202T202941Z.json)

The optional parallel rational-quadratic feature evaluator is separate. Its full analytic VJP and matched-weight/optimizer-trajectory benchmarks are recorded in the dedicated derivation. Density cohorts in this cycle used the fused quadratic pair chart and previously fused RQS knot construction, with native pointwise RQS evaluation. [Feature RQS derivation and benchmark](../proofs/derivations/fused_feature_rqs.md)
