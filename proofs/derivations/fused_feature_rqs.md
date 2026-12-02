# First-order fused rational-quadratic feature splines

The optional kernel evaluates the shared feature spline on an array of shape \(D\times K\), using one width, height and derivative table per feature. It uses the same bounded interval, right-bin convention, identity tails and scalar inverse as the native PyTorch feature shell. The kernel changes how the established rational-quadratic spline is evaluated. [Original Neural Spline Flows](https://arxiv.org/abs/1906.04032) · [Native implementation](../../src/architectures/spline_transport.py) · [Optional evaluator](../../src/architectures/fused_feature_rqs.py)

## Scalar formula

On the selected bin, write \(x_0,x_1\) and \(y_0,y_1\) for the knot coordinates, and \(d_0,d_1>0\) for the two derivatives. Define \(w=x_1-x_0\), \(h=y_1-y_0\), \(s=h/w\), and \(t=(x-x_0)/w\), \(c=(x_1-x)/w\). Use

\[
q=tc,\quad r=t^2+c^2,\quad
V=sr+(d_0+d_1)q,\quad
P=d_1t^2+2sq+d_0c^2,\quad
p=\frac{s t^2+d_0q}{V},\quad
\bar p=\frac{s c^2+d_1q}{V}.
\]

In exact arithmetic \(t+c=p+\bar p=1\). Evaluating both complements separately improves endpoint accuracy. The native map is \(f=y_0+hp=y_1-h\bar p\), with the shorter reconstruction chosen by whether \(t\le1/2\). Its derivative is \(m=f_x=(s/V)^2P>0\), and \(L=\log m=2\log s+\log P-2\log V\). In the inverse, choose the output bin, compute the native stable quadratic root for \(t,c\), and reconstruct \(x\) from its closer endpoint. The inverse logdet is \(-L\). The right-bin convention selects one derivative of the piecewise-defined logdet at internal knots. The gradient of an exterior state is identity and the exterior determinant and table gradients are zero.

## Analytical VJP for map and logdet

Use the local independent variables \(t,s,d_0,d_1\) for the bin polynomials, with \(c=1-t\). Their useful partials are

\[
\begin{aligned}
L_t &= [2(d_1t+s(c-t)-d_0c)]/P - 2(d_0+d_1-2s)(c-t)/V,\\
L_s &= 2/s+2q/P-2r/V,\\
L_{d_0}&=c^2/P-2q/V,\qquad L_{d_1}=t^2/P-2q/V,\\
p_s&=q(d_1t^2-d_0c^2)/V^2,\qquad
p_{d_0}=q\bar p/V,\qquad p_{d_1}=-qp/V .
\end{aligned}
\]

For example \(p_s=(t^2 V-r(s t^2+d_0q))/V^2\), which simplifies to the expression used above. This form avoids the subtraction of two nearly equal leading terms near a bin endpoint. Since \(f_t=w m\), the input derivative of \(L\) is \(L_x=L_t/w\).

Let \(g,\ell\) be the incoming cotangents on the mapped value and point logdet. In the forward direction the input cotangent is \(gm+\ell L_x\) and the weights for the table VJP are \(a=g,\ b=\ell\). In the inverse direction, \(d y=m\,d x+f_\vartheta d\vartheta\) for table parameters \(\vartheta\). Differentiating the inverse logdet along the reconstructed point gives

\[
g\,dx-\ell\,dL = (g-\ell L_x)\,dx-\ell L_\vartheta d\vartheta.
\]

Hence the inverse input cotangent is \(u=(g-\ell L_x)/m\), and the weights for the same forward table VJP are \(a=-u,\ b=-\ell\). The backward kernel needs the reconstructed within-bin fraction. Differentiating the quadratic inverse formula is unnecessary.

Set \(A_s=a h p_s+bL_s\) and \(A_t=a w m+bL_t\). At fixed \(x\), the differential of \(t=(x-x_0)/w\) induced by knot coordinates is \((-c\,dx_0-t\,dx_1)/w\), and \(ds=(dh-s\,dw)/w\). Applying these identities gives the six sparse contributions

\[
\begin{aligned}
\bar x_0&=(sA_s-cA_t)/w,&\bar x_1&=(-sA_s-tA_t)/w,\\
\bar y_0&=a\bar p-A_s/w,&\bar y_1&=ap+A_s/w,\\
\bar d_0&=a h q\bar p/V+bL_{d_0},&\bar d_1&=-a h q p/V+bL_{d_1}.
\end{aligned}
\]

The chart's width, height and derivative logits remain native inputs to the existing monotone table builders. Returning gradients to the three table arrays lets autograd apply those upstream VJPs. The custom function is first-order only. Native PyTorch remains the path for higher-order checks.

## Kernel organization and fallback

Each Triton program owns one feature and up to 128 consecutive points. Its binary search finds the last knot at or below the clipped value, capped below the final endpoint. It computes the map and point logdet in one launch. The backward program recomputes bin and fraction, differentiates them analytically, and produces the input gradient and three typed partial table arrays. It reduces per point tile by knot with masks and then uses a PyTorch sum over the tiles, avoiding per-point atomic writes to shared knot slots. Only original values and the three tables are retained for autograd. This retention concerns training, and both inference directions remain standalone.

At small bin count \(B\), the forward work is \(O(DK\log B)\), and the backward adds \(O(DKB)\) local comparisons and reductions in the current implementation. Its table scratch holds \(3D(B+1)\lceil K/128\rceil\) entries. Fusion removes repeated kernel launches and per-point intermediates. The current benchmark times eight bins and does not resolve the cost of the backward tile reduction at larger bin counts.

The wrapper dispatches nonempty feature-major NVIDIA CUDA FP32 or FP64 arrays with one aligned table per feature and at most 32 bins to the optional kernel. Non-CUDA, other dtypes, empty arrays, another table layout, or shapes beyond the kernel's 32-bit indexing or CUDA-grid bounds use the native operator. The optional module itself requires Triton to import. Native model source and checkpoints are unchanged. The fused prototype covers the feature shell's ordinary mapped-state mode. Per-pair chart-dependent tables and displacement mode use their respective native or existing kernels.

## CPU and offline checks

The CPU audit compares an independently evaluated closed-form adjoint against native Torch autodiff on 216 combinations. It spans FP32 and FP64, two through 32 bins, both directions, identity, moderate and saturated tables, internal knots, tails, and separate or mixed map and logdet cotangents. The maximum absolute-over-one-plus-reference VJP discrepancy was \(6.09\times10^{-5}\) in FP32 and \(2.07\times10^{-13}\) in FP64. Propagating the manual table gradients through the native width, height and derivative maps gave a maximum FP64 difference \(8.53\times10^{-14}\) at the original logit parameters. The CPU wrapper also reproduces native mapped and logdet tensors exactly. [CPU harness](../../experiments/feature_rqs_vjp_checks.py) · [CPU raw data](../../experiments/results/feature_rqs_vjp_checks.json)

Triton 3.4.0 generated PTX and device binaries offline for the NVIDIA sm89 target with eight bins, in both directions and both data types. The offline compilation verifies the device code is buildable for that target. [Offline harness](../../experiments/feature_rqs_offline_compile.py) · [Offline binary records](../../experiments/results/feature_rqs_offline_compile.json)

## CUDA parity and runtime

The runtime checks used PyTorch 2.11.0+cu130, CUDA 13.0 and an RTX 4050 Laptop GPU on Windows. The 72 standalone parity cases compare identical resident inputs and tables in FP32 or FP64. They cover both directions, 2–32 bins, three logit scales, mixed state and logdet cotangents, and values on and immediately beside knots and in identity tails. Maximal FP32 absolute state and point logdet differences were \(7.16\times10^{-7}\) and \(1.44\times10^{-6}\). The largest gradient discrepancy divided by one plus the absolute reference was \(8.44\times10^{-5}\), for x-knots. With saturated tables the largest absolute input gradient difference was 0.03125, at normalized discrepancy at most \(1.54\times10^{-5}\). FP64 state and logdet values matched in these fixtures and the largest normalized gradient discrepancy was \(1.54\times10^{-13}\). [CUDA parity data](../../experiments/results/benchmark_fused_feature_rqs_cuda_20261202T205014Z.json)

Standalone timing used FP32 and fixed \(D\times K\) arrays of \(16\times3136\), \(16\times12544\), and \(32\times8192\), with eight bins. Timed work starts with built knot tables. It evaluates the mapped states and point logdet, with optional VJP from static cotangents. Each timed path has three warm-up calls and five bursts of six calls. Wall time is synchronized Python elapsed time per call. CUDA event spans and setup seconds are recorded separately. The generic environment metadata describes four calls per burst while the imported timing function uses six. Scalar graph replay reuses static data without a batch copy. Median captured forward or inverse speedups ranged from 6.95× to 14.30×. With the direction's VJP included they ranged from 8.79× to 14.27×. The eager timing records are also in the raw artifact.

The four-block optimizer benchmarks loaded the archived positional seed-227 checkpoints and operated on resident synthetic FP32 batches of shape \(B\times49\times16\). Both paths used fused knot construction. The comparison replaces only the ordinary shared feature spline evaluator in the optimized stack, via an instance-level override in the harness. Grouped moving-fibre evaluation, affine features, optimizer, Gaussian objective and compilation conditions match within each row. Each replay includes the device-to-device input copy and an AdamW update. Warmup and six parity updates affect temporary model copies. No checkpoint is overwritten.

| Model | Batch | Native wall / CUDA event (ms) | Fused wall / CUDA event (ms) | Wall speedup | Native / fused setup (s) |
|---|---:|---:|---:|---:|---:|
| Positional coupling | 64 | 4.025 / 4.008 | 2.569 / 2.552 | 1.57× | 0.945 / 0.096 |
| Positional grouped RQS | 64 | 11.776 / 11.756 | 10.574 / 10.555 | 1.11× | 0.506 / 0.484 |
| Positional coupling | 256 | 7.759 / 7.740 | 4.862 / 4.841 | 1.60× | 0.175 / 0.090 |
| Positional grouped RQS | 256 | 24.572 / 24.548 | 21.685 / 21.664 | 1.13× | 0.531 / 0.455 |

Across comparisons at identical parameters, including at both separately updated parameter sets, maximum differences were \(6.83\times10^{-6}\) in mapped states and \(1.84\times10^{-4}\) in full-example logdet. The initial gradient of the full likelihood objective differed by at most \(2.67\times10^{-5}\) across parameter entries. The initial benchmark attempt applied the same-weight acceptance gate after both models had already undergone separate FP32 updates. That gate rejected the grouped stack. The completed audit records both quantities separately. Over six matched-batch AdamW updates, maximum normalized objective differences were \(3.10\times10^{-6}\) and parameter differences reached \(1.56\times10^{-4}\). When comparing these independently updated stacks on a shared probe, the grouped batch-64 row reached state drift 0.0181 and full-example logdet drift 0.0782. Evaluating either of the weight sets with both kernels kept the same-weight forward and inverse differences small. The microbenchmark establishes short-scope kernel parity and timing under these conditions. It leaves optimizer-trajectory sensitivity and longer-run likelihood equivalence unresolved.

Reproduce the CPU and offline checks with \(\texttt{python -m experiments.feature_rqs_vjp_checks}\) and \(\texttt{python -m experiments.feature_rqs_offline_compile}\). Run \(\texttt{python -m experiments.benchmark_fused_feature_rqs}\) for the CUDA measurements with the local positional seed-227 checkpoints. The results describe one device, synthetic resident inputs and short optimizer probes. They do not measure memory peaks, full preprocessing, a newly trained model, or throughput at a matched held-out likelihood. [CUDA harness](../../experiments/benchmark_fused_feature_rqs.py) · [All timing bursts and trajectories](../../experiments/results/benchmark_fused_feature_rqs_cuda_20261202T205014Z.json)
