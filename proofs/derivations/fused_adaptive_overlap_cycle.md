# Fused positive-channel cycle reduction

The optimized layer preserves the radius guard, quotient update, state inverse, and exact change-of-variables determinant of the adaptive cycle. It replaces only the direct solve used to turn quotient shifts into plane rotations. The original implementation and archived Stage B experiment remain unchanged. The optional module uses Triton on CUDA FP32 solver tensors and falls back to native Torch for CPU and other solver dtypes. Its first-order VJP uses the fused tape below. Requests for higher derivatives use the native differentiable solve. [Baseline transform and proof](adaptive_overlap_cycle.md) · [Fused implementation](../../src/candidates/fused_adaptive_overlap_cycle.py)

## Forward and reverse arithmetic

Store each edge as the logarithms of two positive channels and each vertex as the logarithm of its positive diagonal margin. A Triton program handles a block of retained vertices. Its registers hold the two adjacent eliminated rows, and its outputs are the new positive channels, margin, normalized right hand side and three expansion coefficients. There is one kernel per reduction level. A separate two-vertex kernel combines the final parallel edges. A second sequence of kernels expands the solution back to the original length. Odd lengths retain one direct wrap edge at each reduction where needed. Every step uses the positive formulas in the native derivation. Log-sum-exp and normalized coefficients preserve the same numerical representation of small diagonal margins.

The training path saves the reduction inputs and expansion coefficients along the dyadic tape. For \(y_{2j}=x_j\) and \(y_{2j+1}=u_j-b_jx_j-c_jx_{j+1}\), the expansion VJP is

\[
\bar x_j=\bar y_{2j}-b_j\bar y_{2j+1}-c_{j-1}\bar y_{2j-1},\qquad
(\bar u_j,\bar b_j,\bar c_j)=\bar y_{2j+1}(1,-x_j,-x_{j+1}).
\]

A term for an absent odd vertex is zero. After traversing these expansion adjoints, the two-vertex base case uses the ordinary Torch VJP of the positive formulas. Reverse reduction differentiates the local Schur values and their saved coefficients. For \(s=\log(e^a+e^b)\), it uses partials \(e^{a-s}\) and \(e^{b-s}\). For a ratio factor of the form \(e^{v-s}\), the derivative multiplies the same normalized factor. This is the chain rule on the positive representation, with no adjoint solve in the original coordinates. Each retained row emits its local contributions. A merge kernel adds the contributions of neighboring retained rows, including the correct wrap rule for odd lengths. It uses no atomic additions. Both directions and the first-order VJP use \(O(BH)\) arithmetic and auxiliary storage and \(O(\log H)\) structured stages for \(B\) examples and \(H\) heads. The saved training tape does not enter the standalone inverse.

## Why the implicit adjoint was replaced

An initial implementation differentiated \(C\lambda=m\odot t\) via the algebraically exact adjoint \(C\xi=g\). Its channel VJPs contain sums and differences such as
\[
\bar p_i=-e^{p_i}(\xi_i+\xi_{i+1})(\lambda_i+\lambda_{i+1}),
\]
where \(p_i\) is the logged positive channel on edge \(i\). Normalizing the adjoint right hand side and solving in FP64 does not restore small differences between large nearly cancelling components of \(\xi\). A reproducible CPU emulation of that VJP on length 259 with mixed \(10^{35}\) radial scaling produced a normalized input-gradient discrepancy of \(2.10\times10^3\), even though all results were finite. The VJP in the default fused implementation reverses the positive elimination tape and avoids this failure mode. The original implicit experiment remains a separate control. [Local audit runner](../../experiments/fused_cycle_vjp_local_checks.py) · [Cancellation fixture and local derivative results](../../experiments/results/fused_cycle_vjp_local_checks.json) · [Implicit CUDA timing](../../experiments/results/benchmark_fused_adaptive_overlap_cycle_v1.json)

For the local Schur reverse, a CPU harness executes the same algebra with vectorized Torch operators and compares each input derivative with an independent autograd expression. The maximum normalized discrepancy for an artificial log-parameter span of 1,500 was \(1.11\times10^{-13}\) in FP64 and \(5.13\times10^{-5}\) in FP32. The CUDA end-to-end checks covered six lengths, two directions, exact zeros, ragged 129-head cycles, and mixed/per-bank/full \(10^{35}\) radius scaling. Against the original FP32 layer, the maxima were \(9.18\times10^{-8}\) for normalized state error, \(2.55\times10^{-8}\) for input VJP error, and \(1.40\times10^{-8}\) for parameter VJP error, with equal returned log-determinants in those checks. These are finite audits. They do not prove a global relative-rounding bound for the fused arithmetic. [Stable-tape benchmark and parity runner](../../experiments/benchmark_fused_adaptive_overlap_cycle_tape.py) · [Raw parity](../../experiments/results/benchmark_fused_adaptive_overlap_cycle_tape_v2.json)

## CUDA capture and measured costs

Graph recording initially failed on the archived layer's two host-created conjugation-sign constants. A nonpersistent device buffer supplies the same literal tensor during capture without changing the archived source. The capture wrapper stages fresh inputs before replay and returns copied outputs. Both directions also capture the VJP using the existing graph infrastructure. The benchmark checks replay at the initial and negated states and observed equal state, log-determinant and VJP values for these probes. Capture covers the tested fixed shapes and streams. [Capture wrapper](../../src/architectures/captured_phase_graph.py) · [Benchmark helper](../../experiments/benchmark_fused_adaptive_overlap_cycle.py)

On the RTX 4050 Laptop GPU, median speedups of the stable fused solver over the original adaptive implementation across four shapes were **3.24× forward, 3.06× inverse, 3.74× forward plus backward, and 3.28× inverse plus backward** in eager execution. Under capture the respective speedups were **5.01×, 4.79×, 3.14× and 2.83×**. Against the matched fixed layer under capture, the adaptive fused implementation took **1.54×, 1.49×, 1.41× and 1.48×** its wall time for those operations.

- At one batch item, 8,192 tokens and feature width two, captured forward took 2.976 ms native adaptive, **0.443 ms fused adaptive** and 0.278 ms fixed. Forward plus backward took 9.296, **2.204**, and 1.566 ms respectively.
- At batch four, 1,024 tokens and feature width 16, captured forward took 3.314, **0.693**, and 0.658 ms. Forward plus backward took 8.055, **2.573**, and 2.403 ms. Eager backward peak live allocation above resident inputs and models was 16.27, **12.85**, and 12.02 MiB.

Graph setup was excluded from replay timings. Preparing both directions and their VJPs retained about 34.6–37.0 MiB of live PyTorch allocations across these shapes in all three variants. Reported speedups are ratios of shape-level wall-time medians. These timings cover one device, standalone layers and a synthetic state/log-determinant objective. They do not measure throughput for a deep density model, retraining in the new path, GPU transfer costs, or optimizer updates. [All timings, setup costs, and allocator measurements](../../experiments/results/benchmark_fused_adaptive_overlap_cycle_tape_v2.json)
