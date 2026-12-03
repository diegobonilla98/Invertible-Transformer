# Fused companion angular action

The optional kernel evaluates the same guarded Euclidean companion action as the original PyTorch implementation. It consumes Cartesian chart rows, their signed readout parameters and the per-row guards. The surrounding attention, spline, frame, feature transformations and state dictionary stay as defined by the original flow. Forward and inverse use the same local kernel with opposite signed strength. Strides are explicit for up to three leading row axes, avoiding a required contiguous copy of the transposed chart or the sliced readout.

## Row equations and exact adjoint

For an eligible row let \(x\) be its Cartesian value. The eligibility test is treated as locally constant, as in the original implementation. Ineligible rows use \(x=0\) and yield zero displacement and determinant contribution. Define

\[
r=x^\top x,\quad h=(1-r)_+,\quad p=h^2,\quad
t=\tanh\theta,\quad n=(1+t^\top t)^{-1/2},\quad u=nt,
\]

\[
k=\xi p g,\quad w=ku,\quad e=x^\top w,\quad j=w^\top w,\quad s=rj.
\]

Here \(g\) is the supplied guard and \(\xi=\pm0.45/(16/(25\sqrt5))\) has the sign of the desired direction. The native action uses

\[
D=1+2e+s,\quad N=rw(1+e)-(e+s)x,\qquad
\Delta=2N/D,\quad \ell=(d-1)[\log(1-s)-\log D].
\]

Let \(A\) be the displacement cotangent, \(B\) the logdet cotangent, and \(b=(d-1)B\). The reverse sweep is

\[
\begin{aligned}
\bar N&=2A/D,&
\bar D&=-(A^\top\Delta+b)/D,\\
\bar e&=2\bar D+r\bar N^\top w-\bar N^\top x,&
\bar s&=\bar D-b/(1-s)-\bar N^\top x,\\
\bar r&=(1+e)\bar N^\top w+j\bar s,&
\bar w&=r(1+e)\bar N+\bar e x+2r\bar s w,\\
\bar k&=\bar w^\top u,&\bar g&=\xi p\bar k,\\
\bar r&\leftarrow\bar r-2h\xi g\bar k,&
\bar x&=-(e+s)\bar N+\bar e w+2\bar r x.
\end{aligned}
\]

The last line propagates through the shell profile on eligible rows. At the seam \(r=1\) this derivative contribution vanishes. The center pullback uses \(\bar u=k\bar w\) and

\[
\bar\theta=n[\bar u-u(u^\top\bar u)]\odot(1-t^2).
\]

The kernel recomputes these small row quantities during backward, writes all three cotangents and returns zero state cotangents for ineligible rows. It retains the original log1p forms. Thin GPU record tiles use one fused kernel in each direction and one fused reverse kernel for either direction. The PyTorch wrapper uses the original code on CPU, unsupported layouts or dtypes, and functorch transforms. The opt-in Triton backward supports first derivatives.

## Prelaunch evidence and target

On CPU FP64, the explicit adjoint agrees with independent PyTorch autodiff to \(2.22\times10^{-15}\) absolute across inputs, readout parameters and the guard, in both directions. Fixtures include zero rows, an exact ball seam, very large masked rows and a zero guard. Offline compilation produced sm_89 FP32 and FP64 cubins for forward and backward. This establishes host compilation for the target architecture. The isolated action produced 46 forward and 88 backward ATen dispatches. The counts include aliases and are distinct from launched GPU kernels. [CPU and compiler evidence](../../experiments/results/companion_kernel_cpu_20261203T033109Z.json)

The original Fashion-MNIST study executes 6,144 width-four chart rows per block at batch 64 and length 49. Its average angular and scalar-anchor update counts at ten seconds were approximately 2,005 and 2,312. Matching that throughput corresponds to reducing \(10/2005-10/2312\) seconds, about 0.662 ms per complete update or 166 microseconds per block. Fusion removes several materialized intermediate arrays as well as dispatches, so the cost difference is plausible, and it depends on fixed-shape CUDA Graph timing of the complete optimizer. The paired harness uses the same model weights and synthetic input for native and fused paths and checks outputs, determinants, input and parameter VJPs, and a 12-update loss checksum before timing. Use the module variable `DEVICE` to select measured CPU or CUDA. [Original matched-budget result](../../research/ball_companion_image_results.md) · [Executable benchmark](../../experiments/companion_kernel_checks.py)

## Measured RTX 4050 result

The original row shape was measured under CUDA Graph replay on December 3, 2026. Both directions include the determinant. The median forward declined from 58.96 to 12.03 μs and the inverse from 58.93 to 13.24 μs, gains of 4.90× and 4.45×. Including the output and logdet VJPs, the two directions declined from 189.98 to 18.71 μs and from 178.82 to 18.66 μs. This isolates 6,144 rows at width four with strided readout inputs.

The entire four-block optimizer on synthetic input at \(64\times49\times16\) declined from 4.613 to 4.085 ms, a reduction of 11.44% and a speedup of 1.129×. All seven interleaved paired bursts favored the fused path. Both model variants already use the same fused quadratic spline backend and hold the surrounding model and data fixed. The observed 0.528 ms optimizer saving is less than the approximate 0.662 ms deficit between the earlier angular and scalar-anchor cohorts. The kernel comparison used synthetic captured updates after setup. An equal-time likelihood comparison needs a separately measured fit with preprocessing and data loading.

At the same row shape, maximum absolute input VJP errors were \(2.87\times10^{-6}\) in FP32 and \(7.11\times10^{-15}\) in FP64. Full-model normalized maxima across both directions were \(1.01\times10^{-8}\) for state, \(3.93\times10^{-7}\) for determinant, and \(8.68\times10^{-8}\) for parameter VJPs. The maximum difference over the first 12 optimizer losses was \(1.01\times10^{-5}\). Future execution can select the opt-in subclass without changing any registered model source. [CUDA parity, timings and burst ranges](../../experiments/results/companion_kernel_cuda_20261203T033438Z.json)
