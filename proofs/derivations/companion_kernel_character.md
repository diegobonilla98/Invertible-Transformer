# Fused companion character action

The optional companion character evaluator packs each width-four chart row as two complex planes. It retains the original guarded radius profiles, per-plane bounded readout, determinant and displacement. The optimized geometries are mixed sum and difference characters and independent doubled phases, each at order one or two. The disk-rotation control uses its original implementation.

## Algebraic directions

Write the two normalized phases as \(u_0,u_1\). The mixed character map is \((u_0u_1,u_0\bar u_1)\). The independent map takes \((u_0^2,u_1^2)\). Squaring these characters gives the order-two case. For each character with center \(c\) and value \(h\), form \(w=\bar c h\). The lifted relative rotation is

\[
r=\frac{1+\overline w}{\sqrt{1+2\operatorname{Re}(w)+|w|^2}} .
\]

In the order-two case use the principal half-turn
\[
r'_{\mathrm{Re}}=\sqrt{(1+\operatorname{Re}r)/2},\qquad
r'_{\mathrm{Im}}=\operatorname{Im}r/(2r'_{\mathrm{Re}}).
\]

The guard keeps \(|w|\) below one. This chooses the branch continuously, including at the identity. Mixed geometry combines the two lifted rotations with the same product and conjugate-product map. The original PyTorch action already uses these algebraic directions. Fusion groups them within two generic complex products and avoids materializing phases in intermediate tensors.

For plane rotation factor \(d\), compute the displacement by multiplying the input plane by
\[
\left(-\frac{(\operatorname{Im}d)^2}{1+\operatorname{Re}d},\ \operatorname{Im}d\right).
\]
This is \(d-1\) on the unit circle and keeps the small real displacement accurate near identity. The summed log determinant uses the two terms \(\log(1-|w|^2)-\log(1+2\operatorname{Re}w+|w|^2)\), with the original log1p forms.

## Reverse sweep

Under the real inner product on complex vectors, multiplication \(y=ab\) sends a cotangent \(g\) to \((g\bar b,g\bar a)\). For \(y=a\bar b\) the pair is \((gb,\bar g a)\). Squaring sends a cotangent \(g\) to \(2g\bar a\). These operations cover the characters and both lifts. In the half-turn branch, the root formula gives

\[
\bar r_{\mathrm{Im}}=\frac{\bar r'_{\mathrm{Im}}}{2r'_{\mathrm{Re}}},
\qquad
\bar r_{\mathrm{Re}}=
\frac{\bar r'_{\mathrm{Re}}-\bar r_{\mathrm{Im}}\operatorname{Im}r/r'_{\mathrm{Re}}}{4r'_{\mathrm{Re}}}.
\]

For a normalized vector \(r=v/\|v\|\), the real pullback is \((\bar r-r\langle r,\bar r\rangle)/\|v\|\). Apply this to \(v=1+\overline w\) and conjugate the result when propagating to \(w\). The logdet cotangent contributes

\[
-2\bar \ell\left[\frac{w}{1-|w|^2}
+\frac{1+w}{1+2\operatorname{Re}w+|w|^2}\right].
\]

Each phase plane normalization uses the same vector pullback on nonzero radii, and the original identity branch at zero. Let \(q\) be a squared radius, \(s\) the normalized softener constant and \(p=(1-q)_+\). The radius profile is \(p^2 q/(q+s)\) divided by its fixed peak. Its derivative before peak normalization is \(-2pq/(q+s)+p^2 s/(q+s)^2\). The plane cotangents include this derivative and the product of the two profiles. The parameter pullback includes the normalization \((1+\|\tanh\theta\|^2)^{-1/2}\), as in the spherical companion. The executable CPU analysis writes the same adjoint in independent PyTorch complex arithmetic and compares it against native autograd.

## Evidence and scope

Across both directions and four geometry/order configurations, the FP64 complex adjoint agrees with the native input VJP to \(5.33\times10^{-15}\), parameter VJP to \(5.56\times10^{-16}\), and guard VJP to \(5.83\times10^{-16}\). Fixtures include a single zero plane, a complete zero row, a ball seam and a large ineligible row. Offline compilation generated all 16 sm_89 combinations of geometry, order, precision and kernel entry. The CUDA evaluator is opt-in and supports first derivatives. CPU and unsupported layouts use the native function, including broadcast readouts. [Prototype](../../src/candidates/companion_kernel_character.py) · [Executable checks](../../experiments/companion_kernel_character_checks.py) · [Expanded CPU and compiler evidence](../../experiments/results/companion_kernel_character_cpu_20261203T034249Z.json)

The RTX 4050 Laptop GPU audit exercised FP32 and FP64, both directions, and all four configurations at 6,144 width-four rows. FP32 maximum absolute native-to-fused discrepancies were \(7.46\times10^{-8}\) for the displacement, \(5.97\times10^{-7}\) for logdet, \(9.54\times10^{-6}\) for input VJPs, \(8.35\times10^{-7}\) for parameter VJPs and \(1.44\times10^{-6}\) for guard VJPs. The maximum state closure across both independent round trips was \(1.79\times10^{-7}\) in FP32 and \(1.95\times10^{-16}\) in FP64. Mixed order one also passed separate displacement-only and logdet-only backward paths. Captured local forward or inverse with VJP showed median speedups from 15.28× to 21.67×. The forward-only bursts were more variable, including some slow native and fused bursts near the start of those timing groups. [CUDA row parity, round trips and timing bursts](../../experiments/results/companion_kernel_character_cuda_20261203T034409Z.json)

The four-block mixed-character optimizer with the existing anisotropic terminal density and fused spline backend was timed at \(64\times49\times16\) on fixed synthetic inputs. At the same initial weights, only the mixed character evaluator was substituted. Median CUDA Graph update time decreased from 5.718 to 4.103 ms, a reduction of 28.25%. The seven native bursts were 5.617–5.820 ms, and the fused bursts were 4.024–4.210 ms. The full-model normalized logdet and parameter-gradient discrepancies were at most \(1.17\times10^{-7}\) and \(7.65\times10^{-8}\). The maximum difference over the first 12 optimizer losses was \(5.13\times10^{-6}\). This measures the complete captured computation on the fixed synthetic batch after setup. Data preprocessing and equal-time held likelihood are separate experiments. [Full optimizer evidence](../../experiments/results/companion_kernel_character_cuda_20261203T034436Z.json)

Select CUDA checks by setting the runner's `DEVICE` variable to `"cuda"`. Set `FULL_OPTIMIZER=True` to include the full mixed-character optimizer comparison. Setting `MODES=()` while enabling the optimizer runs only that comparison.
