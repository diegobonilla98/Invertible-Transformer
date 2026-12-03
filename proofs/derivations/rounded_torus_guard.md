# A roundoff-aware inward torus guard

The [contextual companion chart](contextual_companion_frame.md) preserves both plane radii after recovering a four-dimensional orthogonal frame. For one original coordinate let \(A,B\ge0\) be the contributions from its squared projected plane radii. Its exact full-orbit squared excursion is \(A+B+2\sqrt{AB}\). The original gate combines \(g=1-A-B\) and \(g^2-4AB\), tapering on the scales \(m\) and \(m^2\) for collar width \(m>0\). Its exact positivity test is sound. Near the cube face, the two nearly equal discriminant terms cancel at machine precision. A tiny \(m^2\) can then turn roundoff into a substantial gate. The inherited CPU counterexample triggers in native, as well as fused-fallback, evaluation. [Original counterexample](../../experiments/results/fused_contextual_frame_guard_check.json)

The optional inward gate replaces the discriminant with a smooth upper bound on the physical orbit. For machine epsilon \(\epsilon\), choose \(\eta=32\epsilon\) and \(w=\max(m,32\sqrt\epsilon)\), then put

\[
E_\eta=A+B+2\sqrt{AB+\eta^2},\qquad
g_\eta=\operatorname{smoothstep}\left(\frac{1-E_\eta-\eta}{w}\right).
\]

Use the product of those four face factors. Since \(E_\eta\ge A+B+2\sqrt{AB}\), a positive factor requires the exact orbit magnitude in that coordinate to be below one. Since \(AB+\eta^2>0\) the upper bound is smooth at degenerate projections. The taper is \(C^1\) at its two thresholds. The invariant plane radii and recovered orthogonal frame give the same four factors at both endpoints. All preceding sphere and phase-chart inverse and determinant derivations therefore apply. The test only tightens support. It also avoids dividing a dimensionless discriminant error by \(m^2\). The minimum effective collar is explicit, so the resulting numerical map can differ from the original law even in the supported region.

On the 256 analytic boundary frames from the original audit, rounded FP32 and FP64 gates give exact identity and exact numeric closure at the tested margins down to \(10^{-8}\). The nearby and interior cases still activate. Across radii \(1,0.99999,0.9\), maximum observed closure is \(1.64\times10^{-7}\) in FP32 and \(2.60\times10^{-13}\) in FP64. Independent FP64 Jacobian checks cover the altered support profile. These observations concern the stated fixtures. They do not give a floating-point correctness certificate on arbitrary device arithmetic, or a uniform conditioning guarantee for a true arbitrarily thin collar. This optional implementation has a different support taper and is not included in the already registered same-map fusion results. [Implementation](../../src/candidates/rounded_torus_guard.py) · [Audit](../../experiments/results/rounded_torus_guard_checks.json)
