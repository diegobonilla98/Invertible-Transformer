# Independently parameterized relative and singleton detail actions

The [implementation](../../src/candidates/coherent_independent_phase.py) adds a separate learned phase center while keeping the original mean, radial and circular readouts active. Its **relative** arm applies this center to adjacent pairs of Haar details. Its **marginal** arm applies the corresponding two-channel readout to singleton detail planes. The comparable count controls the readout budget. The two actuators retain different dependency graphs and nonzero-radius conditions.

## Parameter budget and exact bypass

For two attention heads of width \(w\), the native independent-axes core has \(52w+48\) parameters. The independent add-on uses a local \(7\)-input two-output affine projection and a separate two-output projection of the first \(h\) context coordinates of each head. It adds \(16+4h\) parameters. Choosing \(w=19,\ h=9\) gives \(1088\) parameters per span, or \(2176\) for two shifted spans, matching the prior width-20 baseline's total. The shared core is narrower by one channel per head in both arms. Their extra center weights are independent of the original center weights. The recovered descriptors and the underlying attention projection weights are shared.

The add-on can be bypassed with the same state dictionary by instantiating the model with the **none** branch. The base output and its log determinant then agree bitwise with the native width-19 core. Setting the center cap to zero gives the same bypass. In the marginal arm the default add-on order is two, so the final singleton map is a new harmonic after the native first-order angle map. The relative default is one. An explicit add-on order of one or two can be set for either arm. A comparison with their defaults concerns these two specified actuator choices as well as their graph structure.

## Recoverable motion and determinant

In the forward direction the usual core evaluates its six controls from the preserved signature and acts first. The same attention computation provides the separate two-channel code. Let \(c_j\) be that code after its componentwise bounded nonlinearity. The marginal mode applies the disk center
\[
C_j=Lc_j/\sqrt{1+\|c_j\|^2}
\]
to detail \(j\). It uses the original first-order angle damping at order one, or the [second-harmonic lift](coherent_phase_hybrid.md) at order two. The relative mode uses the same disk readout applied to the average of the two neighboring \(c_j\). With the default guard, its edge operation is exactly the [previous radius-balanced relative primitive](coherent_relative_phase_cpu.md).

Both add-ons preserve every original Haar mean and normalized detail radius during their action. Thus they preserve the same chart signature, even if the native core uses the radial anisotropy variant. Inverse evaluation removes the add-on first, in reversed matching order for relative transport, and then removes the native core. For every fixed set of preserved variables, each add-on stage is a monotone circle diffeomorphism in one angle or one relative angle. The full log determinant adds its positive angular-slope term to the native determinant, using the same change-of-variables argument as the original hybrid. All conditioner derivatives enter off the corresponding diagonal blocks. Both add-ons preserve zero details and require no extra reconstruction state. With at most two disjoint-edge passes, the add-on has linear work and storage at fixed feature width and does not change the order of the inherited attention complexity.

## Unequal radii and gradient rates

For the relative edge, denote the left and right detail radii by \(r,s\), let \(a_r=\sqrt{1+r^2}\), \(a_s=\sqrt{1+s^2}\), and take harmonic \(m\). The default effective center modulus is
\[
|B|=|C|\left[\frac{rs}{a_r^2a_s}\right]^m.
\]
The center derivative of the angular change and angular log determinant is bounded by a constant times \((rs/(a_r^2a_s))^m\) under a strict disk margin. At fixed nonzero \(r\), this factor has a nonzero limit as \(s\to\infty\). At fixed nonzero \(s\), it decays as \(r^{-m}\) as \(r\to\infty\). The physical balance factors satisfy \(r\lambda\le\min(a_r,a_s)\), \(s(1-\lambda)\le\min(a_r,a_s)\). Thus when the small endpoint remains fixed, the same decay bound applies to each Cartesian center derivative in the large-left case. Both orientations have a uniformly bounded physical Jacobian. Close to two zero endpoints the relative effect is suppressed by the product of their softened radii, whereas a single-plane branch uses only its own radius.

The optional symmetric guard replaces the asymmetric carrier by
\[
\left(\frac{\bar zw}{a_ra_s}\right)\frac{a_r^{-1}+a_s^{-1}}2.
\]
Its modulus is at most \(1/2\), by averaging the two directed carrier bounds. It gives the same exact inverse and determinant formula with the new recoverable radial amplitude. The derivative bound follows by averaging the two directed softened-carrier bounds with the same balanced physical shares. With one radius fixed and nonzero and the other diverging, its geometric factor has a nonzero limit in either orientation, equal to \(2^{-m}\) times the previous stronger one-sided limit. This guard is optional and is outside the primary independent-readout comparison.

In the one-harmonic fixture at radius ratio \(10^6\), the default guard gave Cartesian center-derivative norms \(2.45\times10^{-6}\) with a large left endpoint and \(1.22805\) with a large right endpoint. The corresponding log-determinant center sensitivities were \(1.41\times10^{-6}\) and \(1.20664\). The symmetric variant gave approximately \(0.71875\) and \(0.52236\) in both orientations. These isolate the edge geometry with center held as a differentiable input; learned end-to-end parameter sensitivity also depends on the readout and its conditioning.

## Verification

The independent CPU test composes a separate native layer and complex phase reference and explicitly constructs ambient Jacobians. It covers both directions, balanced and ragged lengths from one to seventeen, zero details, both branches, each tested order and both edge guards. Maximum FP64 state closure was \(2.23\times10^{-16}\), independent composed-reference logdet discrepancy \(1.34\times10^{-15}\), and full-autodiff logdet discrepancy \(2.89\times10^{-15}\). Modifying one add-on projection leaves the native readout exactly fixed and vice versa. A synthetic likelihood objective produced finite nonzero gradients in all six weight projection groups for both fitted mechanisms at nonidentity controls. Two shifted width-19 spans gave maximum FP32 closure \(1.79\times10^{-7}\) in state and \(1.64\times10^{-6}\) in log determinant, covering independently selected inputs in each direction. [Audit](../../experiments/coherent_independent_phase_checks.py) · [Archived results](../../experiments/results/coherent_independent_phase_checks.json)
