# Conditional phase likelihood separates first- and second-harmonic maps

The [contextual Cartesian lift](periodic_mobius.md) derives the implementation, conditioning, and more general harmonic modes.

## Population comparison

Fix an oriented token pairing and feature basis. Let \(r\) collect all pair-plane radii. The base has independent uniform unit phasors conditional on \(r\), as for independent isotropic Gaussian planes. Each layer under comparison fixes all radii and updates each phase by one disk Möbius automorphism. Its parameters may depend arbitrarily on the entire vector of radii, but have no dependence on the evolving phases. Each finite stack therefore induces one circle Möbius map per plane at fixed \(r\), and the conditioned phases remain mutually independent. The resulting density for \(U=e^{i\theta}\) in each plane has the form

\[
q_a(\theta)=\frac{1-|a|^2}{2\pi|1-\overline a U|^2},\qquad |a|<1.
\]

All dependence between planes through the parameter computation is allowed. At fixed radii the density remains a product of the above laws. Changing pairings, transporting the radii, reading phases and non-Möbius circle updates can invalidate this conclusion.

As a target, retain the same radius law and for each plane use

\[
p_b(\theta)=\frac{1-|b|^2}{2\pi|1-\overline b U^2|^2},\qquad |b|<1.
\]

Allow \(b\) to depend on all radii. For each frozen target parameter, \(U^2\) has the Poisson kernel law with center \(b\), and the two lifts are equiprobable. Thus \(\mathbb E[U^{2n}]=b^n\) and odd moments are zero. For any proposed first-harmonic model with parameter \(a\), the absolutely convergent logarithm series on the unit circle gives

\[
\mathbb E_{p_b}\log q_a(\theta)
= -\log(2\pi)+\log(1-|a|^2)-\log|1-\overline a^2 b|.
\]

When \(|a|>0\), \(|1-\overline a^2b|\ge1-|a|^2|b|>1-|a|^2\). The uniquely optimal first-harmonic conditional model is uniform for every radius vector, phase axis and magnitude of \(b\). By a second logarithm-series calculation,

\[
D_{\rm KL}(p_b\|q_0)=-\log(1-|b|^2).
\]

The chain rule for KL and the conditional product form give the full attainable lower bound

\[
\inf_F D_{\rm KL}(P\|F_\# P_0)
=\mathbb E_r\sum_j -\log(1-|b_j(r)|^2).
\]

The infimum is attained by leaving the phases unchanged. The bound is strictly positive whenever a positive-measure set of radius vectors has a nonzero target parameter. It holds with unlimited depth and completely expressive contextual coefficients, provided every layer uses a first-order Möbius phase action at fixed radii and fixed pairing. The theorem concerns conditional phase capacity and does not give a lower bound for models such as the full feature and contextual stack.

## Direct teacher construction and branch counterexample

Take a uniform phasor \(U\) and set \(q=1+\overline b U^2\). The lifted map \(V=U\overline q/|q|\) is smooth on the circle because \(\operatorname{Re}q>0\). Squaring gives \(V^2=(U^2+b)/(1+\overline b U^2)\), the disk Möbius action with center \(b\). The angular derivative is strictly positive since it equals the derivative of the last action on \(\arg(U^2)\). Also \(V(-U)=-V(U)\). These properties give the wrapped teacher above and a direct inverse by replacing \(b\) with \(-b\). A direct principal square root of the transformed \(U^2\) instead collapses every antipodal pair. The unit-ratio formula distinguishes those pairs without a sign bit. The same covering calculation applies to harmonic order \(k\) with normalized phase increment \(-2\arg(1+\overline b U^k)/k\).

The map uses established higher-harmonic Möbius geometry. The population comparison above isolates the effect of using two harmonics rather than increasing depth with a frozen first-harmonic chart. This is a fixed-radius result. [Gong and Pikovsky, higher-order harmonic phase dynamics](https://arxiv.org/abs/1909.07718) · [Rezende et al., circular Möbius flows](https://proceedings.mlr.press/v119/rezende20a.html) · [Executable quadrature and branch audit](../../experiments/harmonic_phase_density_checks.py)

## Angular expressivity for one fixed nonzero radius

For a fixed phase axis and harmonic \(k\), set the Möbius magnitude to \(\tanh t\), with signed time \(t\). These disk maps form a one-parameter subgroup because the composition law on a fixed diameter is hyperbolic tangent addition. Its lift through the \(k\)-fold circle covering is the unique continuous lift starting at the identity, so the lifted maps also form a one-parameter subgroup. Differentiating at zero gives a nonzero constant times \(\sin(k\theta-\phi)\partial_\theta\) for axis \(\phi\). The available phases give both sine and cosine generators. By rescaling time, orders one and two supply those four trigonometric vector fields.

Use the complexification and let \(X_n=e^{in\theta}\partial_\theta\). The brackets satisfy \([X_m,X_n]=i(n-m)X_{m+n}\). Starting with \(X_{\pm1},X_{\pm2}\) gives \(X_0\) by a bracket of opposite frequencies and all higher frequencies by bracketing the frequency of magnitude at least two with the first frequency of the same sign. Taking the real and imaginary parts recovers all real Fourier polynomial fields.

For any finite \(s\), the flows of these polynomials lie in the compact \(C^s\) closure of finite compositions of the elementary flows and their inverses. The Lie product limit gives sums and the small-time commutator limit gives brackets. On the compact circle their Taylor error bounds hold together with derivatives through order \(s\), using smooth vector fields and bounded time. Since real Fourier polynomials approximate smooth periodic fields in \(C^{s+1}\), smooth field flows are in the same closure by continuous dependence on the vector field. A smooth orientation-preserving circle diffeomorphism admits a smooth lift \(F\) with \(F(\theta+2\pi)=F(\theta)+2\pi\) and \(F'>0\). The straight interpolation \(F_t=(1-t)\mathrm{id}+tF\) has positive derivative and produces a smooth time-dependent circle field. Approximating this field by short constant-time slabs proves density in the orientation-preserving smooth circle diffeomorphisms in \(C^s\).

This assertion concerns a single fixed radius where both harmonics can be varied freely. A uniformly bounded amplitude per layer can be enforced by time subdivision. The argument gives no practical depth estimate, no independent parameter control across arbitrary radius configurations, and no conditional phase dependence between planes when every layer reads only radii and uses the same pairing. Such a stack preserves conditional independence even with both harmonic orders.
