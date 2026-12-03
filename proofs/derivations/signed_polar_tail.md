# Smooth rational radial transport with directional tail scales

The [signed-polar construction](signed_polar_context.md) uses a derivative-bounded radial shift composed with a radius-damped Möbius angle update. The shift cannot change Gaussian tail rates. This alternate radial stage keeps the exact quadratic inverse and permits different rates in different directions. It also exposes a limitation when the rate itself depends on a donor.

## Forward, inverse and full determinant

Fix \(b>0\), an even positive integer \(n\), and a strictly positive bounded angle function \(a(u)=a_0+\Re(\bar\delta u^n)\) on the unit circle. Assume \(a_0>|\delta|\). For nonzero \(y=ru\), put \(\lambda=r^n\) and define
\[
\lambda'=f(\lambda,u)=\lambda\frac{1+a(u)\lambda}{1+b\lambda},\qquad
z' = G^{1/n}y,\quad G=\frac{1+a(u)\lambda}{1+b\lambda}.
\]
At each direction this is smooth and increasing, with
\[
f'(\lambda,u)=\frac{1+2a\lambda+ab\lambda^2}{(1+b\lambda)^2}>0,
\]
and maps \((0,\infty)\) onto itself. The input radius is recovered from the positive root of
\[
a\lambda^2+(1-b\lambda')\lambda-\lambda'=0.
\]
The inverse in the input-to-output radius ratio \(Q=\lambda/\lambda'\) yields
\[
Q=\frac{2}{1-b\lambda'+\sqrt{(1-b\lambda')^2+4a\lambda'}},\quad
Q-1=\frac{(b-a)\lambda'Q}{1+a\lambda'Q}.
\]
For large \(\lambda'\) use its reciprocal \(v\) and compute
\[
Q=\frac{b-v+\sqrt{(b-v)^2+4av}}{2a},\qquad Q-1=\frac{(b-a)Q}{v+aQ}.
\]
The formulas at moderate parameter scales avoid cancellation when the map approaches the identity. Both the forward and inverse functions are real analytic in Cartesian coordinates at the origin with derivative \(I_2\). Indeed, \(b\lambda\) and \(a(u)\lambda=a_0 E^{n/2}+\Re(\bar\delta y^n)\), \(E=|y|^2\), are polynomials. On the inverse side, the same polynomials appear evaluated on the observed vector, because its direction is unchanged. This also permits replacing the displayed harmonic by any combination with degree at most \(n\) and parity matching \(n\).

The full Cartesian radial determinant is \(G^{2/n-1}f'\). Writing \(t=(1+b\lambda)^{-1}\), this gives
\[
\log J_\text{rad}=\frac2n\log G+\log\!\left(1+t\frac{G-1}{G}\right)
\]
and the inverse log determinant is \((2/n)\log Q-\log(1-t(Q-1))\), at the recovered \(\lambda\). If the angular stage precedes the radial one, the forward log determinant adds its angular term, and the inverse first removes this radial step and then the angular one at the recovered radius. Both passes are constant-work per receiver and require the same controls.

## Conditioning and tails

For fixed bounded controls, \(G\) and \(f'\) lie between \(1\) and \(a/b\). For \(f'\), use
\[
f'=1+(a/b-1)\big[1-(1+b\lambda)^{-2}\big].
\]
Consequently, when \(a/b\) is bounded between fixed positive constants, the radial and tangential diagonal entries \(G^{1/n-1}f'\) and \(G^{1/n}\) are uniformly bounded and bounded away from zero. The only other entry in orthonormal polar frames has magnitude
\[
\left|\frac{1}{r}\partial_\theta R\right|
=\frac1n G^{1/n-1}\frac{\lambda}{1+b\lambda}|\partial_\theta a|,
\]
which is also bounded for \(b\) bounded away from zero and bounded \(\partial_\theta a\). Thus the receiver map, conditional on fixed external controls, and its inverse are uniformly bi-Lipschitz. The same holds after composing with the guarded angle update.

The radius scale at infinity is \((a(u)/b)^{1/n}\). The angular stage approaches the identity direction at infinity, so from an isotropic Gaussian base with covariance \(I_2\), at output \(Ru\) the directional rate satisfies
\[
\lim_{R\to\infty}\frac{\log(p(Ru)/\phi(Ru))}{R^2}
=\frac12\left[1-\left(\frac b{a(u)}\right)^{2/n}\right],
\]
where \(\phi\) is the original Gaussian density. This allows different Gaussian tail rates even on the same conditional receiver, with neither unrestricted heavy tails nor a power-law Gaussian transport implied.

Joint donor/receiver conditioning is different. If two fixed donors \(d_1,d_2\) give different asymptotic scale on one direction \(u\), apply the layer to \((d_1,ru)\) and \((d_2,ru)\). The input difference is independent of \(r\), while the output receiver difference grows linearly in \(r\) by the scale limit. Therefore no globally Lipschitz bound in the full Cartesian state is possible. This argument applies to any donor-conditioned asymptotic homogeneous map whose leading receiver action differs between fixed donors. It is independent of the radial formula.

Joint conditioning can be retained without the bounded Gaussian likelihood-ratio restriction by making the tail geometry independent of the donor and moving the crossover scale contextually. Set \(a(u,d)=b(d)q(u)\), with \(q(u)>0\) smooth and \(b(d)\) uniformly bounded away from zero and Lipschitz in the donor. Then
\[
\partial_b G=(q-1)\frac{\lambda}{(1+b\lambda)^2},
\]
and its effect on the Cartesian receiver has uniform norm because \(r\lambda/(1+b\lambda)^2\) is bounded for \(n\ge1\). Combining this cross-block bound with the receiver and inverse-receiver bounds and the identity donor yields a globally bi-Lipschitz block. The fixed tail shape can be noncircular while the donor controls how it emerges at intermediate radius.

## CPU verification

The independent unnormalized inverse, full Cartesian autodiff, forward and reverse compositions, origin, branch seam and tails were checked in FP64 for orders \(1/2\) and \(4/4\). The maximum ambient determinant error was \(3.9\times10^{-16}\), and reconstruction absolute error was \(3.6\times10^{-15}\). Along orthogonal rays at radius \(10^4\), the two normalized log-density-ratio values were \(0.1296296253\) and \(-0.2692307622\), within \(7.0\times10^{-9}\) of their asymptotic predictions. A fixed donor difference changed the output by \(830.95\) at that radius when it altered the tail scale, and by \(2.51\times10^{-6}\) when it altered only the transition. These observations test the formulas on CPU. [Source](../../src/candidates/signed_polar_tail.py) · [Audit](../../experiments/signed_polar_tail_checks.py) · [Recorded results](../../experiments/results/signed_polar_tail_checks.json)
