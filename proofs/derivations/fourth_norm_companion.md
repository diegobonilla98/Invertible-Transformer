# Angular motion on fourth-norm shells

The [Euclidean companion map](ball_companion_transport.md) acts inside the normalized Euclidean unit ball. A smooth fourth-norm shell extends the active region while keeping every moved companion inside the unit cube. The construction also gives a formula for the ambient log determinant for a wider class of positive angular gauges.

## Shell change of variables

Let \(d\ge2\) and \(\phi:\mathbb S^{d-1}\to(0,\infty)\) be smooth. Define \(\rho(v)=\|v\|_2\,\phi(v/\|v\|_2)\) for \(v\ne0\). The coordinates \(v=\rho u/\phi(u)\) are smooth on the punctured space and recover \(\rho,u\) there. Their volume density with respect to \(d\rho\,d\sigma(u)\) is

\[
\rho^{d-1}\phi(u)^{-d}.
\]

In fact Euclidean polar radius is \(r=\rho/\phi(u)\). The coordinate Jacobian for \((\rho,u)\mapsto(r,u)\) is triangular with scalar radial factor \(\phi(u)^{-1}\). Multiplication by \(r^{d-1}\) gives the formula.

For \(0\le \rho<1\) use the sphere map \(u'=T_{a(\rho)}(u)\), where \(T\) is the map in the [Euclidean proof](ball_companion_transport.md) and

\[
a(\rho)=\frac{\kappa}{m}\rho(1-\rho^2)_+^2\frac{\rho^2}{\rho^2+10^{-4}}\,b,
\qquad \|b\|\le1,\qquad m=\frac{16}{25\sqrt5}.
\]

The transformed normalized companion is \(v'=\rho u'/\phi(u')\). It fixes \(\rho\) and has inverse with \(-b\). Its full ambient log absolute determinant is

\[
(d-1)\log\frac{1-\|a\|^2}{\|u+a\|^2}
+d\left[\log\phi(u)-\log\phi(u')\right].
\]

This follows from the unchanged shell radius, the tangential determinant of \(T_{a(\rho)}\), and the ratio of the moving and original polar volume elements. An angular-only Jacobian would omit the second term.

## Regularity, support and exact inversion

Use \(\phi(u)=\|u\|_4=(\sum_i u_i^4)^{1/4}\). It is smooth and satisfies \(d^{-1/4}\le\phi(u)\le1\) on the sphere. The open fourth-norm ball contains the Euclidean unit ball and is contained in the open unit cube. Its volume as a fraction of the cube is \(\Gamma(1+1/4)^d/\Gamma(1+d/4)\). In dimension four that fraction is approximately \(0.675\), compared with \(0.308\) for the Euclidean ball. At fixed fourth norm within the support, the aligned chart signature stays constant under this angular map. The original scalar stage preserves the signature as well. Hence the inverse starts by reading the same attention at the observed endpoint, then applies the signed angular inverse and the scalar inverse.

The inverse and forward map equal the identity at and outside \(\rho=1\) with matching first derivatives because the taper and its derivative vanish. As \(v\to0\), \(\rho\) is comparable to \(\|v\|_2\), the spherical coefficient is \(O(\|v\|_2^3)\), and \(T_a(u)-u=O(\|v\|_2^3)\) uniformly over the sphere. Derivatives in \(u\) of each angular perturbation are of the same order, and radial derivatives are \(O(\|v\|_2^2)\). The re-embedded Cartesian map has displacement \(O(\|v\|_2^4)\), with Jacobian perturbation \(O(\|v\|_2^3)\), since differentiating \(u\) contributes \(O(\|v\|_2^{-1})\). Its origin derivative is the identity. The log determinant is \(O(\|v\|_2^3)\) with vanishing gradient there. All estimates hold uniformly for \(\|b\|\le1\) at fixed dimension and locally when a \(C^1\) conditioner supplies \(b\). The origin damping makes these differentiability statements valid despite the angular gauge in the Cartesian formulas.

The shell representation gives bounded ambient derivatives for the local action and inverse at fixed \(d\) and \(\kappa<1\). Away from zero they follow from sphere compactness, the positive lower bound for \(\phi\), and the nonvanishing Möbius denominator. The estimates at zero and the identity beyond radius one complete the bound. A useful dimension-uniform constant or whole-model training guarantee does not follow. Both directions use \(O(d)\) local arithmetic. They require the same quadratic dense-attention work as the Euclidean comparison. The determinant proof is conventional and the [implementation check](../../experiments/results/fourth_norm_companion_audit.json) exercises its new interior region, the shell boundary, the origin, and the containing cube cutoff.
