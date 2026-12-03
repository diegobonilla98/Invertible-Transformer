# Independent fourth-norm companion audit

The [source under audit](../../src/candidates/fourth_norm_companion.py) preserves \(\rho=\|v\|_4\), applies a sphere Möbius map to \(u=v/\|v\|_2\), and sends the result to the same fourth-norm shell. It is independent of the [phase-conditioned ball construction](joint_angular.md). The [CPU replay](../../experiments/fourth_norm_companion_audit.py) uses a separate direct sphere evaluation and complete Cartesian differentiation through the actual companion wrapper.

## Determinant and seams

For general finite \(p>1\), write \(s(u)=\|u\|_p\), so \(v=\rho u/s(u)\). The Euclidean polar radius is \(r=\rho/s(u)\); the coordinate-volume factor is \(\rho^{d-1}s(u)^{-d}\) since \(\partial r/\partial\rho=1/s(u)\) at fixed angle. An angular action \(u'=T_{a(\rho)}(u)\) preserves \(\rho\). The radial derivative of its angular control is off the diagonal, and its complete log-determinant is

\[
\log|\det D_{S}T_a|+d\big(\log s(u)-\log s(u')\big).
\]

In the fourth-norm source, the relative radius is \(s(u)\), so multiplying the internal strength by the Euclidean radius gives the same Möbius parameter from either endpoint. The log correction is \(\log s(u)-\log s(u')\). The profile has an extra \(\rho^2/(\rho^2+10^{-4})\) factor, so \(a(\rho)=O(\rho^3)\) at the origin and \(a'(\rho)=O(\rho^2)\). The ambient correction and derivative vanish there. At \(\rho=1\) the squared cutoff makes \(a(1)=a'(1)=0\), ensuring a \(C^1\) identity continuation. Outside the fourth-norm ball the primitive is identity. The enclosing-cube numeric mask lies outside, or at the boundary of, that support. This cutoff does not change the mathematical map or derivative.

For the FP64 fixtures, the isolated reference states agreed within \(2.23\times10^{-16}\), and reference logdet errors were at most \(1.31\times10^{-15}\). In the actual aligned wrapper both round-trip scaled-relative errors stayed below \(2.74\times10^{-16}\). Complete forward and inverse AD logdet errors stayed below \(1.39\times10^{-15}\), and the inverse Jacobian product error was at most \(1.34\times10^{-15}\). At the single-axis shell and origin the state and Jacobian were exactly identity in the audit. The non-axis shell's Jacobian departure was \(5.11\times10^{-16}\). Approaching the two shells inward, their departures decreased proportionally to distance, while the exterior departures were identically zero.

## Dimension-dependent conditioning

A finite \(p\ge2\) gives \(s(u)\in[K^{-1},1]\) on the Euclidean sphere, where \(K=d^{1/2-1/p}\), and \(\|Ds\|\le1\). Hence \(q\mapsto q/s(q)\) has derivative norm at most \(K+K^2\) on the sphere and image norm at most \(K\). For fixed cap, letting \(L_T=\sup\|D_uT_{\pm a}\|\) and \(L_a=\sup\|D_aT_{\pm a}\|\), the primitive obeys

\[
\|DF^{\pm1}\| \le K+(K+K^2)\left(L_T+L_a\|\operatorname{diag}(\rho_i)D a\|\right).
\]

This bounds the normalized companion only. Pullbacks, scalar companion maps and learned chart controls also matter in the ambient model. Exact \(p=\infty\) generically loses differentiability at ties of the largest input magnitude, even when the map preserves and is smooth on other portions of the level sets. For example, with gain constant on a neighborhood and an input tie whose image has a unique largest component, the factor \(\|v\|_\infty\) in the new radial embedding gives a cusp. The finite-\(p\) proof does not transfer to that limiting cube.

The fourth-norm code has a stationary-strength shell \(\rho_*=\sqrt{s_*}\), where

\[
s_*=\frac{1-7\varepsilon+\sqrt{(1-7\varepsilon)^2+60\varepsilon}}{10},\qquad \varepsilon=10^{-4}.
\]

This follows by differentiating \(\rho^3(1-\rho^2)^2/(\rho^2+\varepsilon)\). At that radius radial differentiation contributes no angular parameter derivative. Choose the Möbius parameter \(a=\gamma e_1\) with fixed \(\gamma>0\). For \(u=(0,1,\dots,1)/\sqrt{d-1}\), the image has first coordinate \(2\gamma/(1+\gamma^2)\). Since \(s(u)=(d-1)^{-1/4}\), the inverse ray derivative has norm at least \(2\gamma(d-1)^{1/4}/(1+\gamma^2)\). The observed value at \(d=512\) is 2.75178, above the analytic lower bound 2.74644.

An absolute inverse norm does not alone give a condition-number growth claim. To obtain one, set \(\eta=(d-1)^{-1/4}\), \(v_0=(0,1,\ldots,1)/\sqrt{d-1}\), \(u=\eta e_1+\sqrt{1-\eta^2}\,v_0\) and take the unit tangent \(h=\sqrt{1-\eta^2}\,e_1-\eta v_0\). At the stationary shell the map is locally \(r q(u) T_a(u)\), with \(q(u)=s(u)/s(T_a(u))\). In the oriented radial and tangent planes of \(u\) and \(T_a(u)\), its differential has the matrix

\[
q(u)\begin{pmatrix}1&B\\0&\ell\end{pmatrix},\qquad
B=D_h\log q(u),\qquad
\ell=\|D_h T_a(u)\|.
\]

Here \(\ell\) is bounded above and below by positive constants from the Möbius parameter cap. The exact input term is

\[
D_h\log s(u)=
\frac{\eta^3\sqrt{1-\eta^2}-\eta(1-\eta^2)^{3/2}/(d-1)}
{\eta^4+(1-\eta^2)^2/(d-1)}
=\tfrac12(d-1)^{1/4}+o(d^{1/4}).
\]

The output term \(D_h\log s(T_a(u))\) is bounded independently of \(d\), because the output first component is bounded below by \(2\gamma/(1+\gamma^2)\). Consequently \(B=\Omega(d^{1/4})\), and the condition number of the displayed restriction is at least \(B^2/\ell=\Omega(d^{1/2})\). The full Jacobian's condition number cannot be smaller than that of the restriction. The CPU witness found a restricted condition number of 20.944 at \(d=8192\). This lower bound does not imply poor conditioning at the trained width \(d=4\), where the paired wrapper is evaluated separately.

[Raw numerical evidence](../../experiments/results/fourth_norm_companion_audit.json)
