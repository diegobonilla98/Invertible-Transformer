# Spherical transport inside an aligned companion chart

The [aligned chart](orthogonal_anchor_transport.md) turns each pair of rows in a feature band of width \(d\in\{2,4,8\}\) into its Haar sum and difference, \(A,B\). For \(A\ne0\) the chart uses the anchor direction \(u=A/\|A\|\), log radius \(\lambda=\log(\|A\|/\sqrt d)\), and normalized companion \(v=Q(u)^\top B/V\). Here \(V>0\) is the companion inner bound and \(Q\) is the orthogonal frame from the composition algebra. The existing scalar operation \(S\) moves \(\lambda\) and components of \(v\) in their inner intervals. Its contextual signature \(I\) records the visible direction, tapered companion tails and chart gate. \(S\) preserves \(I\). Each permissible dense attention head contributes to a single readout on \(I\), so its parameters are available at either endpoint.

## Theorem 1. Guarded spherical map

Let \(v\in\mathbb R^d\), \(r=\|v\|\), \(b\in\mathbb R^d\) with \(\|b\|\le1\), \(0<\kappa<1\), and \(m=16/(25\sqrt5)\). Put \(h(r)=\kappa(1-r^2)_+^2/m\). The maximum of \(r(1-r^2)^2\) on \([0,1]\) occurs at \(r=1/\sqrt5\), with value \(m\). For \(0<r<1\), set \(a=rh(r)b\) and define

\[
M_b(v)=r\,T_a(v/r),
\qquad T_a(u)=a+(1-\|a\|^2)\frac{u+a}{\|u+a\|^2}.
\]

Extend \(M_b\) by the identity at \(0\) and for \(r\ge1\). This defines a jointly \(C^1\) map of state and coefficients on a neighborhood of the admissible coefficient ball. For each fixed \(b\) it is a \(C^1\) orientation-preserving global diffeomorphism, with \(M_b^{-1}=M_{-b}\), and

\[
\log\det D M_b(v)=(d-1)\big[\log(1-\|a\|^2)-\log\|u+a\|^2\big].
\]

The log determinant is zero at the origin and outside the support. Bounds in the original coordinates and its inverse send the compact unit ball into itself and neither formula uses a root search.

**Proof.** Write \(c=1-\|a\|^2\). For \(\|u\|=1\), expanding \(\|a+c(u+a)/\|u+a\|^2\|^2\) gives one. Also \(T_a(u)-a=c(u+a)/\|u+a\|^2\). Inserting this formula into \(T_{-a}(T_a(u))\) gives \(-a+(u+a)=u\). The unchanged radius supplies the same \(a\) to the inverse with the opposite sign. The Euclidean inversion \(z\mapsto z/\|z\|^2\) has derivative \(\|z\|^{-2}(I-2zz^\top/\|z\|^2)\), so the restriction of \(D T_a\) to the sphere scales tangent lengths by \(c/\|u+a\|^2\). Its orientation is positive by the path from \(0\) to \(a\) since all maps on that path are nonsingular. In radial and angular coordinates the unchanged radial component yields a triangular Jacobian. Changes in \(a\) with \(r\) enter its off-diagonal block. Both sides use the same polar volume \(r^{d-1}dr\,d\sigma\), which cancels.

For regularity and evaluation put \(w=h(r)b\), \(p=v\cdot w\), and \(q=r^2\|w\|^2\). Direct algebra gives

\[
M_b(v)-v=\frac{2\{r^2w(1+p)-(p+q)v\}}{1+2p+q},
\qquad \log\det D M_b=(d-1)[\log(1-q)-\log(1+2p+q)].
\]

The positive denominator is bounded below by \((1-\kappa)^2\) since \(|p|\le\sqrt q\le\kappa\). The Cartesian formulas are \(C^1\) at zero since \(r^2\) is a polynomial and the displacement vanishes to second order. The profile \((1-r^2)_+^2\) and its first derivative vanish on the unit boundary. The outer extension and both inverses are therefore \(C^1\). The implementation masks the input outside the enclosing cube before taking squares for overflow protection. The result is identically zero displacement and zero logdet on the portion where this numerical mask differs from the direct formula.

## Theorem 2. Full aligned transformation

Fix a matching, a set of feature bands, and a finite jointly differentiable contextual network on \(I\). A zero-gated inactive band remains fixed, and the same holds for any unpaired row. Let the additional ball map act on \(v\) after \(S_I\), with \(b=g(I)\tanh(\eta(I))/\sqrt{1+\|\tanh(\eta(I))\|^2}\), where \(g\in[0,1]\) is the existing local gate. Then \(F=M_{b(I)}\circ S_I\) is globally \(C^1\) with globally \(C^1\) inverse. It changes both rows through the companion difference. It uses no copied raw row or feature group as a conditioning stream. Opposite pairing shifts give a composition of these charts. A primitive still has a recoverable frame direction and fixed local matching.

Writing \(\Delta\lambda=\lambda_\mathrm{out}-\lambda_\mathrm{in}\), \(v_s\) for the value immediately after the scalar stage, and \(s_j'\) for the scalar derivatives at fixed signature in normalized coordinates, the ambient forward log-determinant is the sum over all paired bands of

\[
d\,\Delta\lambda+\sum_{j=0}^d\log s_j'
+(d-1)\{\log(1-q_s)-\log(1+2p_s+q_s)\}.
\]

The inverse first applies \(M_{-b(I)}\) to its observed companion, then applies the scalar inverse with the same \(I\). Its log-determinant is the sum of those two inverse stage contributions and the signed inverse log-radius increment in the ambient volume term. The pure rotation control has the same support and zero extra determinant, while the independent-coordinate control preserves the same signature with a larger support restricted coordinatewise.

**Proof.** The open Euclidean unit ball lies inside the open companion unit cube. Throughout the cube each tail equals zero. The spherical map stays in the ball or is identically the identity, so it leaves \(I\) invariant. The original paper proof for the scalar chart gives identity of \(I\) at its two endpoints and the exact scalar and polar factors. For the ball step, stratify by whether each paired band is inside the ball. Inside, changing the companion leaves the signature exactly constant. All other coordinates, including anchor radius and direction and every exterior band, are fixed under this step. In the corresponding local charts all derivatives through all attention heads are thus above or below the diagonal companion blocks after reordering coordinates. The determinant on the moving blocks is the product of the preceding spherical determinants. Boundaries, positive-radius polar seams, and anchor degeneracy follow by the \(C^1\) continuation of both maps. At collapsed anchor the old mask is identically zero in a neighborhood for each affected band. Haar and \(Q(u)\) have unit absolute determinant at fixed \(u,\lambda\), and the unchanged anchor of the ball step contributes no polar volume ratio. The scalar stage, in contrast, contributes \(\exp(d\Delta\lambda)\). This yields the full result by the chain rule.

## Conditioning and scope

At fixed signature and \(0<r<1\) the radial-to-angular Cartesian block of \(D M_b\) has norm at most

\[
L_r=\frac{\kappa}{m}\left(1+\frac{2\kappa}{1-\kappa}+\frac{1}{(1-\kappa)^2}\right).
\]

Indeed \(|h(r)+rh'(r)|\le \kappa/m\), since \((1-r^2)(1-5r^2)\in[-4/5,1]\) on \([0,1]\). The expression in parentheses bounds \(\|D_aT_a\|\) using the Euclidean inversion representation. The tangent singular values are between \((1-\kappa)/(1+\kappa)\) and its reciprocal. Splitting the Cartesian derivative into its block diagonal and off-diagonal parts bounds its norm by \((1+\kappa)/(1-\kappa)+L_r\). The same estimate applies to the inverse with \(-b\). This isolates the fixed-signature angular contribution. Full Jacobian conditioning also depends on the frame, gates, attention derivatives and stack depth. The bound is coarse at \(\kappa=0.45\); the [numerical audit](../../experiments/results/ball_companion_audit.json) reports observed values and explicitly optimized finite-dimensional witnesses. The determinant proof and conditioning estimates above use conventional mathematics without a proof-assistant certificate.

The actual radial perturbation has \(a'(r)\) parallel to \(a(r)\). In the plane of \(u\) and this axis, let \(\theta\) be the angle from the axis and \(s=\|a\|\). In oriented complex coordinates the map is \(\exp(i\theta')=(\exp(i\theta)+s)/(1+s\exp(i\theta))\). Differentiating gives \(|\partial_s\theta'|=2|\sin\theta|/(1+2s\cos\theta+s^2)\), with angular maximum \(2/(1-s^2)\). The collinear cases follow by continuity. A sharper uniform radial block bound is therefore

\[
\max_{0\le r\le1}\frac{2r\,|h(r)+rh'(r)|\,\|b\|}{1-r^2h(r)^2\|b\|^2}.
\]

In orthonormal polar bases the nontrivial singular values come from the two-dimensional block with columns \((1,e)^\top\) and \((0,\ell)^\top\). The other tangent singular values are \(\ell=(1-\|a\|^2)/\|u+a\|^2\). Here \(|e|\) is the local radial-to-angular block norm of the preceding estimate, and the bases align the off-diagonal vector with one tangent coordinate. Let \(E\) be an upper bound on \(|e|\) and \(L=(1+\kappa)/(1-\kappa)\). The squared spectral norm is at most \([1+E^2+L^2+\sqrt{(1+E^2+L^2)^2-4L^2}]/2\), by the two-dimensional Gram eigenvalues and monotonicity of the norm in the nonnegative entries. For \(\kappa=0.45\), bounding the denominator below by \(1-\kappa^2\) and evaluating \(r|(1-r^2)(1-5r^2)|\) at the endpoints and its stationary points gives \(\|D M_b^{\pm 1}\|<3.71\) at fixed signature.

For fixed \(d\) the spherical action uses linear local work, with one dot product, one squared-radius reduction, and elementwise arithmetic per band. Both directions use the same parallel dense attention and require \(O(P^2 H W)\) attention arithmetic for \(P\) pairs, \(H\) heads and head width \(W\). The companion action adds \(O(PD)\) work and no global solve. The added step retains a local scalar spline sweep. A rotational control with the same context and radial guard is unable to change the conditional angular law of a spherically symmetric companion. The Möbius map changes that law for nonzero \(b\). Every ball action preserves the full companion radius, and \(T_a\) at fixed context and radius is conformal, so it lacks general angular-diffeomorphism expressivity. Realized conditional copula changes and image likelihood are separate empirical questions.

## Antipodal likelihood obstruction

Suppose the ball action is the last operation before an isotropic Gaussian base, and the companion directional law is antipodally symmetric conditional on the recovered signature and companion radius. For any admissible contextual centre \(a\), the Gaussian term stays fixed since the step preserves the ambient sum of squares. Pairing \(u\) and \(-u\) in the expected determinant gives

\[
\|u+a\|^2\|-u+a\|^2=(1+\|a\|^2)^2-4(a^\top u)^2\ \ge\ (1-\|a\|^2)^2.
\]

Thus the mean log determinant of one such final action is at most zero. If the angular law has a density with respect to surface volume and \(\|a\|>0\), the inequality is strict. The identity attains the best expected gain of zero. If the law instead has a nonzero first angular moment, the expected logdet derivative at zero is \(-2(d-1)\mathbb E[u]\), and a sufficiently small centre opposite to that moment improves the population score at fixed signature and radius. This characterizes a first-order signal, while the antipodal result gives a global obstruction for that conditional law. The [even harmonic teacher](copula_teacher.md) supplies a positive KL separation from scalar controls that this final first-harmonic move cannot resolve. Changed charts or harmonically lifted angular moves are distinct tests.

The conformal sphere map and its density are classical. Relevant primary derivations appear in [Kato and McCullagh, 2020](https://doi.org/10.3150/20-BEJ1222) and in [Rezende et al., 2020](https://proceedings.mlr.press/v119/rezende20a.html). Its identification with a tangent-normal optimal transport from the uniform sphere law to spherical Cauchy appears in [García-Portugués and Kato](https://arxiv.org/abs/2607.29280). The result here concerns exact insertion into a recoverable contextual chart with simultaneously movable scalar coordinates, and the ambient determinant across the guarded interfaces.
