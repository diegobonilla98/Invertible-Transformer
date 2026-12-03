# Smooth joint radial and angular transport of signed planar vectors

The map moves both signed Cartesian coordinates of a receiver using five real controls. Its single-vector inverse and full Euclidean log determinant use a fixed number of arithmetic operations. A separate donor can produce the controls for each receiver. Two interleaved local matchings can exchange donor and receiver roles without an elementwise autoregressive order.

## Planar diffeomorphism and determinant

Identify \(\mathbb R^2\) with \(\mathbb C\). Write \(z=ru\) for \(r>0\), \(|u|=1\), and \(E=r^2\). Fix angular control \(\beta\in\mathbb C\) with \(|\beta|\le\kappa<1\). Choose positive integer \(m\), positive even integer \(n\), and finite controls \(b\in\mathbb R\), \(\delta\in\mathbb C\). The source implements \(m\in\{1,2,4\}\) and \(n\in\{2,4\}\). For each \(r\), put
\[
a(r)=\frac{\beta r^m}{(1+r^2)^{(m+1)/2}},\qquad S=\overline{a(r)}u^m.
\]
The first stage is
\[
y=z\exp\!\left(-\frac{2i}{m}\arg(1+S)\right).
\]
The argument has a unique continuous branch because \(\Re(1+S)>0\). On the \(m\)th harmonic this gives \(u'^m=M_a(u^m)=(u^m+a)/(1+\bar a u^m)\), where \(u'=y/r\). The identity
\[
1-\bar a u'^m=\frac{1-|a|^2}{1+\bar a u^m}
\]
reverses the principal argument and verifies that the inverse is the same lifted map with \(-\beta\), at the unchanged \(r\). The circle derivative of the lift is the circle derivative of \(M_a\), as the covering factors \(m\) cancel. Since the rotation has unit radial multiplier, the full Cartesian determinant is
\[
J_{\rm ang}(z)=\frac{1-|a|^2}{|1+S|^2}.
\]
The derivative of the updated angle with respect to the input radius contributes a lower-triangular entry in the polar differential. At the origin, \(S=\bar\beta z^m/(1+E)^{(m+1)/2}\) and the formulas are real analytic. We define \(y(0)=0\), with \(D y(0)=I_2\).

The second stage fixes \(u'\). Let \(\lambda=r^n\), \(s(u')=b+\Re(\bar\delta (u')^n)\), and \(H(\lambda)=\lambda-\lambda^{-1}\). Translate by \(s\) in the \(H\) coordinate:
\[
\lambda'=H^{-1}(H(\lambda)+s),\qquad z' = G^{1/n}y,\qquad G=\lambda'/\lambda,
\]
\[
H^{-1}(h)=\frac{h+\sqrt{h^2+4}}2
        =\frac{2}{\sqrt{h^2+4}-h}.
\]
The two forms are useful for opposite signs of \(h\). The second stage is onto each complete ray because \(H\) is strictly increasing from \((0,\infty)\) onto \(\mathbb R\). At the output direction \(u'\), reverse the second stage using \(-s\). This recovers the radius needed for the angular inverse.

In the small-radius branch, define \(A=\lambda^2-1+s\lambda\). The scale can be calculated without computing a direction or dividing by \(r\):
\[
G=\frac{2}{\sqrt{A^2+4\lambda^2}-A},\qquad
s\lambda=bE^{n/2}+\Re(\bar\delta y^n).
\]
All entries extend real analytically to \(0\), where \(G=1\) and \(D z'(0)=I_2\). The same argument applies to the inverse with \(-s\). In the large-radius branch the source instead uses \(v=\lambda^{-1}\), \(B=1-v^2+sv\), and \(G=(B+\sqrt{B^2+4v^2})/2\). These algebraic expressions agree on the punctured plane. To retain small shifts near a floating-point identity, use
\[
G-1=\frac{s\lambda G}{1+\lambda^2G}=\frac{svG}{G+v^2}
\]
and compute the state displacement via \(\operatorname{expm1}(\log(1+(G-1))/n)\). The angular code uses double- or half-angle formulas for the enumerated orders, with no numerical equation solve.

The radial Cartesian determinant is \((R/r)(\partial R/\partial r)|_{u'}\), with \(R=(\lambda')^{1/n}\). To include the entire radial Jacobian, differentiate at fixed \(u'\) by
\[
\frac{\partial\lambda'}{\partial\lambda}
   =\frac{1+\lambda^{-2}}{1+(\lambda')^{-2}}
   =G^2\frac{1+\lambda^2}{1+(\lambda')^2}.
\]
The area element is \(r\,dr\,d\theta=(1/n)\lambda^{2/n-1}\,d\lambda\,d\theta\). Thus
\[
\log J_{\rm rad}(y)=(1+2/n)\log G-
\log\!\left(1+\frac{\lambda^2}{1+\lambda^2}(G^2-1)\right).
\]
Both determinants are positive and equal \(1\) at the origin. Add their logarithms at the appropriate stage states. Both cross derivatives \(\partial_{\theta}R\) and \(\partial_r\theta'\) may be nonzero in the final polar Jacobian. The product follows from the composition of the two triangular stages and the Cartesian area factor.

The radial stage also has an exact dynamical interpretation: replace \(s\) by \(ts\). On each ray this is a one-parameter group with vector field
\[
\dot y=\frac{s(y/|y|)}{n}\frac{|y|^n}{1+|y|^{2n}}y.
\]
The companion polynomial \(s(u)r^n\) gives the analytic formula at \(y=0\). Alternating the angular and radial stages does not require the two vector fields to commute.

## Which angular dependences remain smooth at the origin?

With a smooth direction law \(s:S^1\to\mathbb R\) and positive integral \(n\), the radial-stage extension is \(C^\infty\) at the origin if and only if \(r^n s(u)\) is a homogeneous polynomial of degree \(n\) in \(x,y\). In fact \(C^{n+1}\) already implies this condition. The quadratic expression for \(G\) proves sufficiency. For necessity, its expansion uniformly in direction gives
\[
z'-y=\frac1n y\,r^n s(u)+O(r^{2n+1}).
\]
The two leading degree-\((n+1)\) terms must equal Taylor polynomials \(P_x,P_y\), with \(yP_x=xP_y\) when the letters in that identity denote Cartesian coordinates. Coprimality yields \(P_x=xP,\ P_y=yP\) for one homogeneous polynomial \(P\) of degree \(n\), which coincides with \(r^n s(u)/n\) off zero. Equivalently, on the circle the permissible Fourier orders are \(n,n-2,\ldots,0\) or \(n,n-2,\ldots,1\), according to parity. For example, \(n=4\) admits independently controlled orders \(0,2,4\); \(n=1\) admits a signed first harmonic and requires zero constant part. These variants retain the same scalar inverse. They are outside the current source interface.

There is a separate obstruction for the angular stage. If its fundamental-order Möbius center remains nonzero as \(r\downarrow0\), any extension to a diffeomorphism fixing the origin requires its limiting directional map to equal \(u\mapsto Lu/\|Lu\|\) for an invertible linear derivative \(L\). This map is antipodally odd. A nontrivial disk Möbius map restricted to the circle is not antipodally odd: after rotation take \(a\in(0,1)\) real and \(u=\pm i\), for which both outgoing real components equal \(2a/(1+a^2)>0\). Positive radial scaling cannot change these output directions. The damping in \(a(r)\) avoids that obstruction.

## Uniform derivative bounds and a Gaussian-tail obstruction

Put \(\sigma\ge |b|+|\delta|\) and \(C=\exp(2\operatorname{asinh}(\sigma/4))\). Since \(s=(G-1)(\lambda+(G\lambda)^{-1})\),
\[
|s|\ge 2|G-1|/\sqrt G = 4\sinh(|\log G|/2).
\]
Thus \(C^{-1}\le G\le C\) and the radial derivative
\[
\partial_r R=G^{1+1/n}\frac{1+\lambda^2}{1+G^2\lambda^2}
\]
lies in \([C^{-(1+1/n)},C^{1+1/n}]\). The angular component of the radial-stage differential in orthonormal polar frames scales by \(R/r=G^{1/n}\). Its cross entry satisfies
\[
\left|\frac{1}{r}\partial_\theta R\right|\le \frac{|\delta|C^{1/n}}{2},
\]
since \(|\partial_\theta s|\le n|\delta|\), \(\partial_s R=R\lambda'/(n(1+(\lambda')^2))\), and \(\lambda'/(1+(\lambda')^2)\le1/2\). The same bound with \(-s\) holds in reverse. For the angular stage, the slope lies in \([(1-\kappa)/(1+\kappa),(1+\kappa)/(1-\kappa)]\) and its radial shear has magnitude at most \(2\kappa/(1-\kappa)\), using \(r|da/dr|\le m\kappa\). These give uniform upper bounds on the forward and inverse differential norms, hence bi-Lipschitz constants. Conditional derivatives are bounded as well. In the angular stage \(r|\partial_\beta a(r)|\le 1\) and \(|1+S|\ge1-\kappa\); in the radial stage \(|\partial_sR|\le1/n\) for \(n\ge1\). Smooth conditioners with bounded first derivatives therefore preserve the block bounds.

There is a tail restriction. At fixed direction and \(n\ge2\),
\[
\left|\partial_s R^2\right|=\frac{2}{n}
        \frac{(\lambda')^{1+2/n}}{1+(\lambda')^2}\le\frac{2}{n}.
\]
The squared radius changes by at most \(2\sigma/n\), and the angular stage preserves it. Every finite composition of these bounded stages has a uniformly bounded shift of Gaussian energy and a uniformly bounded absolute log-determinant for fixed sequence length and depth. Its density from an isotropic Gaussian base is therefore bounded above and below by fixed positive multiples of that base. A heavier-tailed or lighter-tailed target with unbounded density ratio cannot be matched exactly by this composition. A different base or a prefix with genuinely different tail behavior falls outside this restriction.

## Sequence layer and conditional density separation

The prototype copies the adjacent even-position donors and updates the odd-position receivers in parallel. Each receiver uses a five-output bounded smooth network of its donor; the reverse direction recomputes controls from the copied donor. Its complete differential is block triangular and the log determinant is the sum of the receiver values. For fixed width the forward and inverse work are \(O(N)\), using disjoint pairs, with constant-depth parallel arithmetic apart from the determinant reduction. Rotating the matching by one token in the next layer lets both banks change for even \(N\). For odd \(N\) one token is unmatched in each layer, and another matching is needed if two matchings leave a token unmatched both times. This local architecture provides a per-layer donor partition and local contextual interaction. The prototype tests the single-vector law and local interleaving, with neither unrestricted global routing nor distributional universality implied.

For a fixed donor, use the standard bivariate Gaussian as the base and let \(m=n=4\), \(b>|\delta|>0\) and \(\beta\ne0\). Then \(R>r\) on every nonzero sample, so the output radius marginal differs from the base. The conditional angular distribution after the first stage has fourth harmonic moment \(a(r)\) at each base radius. This follows by averaging the analytic disk map \(M_a(u^4)\) over the uniform circle. The second stage leaves the angle unchanged, so the unconditional moment is a positive scalar multiple of \(\beta\). The resulting law has quarter-turn symmetry, zero mean and a scalar covariance. Its best affine Gaussian fit is isotropic and lacks that moment. Moreover the conditional angle law given \(R\downarrow0\) tends to Haar, by continuity and the identity Jacobian at the origin. The nonuniform marginal angle law implies that \(R\) and the angle are dependent.

Writing \(P\) for this output law and \(H_\theta\) for Haar, the unrestricted optimum with base radius or base angle fixed incurs respectively \(D(P_R\Vert\mathcal N_R)\) and \(D(P_\theta\Vert H_\theta)\). The unrestricted radial–angular product family incurs \(I_P(R;\theta)\). All are strictly positive in this witness. The same separation holds for conditional comparison when the stated donor controls occur on a positive-probability set. The witness does not compare the planar law against unconstrained scalar couplings, displaced centers, adaptable base densities or arbitrarily deep competing models.

## Verification and prior work

Run `python -m experiments.signed_polar_context_checks` from the repository root in the registered environment. The independent reference uses complex polar arithmetic and the uncompactified scalar inverse, and the audit checks full Cartesian autodiff in both directions. The tested FP64 primitive closure and full-logdet errors were at most \(1.8\times10^{-15}\) and \(6.2\times10^{-16}\), respectively. A two-layer, six-token stack moved all six tokens, and the numerical inverse Jacobian product agreed with the identity within \(2.6\times10^{-16}\). Parameter derivatives agreed with a centered difference within \(5.5\times10^{-12}\). The stress test at input scales \(10^{-15}\) to \(10^{15}\) yielded a worst FP32 componentwise reconstruction error normalized by \(1+|x|\) of \(1.6\times10^{-7}\). These are CPU comparisons. External controls should be bounded; finite precision can overflow at extreme parameter magnitudes or when the input is near the dtype limit. [Source](../../src/candidates/signed_polar_context.py) · [Audit](../../experiments/signed_polar_context_checks.py) · [Recorded results](../../experiments/results/signed_polar_context_checks.json)

For controls \(\beta=.82-.12i\), \(\delta=.28+.18i\), \(b=.67\), deterministic radial-panel and angular quadrature yields KL floors of \(0.0082661\) for fixed radius marginal, \(0.0241397\) for fixed angle marginal, \(0.0097047\) for a radial–angular product, and \(0.0407183\) for the best Gaussian. Units are nats per receiver vector. Quadrature mass error is \(2.3\times10^{-16}\) at the recorded grid. Strict positivity follows analytically. The decimal results describe this test density.

Circle Möbius and spherical-coordinate flows are established, as are angle-dependent radius transforms and the requirement that the radial derivative at the origin be direction-independent. The specific construction here uses an analytic harmonic guard, angle-conditioned translation in an explicit radial chart, and an exact smoothness criterion for admissible direction laws. The repository's earlier radial chart couples the phase to the *change* in radius, and its independent teacher uses radial-only control before an angular update. This construction allows angle deformation with zero radial control and radial conditioning on the updated angle. It is an alternate exact Euclidean primitive with scoped separations. Priority for the family and performance on real data remain open. [Rezende et al., ICML 2020](https://proceedings.mlr.press/v119/rezende20a.html) · [Gerdes and Cheng, §4.4](https://arxiv.org/html/2601.10774v1#S4.SS4) · [Earlier radial chart](radial_phase_transport.md) · [Earlier teacher](radial_angle_joint_teacher.md)
