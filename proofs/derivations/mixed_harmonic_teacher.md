# Inter-plane harmonic dependence in a guarded four-dimensional chart

## The teacher and its inverse

Let \(D\) be a standard Gaussian donor. Independently of \(D\), let \(Z_1,Z_2\) be standard Gaussian complex planes, meaning that their four real coordinates are independent standard Gaussians. Write \(Z_j=r_j u_j\) with \(|u_j|=1\) and \(S=r_1^2+r_2^2\). The aligned companion block is \((Z_1,Z_2)\). Define

\[
c(D)=\rho\exp[i(\phi_0+2\pi\Phi(D))],\qquad
H(r)=g(S)\prod_{j=1}^2\frac{r_j^2}{\tau^2+r_j^2},\qquad
a(D,r)=c(D)H(r),
\]

where \(0<\rho<1\), \(\tau>0\), and \(g\) equals one through \(R_i^2\) and zero from \(R_o^2\) onward. Between those endpoints use \(g(S)=(1-t)^3(1+3t+6t^2)\) with \(t=(S-R_i^2)/(R_o^2-R_i^2)\). It is \(C^2\) on \([0,\infty)\). Set \(q=u_1^2u_2^2\) and

\[
B(D,Z_1,Z_2)=1+\overline{a(D,r)}q
=1+\overline{c(D)}g(S)\prod_{j=1}^2\frac{Z_j^2}{\tau^2+|Z_j|^2}.
\]

The Cartesian expression defines \(B\) on all of \(\mathbb R^5\), including a zero plane. Its real part is at least \(1-\rho\). Hence \(\delta=-\tfrac12\arg B\) has an unambiguous \(C^2\) branch, and the generative map is

\[
F(D,Z_1,Z_2)=(D,e^{i\delta}Z_1,e^{i\delta}Z_2).
\]

Both planes move under the same phase increment. Their radii and donor are recovered from the output. The transformed character is \(q'=q\overline B/B=(q+a)/(1+\bar a q)\). Write \(M_a\) for this circle Möbius map. At \(q'=M_a(q)\), the inverse branch uses \(B'=1-\bar a q'=(1-|a|^2)/B\). The right half-plane gives \(\arg B'=-\arg B\), so replacing \(c\) by \(-c\) cancels both angle increments exactly. The same argument starting at \(q'\) proves the opposite composition. The chart and inverse are \(C^2\) across zero planes and guard boundaries, and fix every state at \(S\ge R_o^2\). This proof needs no splitting of angles into branches or reconstruction of roots of \(q'\).

## Full log-determinant and conditioning

In torus coordinates \(\theta\in\mathbb T^2\) let \(k=(2,2)^\top\) and \(v=(1/4,1/4)^\top\), so \(k^\top v=1\). The angular update is \(\theta' =\theta+v f(k^\top\theta)\) with \(f=-2\arg B\). Its derivative is \(I+v f' k^\top\). Consequently the determinant is the positive derivative of the transformed character angle,

\[
\det J_F=1+f'=\frac{1-|a|^2}{|1+\overline a q|^2}.
\]

The other coordinates \(D,r_1,r_2\) form the identity diagonal block, and derivatives through their contextual dependence are off that diagonal. Cartesian polar factors cancel because the radii are equal in both directions. The result extends continuously over zero planes, where the full Jacobian is identity. Computing the map, inverse, and log-determinant uses constant work and memory per companion, with independent vectorized operations on batches. The same proof works for a single integer character \(k=(p,q)^\top\) with both entries nonzero. Use powers \(|p|,|q|\) of softened phasors with conjugation for negative signs, and any fixed real lift vector \(v\) satisfying \(k^\top v=1\).

For the implemented pair of squares, define \(h_j=Z_j^2/(\tau^2+|Z_j|^2)\). Its radial and tangent derivatives have orthogonal images and are bounded by \(2r_j/(\tau^2+r_j^2)\le 1/\tau\). Also \(|h_j|\le 1\), \(|c'(D)|\le\rho\sqrt{2\pi}\), and \(\|g'\|_\infty=30/[16(R_o^2-R_i^2)]\). On the support of the map these give

\[
\|D B\|\le\rho\sqrt{2\pi+(2R_o\|g'\|_\infty+\sqrt2/\tau)^2},\qquad
\|D\delta\|\le \frac{\|D B\|}{2(1-\rho)}.
\]

The Cartesian derivative is an orthogonal matrix times \(I+w(D\delta)\), where \(w=(0,iZ_1,iZ_2)\) in real coordinates and \(\|w\|=\sqrt S\). Thus \(\|J_F\|\le 1+R_o\sup\|D\delta\|\), with the same bound on \(\|J_{F^{-1}}\|\) by the inverse formula. The bound includes donor derivatives and is global for this particular fixed teacher. An arbitrary learned readout would need corresponding bounds on its output amplitude and derivative. The fixed-fibre determinant is between \((1-\rho)/(1+\rho)\) and its reciprocal, which alone would give no bound on shear singular values.

## Exact normalization and separation from marginal lifts

With respect to Haar probability on the torus, the teacher's density on a frozen \((D,r)\) fibre is

\[
f_a(\theta)=\frac{1-|a|^2}{|1-\bar a e^{i(2\theta_1+2\theta_2)}|^2}.
\]

The mixed character maps Haar to Haar on the circle. Thus normalization, and \(\mathbb E_{f_a}[q^n]=a^n\) for \(n\ge1\), follow from the Poisson kernel. Each angle conditional on \(D,r\) is itself Haar because integrating over the other angle gives the same circular integral for every fixed angle. The receiver has Gaussian marginal on either whole plane at every donor. Its full covariance is \(I_4\) because all degree-two mixed angular frequencies are distinct from nonzero integer multiples of \((2,2)\). Its full pooled law is exactly standard four-dimensional Gaussian because the phase of \(c(D)\) is uniform and independent of the retained radii. Its normalized Cartesian log density is the standard Gaussian log density plus \(\log f_a\).

At frozen \((D,r)\), arbitrary competing angle densities \(q_1(\theta_1)q_2(\theta_2)\) have excess KL

\[
\mathrm{KL}(f_a\|1)+\mathrm{KL}(1\|q_1)+\mathrm{KL}(1\|q_2),\qquad
\mathrm{KL}(f_a\|1)=-\log(1-|a|^2).
\]

The last equality follows by expanding the denominator log in an absolutely convergent Fourier series and using the moments of \(q\). In particular, composing any number of separate harmonic lifts that read all radii and donor but keep them fixed cannot improve on Haar. By the chain rule, an arbitrary fitted marginal law for \((D,r)\) cannot lower the floor. The statement also applies to independent full complex-plane density models given \(D\), since the unconditional plane marginals at each \(D\) are Gaussian. A model that couples the evolving phases, uses other moving conditioning variables, or interleaves arbitrary mixing of planes may leave this class.

The competing mixed character \(q_-\) of order \((2,-2)\) is uniform on every teacher fibre. The integer matrix with rows \((2,2)\) and \((2,-2)\) has full rank, so its torus map is onto and sends Haar to the joint product of two Haar probabilities. The true teacher density uses only \(q\) and leaves the marginal of \(q_-\) unchanged. Jensen's inequality shows that any normalized density depending only on \(q_-\) is optimal at the uniform density, including a stack of lifts of this one opposing character at fixed \((D,r)\). A donor-conditional Gaussian with arbitrary affine mean and positive covariance is optimally standard Gaussian by exact conditional moment matching. A context-free full receiver model is also optimally standard Gaussian by the exact pooled law. Each of these controls has the same population floor

\[
\Delta=\mathbb E_{r_1,r_2}[-\log(1-\rho^2 H(r)^2)].
\]

The same floor applies to a single ordinary spherical Möbius boost on the four-dimensional companion with center depending on \((D,\sqrt S)\). The angle law at that context is centrally symmetric. If \(u\) is a unit vector on the sphere and \(b\) is the inverse boost parameter, its spherical volume ratio is \([(1-\|b\|^2)/\|u+b\|^2]^3\). Pairing \(u\) and \(-u\) gives \(\|u+b\|^2\|{-u}+b\|^2\ge(1-\|b\|^2)^2\). The expected inverse log-determinant is therefore nonpositive. This comparison assumes the correct retained radius law and the same spherical chart; a map reading or updating other quantities can escape the result.

For the implemented \(R_i=2.60\), \(R_o=3.40\), \(\tau=.20\), and \(\rho=.70\), the radius integral is two-dimensional. \(S\) has density \(S e^{-S/2}/4\), and \(r_1^2/S\) is independently uniform on \([0,1]\). Restricting to \(2\le S\le6\) and \(1/4\le r_1^2/S\le3/4\) yields the elementary certificate

\[
\Delta\ \ge\ (e^{-1}-2e^{-3})\,[-\log(1-.70^2(25/27)^4)]>0.
\]

When a learned center uses the correct character and the same guard, put \(b(D,r)=\widehat c(D)H(r)\). Its frozen-context excess is exactly

\[
\mathrm{KL}(f_a\|f_b)=\log\left(1+\frac{|a-b|^2}{(1-|a|^2)(1-|b|^2)}\right).
\]

For the opposing single-center control, expectation of its log denominator under the teacher is zero, so its excess is \(-\log(1-|a|^2)-\log(1-|b|^2)\) with its own \(b\). Separate lifts use the same expectation for each separate uniform marginal, adding two nonnegative penalties. These identities permit direct population scoring without Monte Carlo angular noise.

## Obstruction for arbitrary linear charts

At fixed \(D\), let \(X\in\mathbb R^4\) denote the companion and let \(T_j=t_{2j-1}+i t_{2j}\). The centered fourth cumulant in a real direction \(t\) is

\[
\kappa_4(t\cdot X)=\tfrac34\operatorname{Re}\!\left(T_1^2T_2^2\,\overline{c(D)}\right)\mathbb E_r[r_1^2r_2^2 H(r)].
\]

Indeed expansion of \((t\cdot X)^4\) has only the two terms at angular orders \(\pm(2,2)\) whose means differ from Gaussian. Their common binomial coefficient is \({4\choose2}/16\). The covariance is identity, so subtracting the Gaussian fourth moment gives the cumulant. All remaining fourth moments match Gaussian when the corresponding projections contain no such character.

Suppose an invertible linear change makes any two complementary nonempty coordinate blocks independent at this donor. Within-block normalization makes the rows orthonormal. The cross-block covariance is zero, so the two row spaces are mutually orthogonal. Independence implies the directional cumulant polynomial is additive in the two row spaces. In particular its cross second derivative along any nonzero real directions \(A\) and \(B\) from the respective spaces vanishes identically in \(t\). Write \((A_1,A_2),(B_1,B_2)\) for those directions in complex plane notation. The cross derivative of \(T_1^2T_2^2\) has coefficients \(2A_1B_1\), \(2A_2B_2\), and \(4(A_1B_2+A_2B_1)\) on distinct degree-two monomials. The real part after multiplication by a fixed nonzero complex factor vanishes identically only when the holomorphic polynomial is zero. The first two coefficients would force \(A\) and \(B\) into disjoint coordinate planes, making the last coefficient nonzero. This contradicts independence. The argument applies even if the linear transformation depends on the donor.

There is a strictly positive uniform KL floor for the full receiver conditional on \(D\) in this linear-product class, though the numerical value \(\Delta\) applies only to the scoped controls above. For each block split choose row-normalized matrices \(A,B\). The product of their compact Stiefel spaces includes singular stacked coordinates on its boundary. On that compact domain consider the largest characteristic-function factorization discrepancy on the unit balls of dual block vectors. If \(AB^\top\ne0\), the cross second derivative at the origin detects dependence, including at a singular stacked choice. Otherwise the cumulant argument detects dependence arbitrarily near the origin. The discrepancy is therefore positive throughout the compact space. It is continuous in row frames and in the phase of \(c\), which ranges over a compact circle with fixed nonzero magnitude. Its minimum is positive. For nonsingular stacked coordinates, the best product is the product of true marginals. The characteristic discrepancy is at most twice the total variation distance to the true marginal product, giving KL at least one-half the squared discrepancy by Pinsker's inequality. This proves positive uniform separation without solving the minimization. A chart that depends on the realized receiver radii or other receiver measurements is outside the linear-product class considered here.

## CPU evaluation and provenance

The radial 144-node piecewise quadrature gives \(\Delta=0.4444883978\) nats per four-dimensional receiver and donor-aligned first character amplitude \(\mathbb E_r|a|=0.5664721451\). The quoted floor differs by \(4.78\times10^{-11}\) nats from 72 nodes. A 192-by-192 angular grid on 20 fibres checks each marginal, the mixed and opposing moments, entropy, and the quartic projection identity, with largest discrepancy \(9.03\times10^{-16}\). Dense FP64 ambient Jacobian checks on 54 forward or inverse maps include a zero plane, both zero planes, two radial taper boundaries, an extreme small radius, and an inactive tail. The largest state round-trip error is \(4.45\times10^{-16}\), inverse Jacobian product defect \(2.84\times10^{-15}\), analytic log-determinant discrepancy or closure error \(1.78\times10^{-15}\), and discrepancy against the independently evaluated normalized density \(4.00\times10^{-15}\). Sampled singular values range from 0.1134 to 8.136. These are sample diagnostics and do not establish numerical stability at untested precisions or depths.

Three independent CPU seeds fit the center by normalized NLL with 16,384 training and 12,288 separately drawn held states per seed, 832 Adam updates, and raw Gaussian \(D\) as the sole center-network input. The mixed and opposing fits use 338 parameters. Separate order-two lifts use 372 parameters because the same trunk supplies two complex centers. The correct mixed lift had population excess 0.001306–0.002138 nats after donor and radial quadrature, with maximum quadrature refinement change \(5.24\times10^{-5}\). Held excess was 0.000706–0.002679 nats, with per-seed sampling SE 0.000462–0.000589. The opposing lift gave population excess 0.444551–0.444587, and the separate lifted control 0.444554–0.444797. All three fitted families agree between their elementwise likelihood and explicit inverse log-determinant within \(2.89\times10^{-15}\) on their held sets. The fitting experiment supplies the correct versus opposing character, prespecified guard, and companion chart. It measures readout learning and isolates a representation difference on a known distribution, leaving harmonic and plane discovery open.

The density is an integer pullback of a circular joining-density construction. This distributional mechanism belongs to the circular copula literature, and the base circle Möbius flow is also established. The contribution here is a scoped Cartesian likelihood fixture with an explicit balanced guarded realization, arbitrary-linear product obstruction, and matched raw-donor fit. [Jones, Pewsey, and Kato, circular joining densities](https://www.ism.ac.jp/editsec/aism/pdf/art_10.1007_s10463-014-0493-6.pdf) · [Wehrly and Johnson, angular dependence](https://academic.oup.com/biomet/article-abstract/67/1/255/276528) · [Rezende et al., torus and sphere flows](https://proceedings.mlr.press/v119/rezende20a.html)

Use the [teacher evaluator](../../src/evaluators/mixed_harmonic_teacher.py), [CPU runner](../../experiments/mixed_harmonic_teacher_checks.py), and [archived result](../../experiments/results/mixed_harmonic_teacher_checks.json).
