# A normalized likelihood witness for radius-conditioned receiver routing

The [receiver shear](recoverable_metric_receiver.md) sends donor-radius information to designated receiver phases with an explicit inverse. Its determinant is one, so sending independent Haar phases through it leaves their conditional density unchanged. A guarded phase preload resolves this obstruction while preserving the joint integer frame. The resulting separation concerns a stated class of radius-conditioned broadcast decoders.

## Transport and exact normalization

Take \(H\) cyclic groups of two Cartesian planes, with physical angles \(\theta\in\mathbb T^N\), \(N=2H\), and radii \(r\in[0,\infty)^N\). Write \(s_i=\theta_{i,+}+\theta_{i,-}\), \(d_i=\theta_{i,+}-\theta_{i,-}\), and \(\alpha=K\theta\), \(\beta=L\theta\), where \(\alpha_i=s_i+d_{i-1}\), \(\beta_i=s_i-d_{i-1}\). The integer frame satisfies \(KK^\top=LL^\top=4I\), \(KL^\top=0\). Its stacked real matrix is full rank and hence defines a surjective torus homomorphism. It pushes physical Haar measure to product Haar in \((\alpha,\beta)\) even though integer invertibility on the torus is unnecessary. The actual forward and inverse move physical angles using real lifts.

For \(a\in(-1,1)\), let \(M_a(z)=(z+a)/(1+az)\) on the unit circle and \(\Delta_a(\phi)=-2\arg(1+a e^{i\phi})\), so \(M_a(e^{i\phi})=e^{i(\phi+\Delta_a(\phi))}\). The denominator lies in the open right half-plane. Set

\[
w_i=(f^2+(r_{i,+}^2+r_{i,-}^2)/2)^{-1},\quad
u_i=w_i r_{i,+}r_{i,-},\quad \ell_i=w_i+w_{i-1},
\]
\[
E_i=(1+\eta\sum_{j\in\{i-1,i\}}(r_{j,+}^2+r_{j,-}^2))^{-1/2},\qquad
G_i=\frac{\ell_i}{\sqrt 2(\ell_i+\mu)}u_i u_{i-1} E_i .
\]

The constants \(f,\mu,\eta\) are positive. Choose \(A_i=\rho_A G_i\), \(C_i=\rho_C G_i\), where \(0<\rho_A,\rho_C<1\). First apply the \(K^\top/4\) lift of \(\Delta_{A_i}(\alpha_i)\) to all physical angles. Then apply the \(K^\top/4\) lift of \(\kappa_i(r)\Delta_{C_i}(\beta_i)\). The radius readout \(\kappa\) is the same one as in the receiver shear. On the quotient this is

\[
 (\alpha,\beta)\longmapsto
 \big(\arg M_A(e^{i\alpha})+\kappa(r)\odot\Delta_C(\beta),\,\beta\big).
\]

The inverse subtracts the shear and then uses \(M_{-A}\), lifting both increments with \(K^\top/4\). It reads the same radii, and holds for the full state independently of the torus covering. In Cartesian coordinates each complex phase offset is a product of four Cartesian phasors softened by \(w_i,w_{i-1}\) and multiplied by \(\rho_A E_i\ell_i/[\sqrt2(\ell_i+\mu)]\) or its \(C\) counterpart. Each product contains its exact zero factors. These expressions extend smoothly across zero planes before evaluating the angle, remain in the principal right-half-plane branch, and define the explicit forward and inverse everywhere. Both maps have bounded Cartesian derivatives by the previous guard argument, with the preload corresponding to the case of a constant multiplier. The numerator and determinant remain well defined at zero planes without selecting phases.

The preload has positive Jacobian determinant \(\prod_i [ (1-A_i^2)/|1+A_i e^{i\alpha_i}|^2 ]\) before the shear, and the shear determinant is one. In \((r,\theta)\) the radial block is \(I\) and Cartesian volume weights cancel because the radii are fixed. Positivity and the formula extend to zero planes by continuity. The factorization and inverse are direct. The factored attention contraction for the radius readout uses \(O(Hs^2)\) arithmetic at query and value width \(s\). The implemented lookup uses dense \([H,s^2]\) by \([s^2,s]\) operations for the tags and thus \(O(Hs^3)\) arithmetic as \(s\) varies. Summing the reshaped \(s\)-by-\(s\) tag arrays along each coded axis would reduce the lookup to \(O(Hs^2)\) as well.

For the probability experiment, take \(d=s^2\), \(H=3d+17\) groups. The \(d\) designated donors precede separated receivers, each preceded by a spacer. Every physical radius is sampled from an absolutely continuous law. In compact energy coordinates \(e_j=r_j^2/(1+r_j^2)\), the designated donor-minus coordinates are drawn via \(p_j=\tanh(\lambda(e_{j,-}-1/2))\), where \(p\) is uniform on the \(d\)-ball of radius \(R<\tanh(\lambda/2)\). The remaining energies \(\zeta\) are independent uniforms on intervals of common half-width \(h\) around specified interior centers, and \(\theta\) is independent Haar. The base Cartesian log density on this support is

\[
-N\log\pi-\log V_d(R)-(N-d)\log(2h)
-2\sum_{j=1}^N\log(1+r_j^2)+\sum_{\mathrm{donors}\,j}\log[\lambda(1-p_j^2)],
\qquad V_d(R)=\pi^{d/2}R^d/\Gamma(1+d/2).
\]

This follows from \(de_j/dr_j=2r_j/(1+r_j^2)^2\) and \(d^2x_j=r_j\,dr_j\,d\theta_j\), with density zero outside the stated radial support. This base has positive density in an open Cartesian set of the full ambient dimension. The transport is a global diffeomorphism and the density has compact radial support.

Let \(f_a(t)=(1-a^2)/|1-ae^{it}|^2\). The conditional angular density relative to physical Haar after the transport is

\[
 \prod_i f_{A_i}\big(\alpha_i-\kappa_i\Delta_{C_i}(\beta_i)\big).
\]

This multiplies the unchanged base radial density to give an exact normalized Cartesian density. The inverse Jacobian yields the same formula. In quotient coordinates each \(\beta_i\) is Haar and \(\mathbb E[e^{i\alpha_i}\mid\beta,r]=A_i e^{i\kappa_i\Delta_{C_i}(\beta_i)}\) by the geometric series for \(f_a\). The conditional joint KL from Haar is \(-\sum_i\log(1-A_i^2)\) at each radius. Indeed, integrating \(\log|1-ae^{it}|\) against \(f_a(t)\) gives \(\log(1-a^2)\) by the absolutely convergent Fourier series. The shifts by the shear leave the conditional angular entropy unchanged.

## A quantitative receiver decoder

Index the donors and receiving groups by pairs \((u,v),(a,b)\in\{1,\ldots,s\}^2\). A \(C^2\) plateau replacement for the radius tags gives exact one-hot key and value codes on small energy intervals, and zero code on the spacers. Interval half-width \(h=0.15\) times the tag radius lies inside the flat part. Donor payloads use the \(p\) coordinate, and the receiver and predecessor radii depend only on \(\zeta\). The exact contracted readout at the designated receivers is \(Mp\) with

\[
 M_{(a,b),(u,v)}
 =\frac{(1+c\,{\bf1}_{a=u}){\bf1}_{b=v}}{H+cs},
 \qquad c=\frac{\gamma}{1+\sigma^2}>0 .
\]

The factor matrix is \(({\bf1}{\bf1}^{\top}+cI)\otimes I\) divided by \(H+cs\), which gives \(\sigma_{\min}(M)=c/(H+cs)\) for \(s>1\). The predecessor code is zero. At each designated receiver \(i\), \(\kappa_i=\tanh(b_i(\zeta)+g(Mp)_i)\) for a local baseline \(b_i=\tfrac12\log(w_i/w_{i-1})\) and positive \(g\). The coefficients \(A_i,C_i\) at these receivers depend only on \(\zeta\).

Use the bounded observable \(O_i=\sin(\alpha_i)\operatorname{sgn}(-\sin\beta_i)\). For \(C_i>0\), this sign agrees almost everywhere with the sign of \(\Delta_{C_i}\). The receiver moment as a function of \(t=b_i+g(Mp)_i\) is

\[
 m_i=A_i\,\mathbb E_\beta[\sin(\tanh(t)|\Delta_{C_i}(\beta)|)],\qquad
 \frac{dm_i}{dt}
 =A_i\operatorname{sech}^2(t)\mathbb E_\beta[|\Delta_{C_i}(\beta)|\cos(\tanh(t)|\Delta_{C_i}(\beta)|)] .
\]

Here \(0<C_i\le \rho_C/\sqrt2<1/\sqrt2\), hence \(|\Delta_{C_i}|\le 2\arcsin(C_i)<\pi/2\). Compact positive radius intervals keep \(A_i,C_i\) above zero and \(t\) bounded uniformly in \(p,\zeta\) at a fixed fixture size. The scalar derivative is bounded below by \(a_*>0\). Specifically, if \(C_i\in[C_-,C_+]\), the Haar event \(|\sin\beta|\ge 1/2\) gives \(\mathbb E|\Delta_{C_i}|\ge(4/3)\arctan(C_-/[2(1+C_+)])\). Bound \(A_i,C_i\) from the known energy intervals, \(|t|\le |b_i|+gR\|M_i\|\), and the cosine from below by \(\cos(2\arcsin C_+)\). The diagonal structure in \(t\) and the minimum singular value of \(M\) imply

\[
 \|m(p,\zeta)-m(q,\zeta)\|_2 \ge \ell\,\|p-q\|_2,\qquad
 \ell=g a_*\,\sigma_{\min}(M)>0 ,
\]

with no assumptions about angles away from the receivers. In particular \(\ell\) certifies an identifiable conditional response over the entire payload ball. Its value depends on fixture size.

## Average excess likelihood under radius-only broadcast cuts

Consider comparison laws \(Q\) whose conditional joint law of \((K_i\theta,L_i\theta)\) over the designated receiver indices varies with \(p\) only through a deterministic measurable transcript \(S_\zeta(p)\), given all physical radii and with \(\zeta\) supplied. Each of these quotient pairs lives on the physical planes of receiver \(i\) and its predecessor. Allow an arbitrary conditional decoder of this transcript and the nuisance. A sufficient architectural condition is radius preservation, a base whose angles are independent of the payload conditional on the nuisance, and an ancestry cut for these physical receiver and predecessor planes with radius-only broadcast quantities and local phase cones avoiding any other donor-radius paths. Then the base angle law and the local inputs after conditioning radii depend on the payload only through the stipulated input paths. For flows that change radial coordinates the conditional factorization must be justified separately. Phase-dependent transmitted summaries, an angle base depending on undisclosed radii, and direct donor paths may also invalidate the factorization.

The radius preservation clause avoids a conditioning artifact. Let \(P\), \(S\sim\mathcal N(0,1)\), and a Haar angle \(\Theta\) be independent, with \(P\) a scalar payload in an open interval and \(S\) a nuisance log radius. The explicit invertible triangular map keeps \(P,\Theta\) and replaces \(S\) by \(\widetilde S=S+P\cos\Theta\), with no direct payload dependence in the receiver angle. Yet its conditional angular density at output radius \(\widetilde S=s\) is proportional to \(\exp(-(s-P\cos\Theta)^2/2)\). The ratio of the densities at angles \(0\) and \(\pi\) is \(\exp(2sP)\). Thus a path argument for the receiver phase alone does not establish a conditional likelihood theorem.

For any such \(Q\), the KL chain rule drops its radial KL and data processing restricts its angular KL to the receiver observables. Since \(\|O\|_2\le\sqrt d\), the difference in its means is bounded by \(2\sqrt d\) times total variation. Pinsker's inequality therefore gives

\[
 D(P\|Q)\ \ge\ \frac{1}{2d}\mathbb E_{p,\zeta}\|m(p,\zeta)-m_Q(S_\zeta(p),\zeta)\|_2^2 .
\]

This inequality allows arbitrary correlations between the decoder's angular outputs. If the joint KL is infinite the lower bound is automatic. Otherwise the factorization is applied on \(P\)-almost every radius.

**Affine payload transcript.** Suppose \(S_\zeta(p)=W_\zeta p+b_\zeta\), with rank at most \(k<d\), followed by an unrestricted decoder that can depend on \(\zeta\). The posterior of \(p\) on each affine fiber is uniform on its ball cross-section. Its mean is the orthogonal projection into the row space, by rotational symmetry. Averaging the squared residual gives at least \((d-k)R^2/(d+2)\), since the second moment in each orthogonal coordinate under the uniform \(d\)-ball is \(R^2/(d+2)\). Apply the pairwise conditional variance identity to \(m\) and to \(p\), using independent copies given \(S,\zeta\). The lower Lipschitz bound gives \(\mathbb E\operatorname{Var}(m\mid S,\zeta)\ge\ell^2\mathbb E\operatorname{Var}(p\mid S,\zeta)\), where vector variance means the sum of coordinate variances. Conditional expectation minimizes squared loss. Thus

\[
 D(P\|Q)\ \ge\ \frac{\ell^2(d-k)R^2}{2d(d+2)} .
\]

For example a pooled vector for each of two parity-labeled donor groups supplies separate sums per value lane and has rank \(2s\). The certificate applies to any choice of affine payload encoder of that rank, even if fitted anew and dependent on \(\zeta\), on condition that the stipulated factorization holds.

**Bounded nonlinear transcript.** More generally let the transcript take values in \([-T,T]^k\), \(k<d\), and require the decoder's receiver mean to be \(L\)-Lipschitz in the transcript with constants \(T,L\) uniform in \(\zeta\) and in the comparison class. Cover the transcript cube by at most \((1+2TL\sqrt{k}/\varepsilon)^k\) cells of image diameter at most \(\varepsilon\), taking one representative per nonempty cell. When the mean error is at most \(\varepsilon\), \(m(p,\zeta)\) is within \(2\varepsilon\) of the representative mean. If the latter set is nonempty, use any of its preimages as center. Each corresponding subset of the payload ball fits in a ball of radius \(4\varepsilon/\ell\) by the lower Lipschitz bound. Conditional on \(\zeta\), the probability of such low error is at most

\[
 (1+2TL\sqrt{k}/\varepsilon)^k\left(\frac{4\varepsilon}{\ell R}\right)^d .
\]

Choose \(\varepsilon>0\) small enough to make this bound at most \(1/2\), possible since \(k<d\). Then \(D(P\|Q)\ge\varepsilon^2/(4d)\), uniformly over this comparison class. A constant decoder can be handled by the single-ball case. This gives a likelihood separation without linearity under prescribed regularity.

**Why a derivative-rank obstruction on its own does not give a population gap.** The target densities at fixed \(\zeta\) are continuous in \(p,\zeta,\theta\) on compact sets and uniformly positive. Partition the payload ball into arbitrarily small cells, keep disjoint compact interiors with omitted probability as small as desired, and give each retained cell a distinct scalar label. Smooth bumps on disjoint neighborhoods produce a scalar transcript constant at that label on each compact interior. A smooth scalar decoder can select the target normalized angular law evaluated at a representative payload of each cell, smoothly mixing it with a fixed base law outside small disjoint neighborhoods of the labels. On retained cells uniform continuity of the target log density makes the KL arbitrarily small. The omitted set contributes at most its probability times a uniform log-density-ratio bound, because the decoder is a convex mixture of uniformly positive bounded densities. This gives arbitrarily small average KL for a smooth scalar transcript in the unrestricted distribution decoder class. The decoder regularity constants need not remain bounded. This example concerns the distribution decoder class of the separation, with no assertion that the smooth mixtures are realized by the invertible architecture.

## Oracle comparison and independent checks

For the two-parity pool \(W\) at \(s=4\), take \(v=(e_{(1,1)}-e_{(3,1)})/\sqrt2\) in its null space. A stronger observer sees \(\zeta\) and \(p_\perp=(I-vv^\top)p\), which includes all information in \(Wp\) and hides only one of 16 payload coordinates. Conditioned on \(p_\perp,\zeta\), the hidden scalar \(t=p\cdot v\) is uniform on \([-\sqrt{R^2-\|p_\perp\|^2},+\sqrt{R^2-\|p_\perp\|^2}]\). The two perturbed readouts in \(Mv\) correspond to the same value lane in two different keys. At one affected receiver take the optimal conditional density under this disclosure, the mixture \(\bar P\) of the true normalized receiver density over \(t\). The KL identity

\[
 \mathbb E_t D(P_t\|Q)=\mathbb E_t D(P_t\|\bar P)+D(\bar P\|Q)
\]

shows that even this stronger observer has irreducible information loss. The one-receiver projected loss is a lower bound for the joint loss with the original parity pool. At any positive hidden interval radius, \(\kappa_i\) changes strictly with the hidden scalar and the receiver has a positive first harmonic. Hence \(\mathbb E_t D(P_t\|\bar P)>0\) there. A full-payload observer using the teacher has zero excess. For the mixture, subtract its entropy deficit to Haar from the fixed Poisson entropy deficit \(-\log(1-A_i^2)\). The archived code integrates this normalized mixture by Gauss–Legendre quadrature in \(t\) and a periodic angular grid. It also checks the simpler decoder obtained by setting \(t=0\).

Reproduce the CPU checks with `python -m experiments.recoverable_receiver_likelihood_checks` in the project environment. The script refuses to overwrite [the existing result](../../experiments/results/recoverable_receiver_likelihood_checks.json). The [teacher and transport](../../src/evaluators/recoverable_receiver_likelihood.py) use distinct NumPy and PyTorch implementations. At the 130-plane setting, tested Cartesian change-of-variables log densities agree within \(5.69\times10^{-14}\). Full ambient FP64 Jacobian checks at 58 planes, including a zero plane and independently sampled inputs and outputs, show maximum individual determinant discrepancies of \(5.78\times10^{-15}\). An independent \(116\)-coordinate Cartesian-to-energy/payload/angle Jacobian exactly reproduced the floating-point radial normalization value in the tested case.

The certified affine rank-eight excess is \(7.80\times10^{-10}\) nats per sample for the joint angular density, using \(\ell\ge 3.95046\times10^{-4}\). Across 240 independent radius disclosures the stronger rank-fifteen mixture oracle had a mean excess of \(1.89910\times10^{-5}\) nats at one affected receiver, with sample standard deviation \(1.43374\times10^{-5}\). The point decoder excess was \(1.89957\times10^{-5}\). The maximum difference between 32- and 64-node oracle scores was \(4.01\times10^{-14}\), a numerical convergence check. The fixture's expected full joint excess over radius-matched Haar was 8.72692 nats and the average on 8,192 independent teacher draws was 8.72377 nats. The joint Haar comparison includes all preload phase factors. The substantially smaller disclosure penalty measures only information about the hidden donor contrast for one affected receiver.

## Gain calibration and fitting the effective mixing

A separate [runner](../../experiments/recoverable_receiver_likelihood_fit.py) repeated the disclosure experiment on 160 paired radius draws with metric gains 24, 96, 192, 384, and 768. The mean one-receiver excesses were \(1.917\times10^{-5}\), \(2.486\times10^{-4}\), \(7.058\times10^{-4}\), \(1.662\times10^{-3}\), and \(2.996\times10^{-3}\) nats. Their Monte Carlo standard errors were \(1.03\times10^{-6}\), \(1.63\times10^{-5}\), \(6.35\times10^{-5}\), \(1.95\times10^{-4}\), and \(4.18\times10^{-4}\) nats. At gain 768 some hidden intervals correspond to near-saturated shears. One raw excess was \(-2.78\times10^{-17}\) from numerical cancellation, and the maximum 32/64-node difference was \(4.77\times10^{-12}\). Gain changes the target density and the Cartesian conditioning bound. This calibration alone gives no preference for larger gain on other targets.

At gain 192 we fit the shift at each of the 16 designated receivers by normalized phase negative log likelihood. We sampled exactly in the quotient from the conditional density above and supplied the fitted models with the same known local offsets, guards, and receiver locations. We initialized the effective linear coefficients at zero and did not supply the teacher's mixing weights to the optimizer. The full model uses the 16 payload coordinates. Two pooled controls use the eight disclosed parity sums, with linear predictors on the sums or on the sums and their squares. The latter matches the full model's 256 coefficients. There are three independent seeds, each with 32,768 training and 8,192 held draws. Coefficients were fit with L-BFGS and derivatives checked against directional finite differences.

The joint held loss sums over the 16 receiver quotient pairs. We report the exact Poisson KL in \(\alpha\) integrated numerically over 32 Haar \(\beta\) nodes, then average the resulting conditional scores over held radii. For true and fitted centers separated by \(\delta\) at a given \(\beta,r\), this exact \(\alpha\)-KL is \(\log[1+2A^2(1-\cos\delta)/(1-A^2)^2]\), using the Poisson Fourier identity. Held KL was 0.003715–0.004142 nats for full information, 0.008434–0.008515 for the affine parity control, and 0.010269–0.010598 for the quadratic parity control. Direct held sample likelihood ranked the fits in the same order in every seed. The relative Frobenius error of the fitted full mixing was 18.3–19.3 percent. The full and affine optimizations met their convergence stopping conditions. Quadratic optimization reached the preset 60-iteration limit in each seed with maximum coordinate gradients at most \(2.40\times10^{-7}\). The comparison fits effective routing from observations with known phase families and known local descriptors. It leaves from-scratch estimation of these quantities open. Reproduce with `python -m experiments.recoverable_receiver_likelihood_fit` and see the [raw output](../../experiments/results/recoverable_receiver_likelihood_fit.json) for each seed.
