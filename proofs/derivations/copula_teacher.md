# A guarded joint teacher with Gaussian pooled law

The [aligned-anchor companion chart](orthogonal_anchor_transport.md) can vary all signed coordinates while keeping the conditional copula of its active coordinates fixed. This fixture isolates that restriction. The receiver has exactly Gaussian pooled law and Gaussian conditional means and covariances. Its donor-conditioned law nevertheless has an angular dependence detectable by a bounded sign statistic after any fixed planar change of linear coordinates. Conditional copulas have a standard formulation in terms of conditional marginals. [Patton, 2006](https://public.econ.duke.edu/~ap172/Patton_IER_2006.pdf)

## Explicit teacher and normalized likelihood

Sample \(D,X,Y\) independently standard Gaussian, and write \(z=X+iY=r e^{i\theta}\). The donor \(D\) stands for side information held fixed by all transforms under comparison. Set \(\omega(D)=2\pi\Phi(D)\), where \(\Phi\) is the standard normal CDF. It is uniform and independent of the receiver radius. Let \(q=6\) and choose \(c\in\mathbb C\), \(|c|<1\). With a smooth radial taper \(g(r^2)\in[0,1]\) supported on \(r<R_1\) and \(\tau>0\), define

\[
 a=c e^{i\omega(D)} H(r),\qquad H(r)=g(r^2)\left(\frac{r}{\sqrt{\tau^2+r^2}}\right)^q .
\]

The lift of the standard circle Möbius map \(M_a(w)=(w+a)/(1+\bar a w)\) is

\[
 F(D,z)=\left(D,z\exp\left[-\frac{2i}{q}\arg(1+\bar a e^{iq\theta})\right]\right).
\]

The argument has a unique smooth branch in the open right half-plane. The offset is directly \(\bar c e^{-i\omega}g(|z|^2)(z/\sqrt{\tau^2+|z|^2})^q\), which extends across \(z=0\). The forward transformation holds \(D,r\) fixed. For each such fibre the angular lift has strictly positive derivative, a \(2\pi\)-periodic increment, and winding one. The inverse uses \(-a\) and the same branch. Indeed, the compositions have identity \(q\)-th angular power because \(M_a^{-1}=M_{-a}\). Their angle lifts can differ from identity only by a continuous multiple of \(2\pi/q\). Scaling \(c\) continuously to zero makes that multiple identically zero. This applies in both directions. No radius or routing parameter needs to be stored. The scalar determinant is the circle derivative \((1-|a|^2)/|1+\bar a e^{iq\theta}|^2\), with a continuous extension of one at the origin. Derivatives through \(D,r\) occur only in off-diagonal blocks of the full coordinate Jacobian. Cartesian polar factors cancel at equal radii. The guard makes the map identity for \(r\ge R_1\).

Write \(\phi_D\) for the conditional angle of \(a\), including the fixed phase of \(c\), and \(\alpha(r)=|c|H(r)\). The teacher receiver density at fixed \(D\) in Cartesian coordinates is standard bivariate Gaussian times

\[
 w_D(x,y)=\frac{1-|a|^2}{|1-\bar a e^{iq\theta}|^2}.
\]

This integrates to one on every radius fibre because it is a Poisson kernel with integer angular frequency. It has angular Fourier frequencies only at multiples of six. In particular conditional means vanish and covariances are identity even after integrating the unchanged Gaussian radius. Averaging the conditional density over uniform \(\phi_D\) gives exactly the unconditional bivariate Gaussian. An unconditional model has no improvement available over that base. A Gaussian conditional comparator with any mean and positive covariance is optimally standard Gaussian for each \(D\), by exact first- and second-moment matching in its cross entropy. Its excess conditional NLL is

\[
 \mathbb E_R[-\log(1-\alpha(R)^2)]
\]

in nats. The Poisson Fourier identity gives this formula by integrating \(\log|1-\bar a e^{iq\theta}|\) against the teacher.

## A uniform sign certificate for fixed planar linear preprocessing

Let two linearly independent readout normals make angle \(\eta\in(0,\pi)\) after normalization. A rotation of the origin of \(\theta\) has no effect on the argument since \(\phi_D\) is uniform. The sign product at angle \(\theta\) is \(G_\eta(\theta)=\operatorname{sgn}(\cos\theta)\operatorname{sgn}(\cos(\theta-\eta))\). Each sign is exactly balanced at each \(D\) by central symmetry. A conditional product comparator on these two linear coordinates has independent signs, even when both its marginals are fitted arbitrarily. The minimum discrete KL among product laws therefore has both marginals balanced. At correlation \(b(D)\) this KL is \(\tfrac12[(1+b)\log(1+b)+(1-b)\log(1-b)]\ge b^2/2\).

The sign product is \(\pi\)-periodic. In one period it has a single disagreement interval of length \(\eta\) starting at \(\pi/2\). Its Fourier constant is \(1-2\eta/\pi\), and the sixth coefficient has magnitude \(2|\sin(3\eta)|/(3\pi)\), by integrating the indicator of that interval. Let \(m=\mathbb E_R\alpha(R)>0\). After averaging over the independent radius, the first phase Fourier coefficient of \(b(D)\) is the sixth coefficient of \(G_\eta\) times \(m\). Parseval and the preceding discrete KL bound give, uniformly in the chosen invertible fixed linear frame,

\[
 D(P\|Q_{\rm product,linear})\ \ge\
 \frac12\left(1-\frac{2\eta}{\pi}\right)^2
 \frac{4m^2}{9\pi^2}\sin^2(3\eta)
 \ \ge\ \frac{4m^2}{9\pi^2}\quad (m^2\le 1/2).
\]

In the last inequality put \(t=\eta-\pi/2\), use \(\sin^2(3\eta)=\cos^2(3t)\ge1-9t^2\), and collect the nonnegative \(t^2\) term. Here \(Q_{\rm product,linear}\) denotes laws whose conditional distributions become a product after the fixed planar transform. The bound grants arbitrary conditional marginals and holds for nonorthogonal as well as orthogonal fixed preprocessors. Any discrepancy in the modeled donor marginal adds a nonnegative chain-rule term. Translations of either transformed coordinate do not change the product class.

There is a stronger matched guard statement for an orthogonal planar frame. Set \(E=\{|X|<B,|Y|<B\}\) in that frame with \(B>R_1\). The teacher disk lies inside \(E\) under every such frame. The teacher preserves the event \(E\) and is identity on its complement. At every \(D\) its probability is the Gaussian value \(p_E=(2\Phi(B)-1)^2\). A guarded coordinatewise control with each active interval preserved is conditionally product on \(E\) from the Gaussian base, once its shared immutable context is supplied. The tails of both compared axes vanish on this event. Reflection symmetry of the Gaussian square gives zero sign correlation outside it. Thus the teacher correlation inside \(E\) is the full correlation divided by \(p_E\). Applying KL data processing inside \(E\) and multiplying by \(p_E\) gives

\[
 D(P\|Q_{\rm guarded,orthogonal})\ \ge\ \frac{4m^2}{9\pi^2p_E}.
\]

This event proof does not cover a control with a changing context variable, a changing orthogonal frame on the same fibre, a nonorthogonal preprocessor with arbitrary unmatched box guards, or a stack with another geometry between coordinatewise stages. It also does not replace the base by a conditionally dependent distribution.

Even a context-adaptive planar linear preprocessor cannot make the full conditional teacher law exactly independent. Conditional covariance is identity, so any two putatively independent transformed coordinates must have orthogonal normals. After rescaling, test them as a rotated pair \(U,V\). Let \(A=\mathbb E[(U+iV)^6\mid D]\), with positive magnitude \(\mathbb E_R[R^6\alpha(R)]\). The angular harmonics of degrees one to five all vanish. The mixed target moments are \(\mathbb E[U^4V^2\mid D]=3-\operatorname{Re}(A)/32\) and \(\mathbb E[U^5 V\mid D]=\operatorname{Im}(A)/32\), by expanding the two angular monomials. Independence would give 3 and 0 from their Gaussian second and fourth moments and their central symmetry. Both equalities cannot hold. This qualitative statement does not extend the uniform numerical lower bound to context-adaptive nonorthogonal frames.

## A useful limit of the benchmark

A plain circle Möbius comparator at fixed \(r,D\) also cannot improve over Haar on the sixth-harmonic teacher. If its center is \(b\), expand its log angular density in harmonics and integrate against the teacher. This gives

\[
 \mathbb E_P\log f_b(\theta)
 =\log(1-|b|^2)-\frac13\log|1-\overline b^{\,6} a|
 \le\frac23\log(1-|b|^2)\le0 .
\]

The lower bound \(|1-\overline b^{\,6}a|\ge1-|b|^2\) gives the inequality. Fixed-\(r,D\) compositions of ordinary circle Möbius maps remain in the same family. A rotation whose angle depends only on \(r,D\) maps the fibre’s Haar law to itself. This fixture evaluates a lifted angular character or a sufficiently nonlinear joint composition. A negative result for a first-harmonic benchmark arm cannot on its own establish a failure to model all kinds of companion dependence.

## Controlled CPU likelihood comparisons

For \(r\le1.75\) the taper is one. It transitions by a \(C^2\) polynomial in \(r^2\) to zero at 2.4, strictly inside the square with \(B=2.5\). The CPU teacher uses \(\tau=0.27\) and \(c=0.62 e^{0.36i}\). It compares independent output and input samples, and checks full ambient Jacobians at regular points, zero plane, and guard boundaries. Largest FP64 state closure error is \(7.78\times10^{-16}\), largest inverse Jacobian product error \(2.00\times10^{-15}\), and largest determinant or direct normalized likelihood discrepancy \(3.97\times10^{-15}\). Outside the guard the tested displacement is exactly zero in floating point.

The radial quadrature gives \(m\approx0.4069834\). Explicit left/right comparison sums use the monotonicity of the increasing softened radius factor and decreasing radial taper on each subinterval. They enclose \(m\) between approximately 0.4065281 and 0.4074378, with a resulting conservative fixed linear sign lower bound of 0.00744 nats. The guarded orthogonal sign bound from radial quadrature is approximately 0.00765, and exact best conditional affine Gaussian excess is approximately 0.233127 nats. The sign proof remains valid with any mathematically certified lower estimate of \(m\); these comparison sums are evaluated in FP64.

For the matched guarded oracle, give the coordinatewise comparator the exact teacher marginals at each \(D,E\), and give it the exact teacher law outside \(E\). This normalized oracle is at least as strong as a fitted guard-preserving product control. Its excess is \(p_E\) times the conditional mutual information inside the square. Quadrature gives 0.20057834 nats per sample. For the Cartesian product comparator on the full plane with donor context retained, the exact tail identity for a marginal ratio is \(m_{\mathrm{full}}(x)=1-\sqrt{p_E}+\sqrt{p_E}\,m_E(x)\) for \(|x|<B\), and one elsewhere. Subtract the two marginal KLs computed from these ratios from the radial Gaussian excess. Its result is 0.20098079 nats. The 176/224-node refinements differ by \(5.5\times10^{-9}\) nats or less in their means. At the final resolution direct guarded conditional integration and this entropy identity agree within \(1.08\times10^{-8}\) nats for each tested context. An initial direct wide-square quadrature had worse resolution and is retained in the first archive. The refined tight-square computation uses exact Gaussian tails for the full-product estimate.

Three joint fits estimate the complex center from scratch using normalized negative log likelihood. They know the harmonic order, radial envelope and donor phase features. Each uses 16,384 training and 8,192 independently generated held draws. The exact radial-integrated held excesses for the learned joint map are \(9.02\times10^{-6}\) to \(3.51\times10^{-5}\) nats. The matched guarded conditional-product oracle gives 0.19972–0.20600 nats on the same held samples, with sampling standard errors about 0.0068–0.0069. Conditional affine Gaussian excess was 0.23301–0.23774 nats on those held samples. One very small fitted joint sample score is below zero by less than its sampling standard error; the exact population score is nonnegative. The fits establish learnability of the effective center under a known phase law and radial envelope. They do not measure invention of that phase law from unrestricted raw sequences.

Use the [teacher implementation](../../src/evaluators/copula_teacher.py), [fit runner](../../experiments/copula_teacher_checks.py) and [quadrature runner](../../experiments/copula_teacher_quadrature.py) in the project environment. All results are in [the fit archive](../../experiments/results/copula_teacher_checks.json) and [the quadrature refinement](../../experiments/results/copula_teacher_quadrature.json). No GPU or real data is involved.
