# A small angular bias excludes arbitrary angle preservation

## Extension of the original fixture

Keep the original [energy map and signed angular teacher](radial_angle_joint_teacher.md) and all its parameters. In a separate variant let \(g(U)=\sin^2(\pi U)\) and replace the center by

\[
a_b(E,W)=g(U)\,[b-\rho w e^{4\pi iU}],\qquad b=.16 .
\]

The original target is \(b=0\). Since \(b+\rho=.92<1\), the same right-half-plane branch, explicit quadratic energy inverse, and negative-center angular inverse apply to this variant. The added term still vanishes quadratically in energy at zero, so the same Cartesian smoothness argument applies. The fourth harmonic preserves zero conditional receiver means and isotropic covariance. The original mean-matched energy law remains non-Gaussian while the overall covariance remains \(I_4\).

## Arbitrary angle-preserving controls

Let \(u=e^{i\theta}\) be the output receiver unit phasor. The first fourth-character moment is

\[
\mathbb E[u^4\mid W]=\mathbb E[a_b(E,W)\mid W]=b/2.
\]

The signed term averages to zero by the polynomial argument of the original fixture. Thus even a flow allowed to transport energies arbitrarily and modify the donor cannot reproduce the target if it preserves the receiver angle from a uniform base. By data processing and Pinsker, the bounded test \(u^4\) gives the analytic positive floor \(D_{\rm KL}\ge b^2/8=.0032\) nats. The stronger exact marginal lower bound is \(D_{\rm KL}(p_\Theta\|H)\). If the flow also copies \(W\), the bound is \(\mathbb E_W D_{\rm KL}(p_{\Theta|W}\|H)\). Both bounds are the information projections under their stated angular marginal constraints. For the donor-copying class it is attained by choosing the target conditional energy given \(W,\Theta\) and using a scalar conditional CDF transport. This is a comparator in the class of almost-everywhere regular maps and does not assume availability of a direct analytic inverse.

All receiver angular marginals can be evaluated from the Fourier moments

\[
\mathbb E[u^{4n}\mid W]=
\sum_{k=0}^{\lfloor n/2\rfloor}
\binom{n}{k}\,b^{n-k}(-\rho w)^k\,\frac{\binom{2n}{n-2k}}{4^n}.
\]

Indeed, \(g(U)^n\) has Fourier coefficients \((-1)^j\binom{2n}{n-j}/4^n\) at integer frequency \(j\) in its support \(-n,\ldots,n\). After expansion of \(a_b^n\), only \(j=-2k\) survives integration over uniform \(U\). Averaging over the donor phase retains only \(k=0\). The series converges absolutely because the pointwise center magnitude is at most .92.

## Energy-preserving and phase-blind controls

The exact radial marginal has not changed. The copied-donor energy-preserving floor remains \(0.0723687851\) nats, so unrestricted freedom in either single physical motion leaves a positive obstruction in this biased variant. The full teacher attains zero excess by changing both receiver energy and angle.

At given receiver and donor energies, average over the donor phase. If \(c=b g(U)\), every positive angular Poisson moment averages to \(c^n\). Thus the best phase-blind conditional angle is the Poisson law with center \(c\), which is generally nonuniform. Write \(A=\rho |w|g(U)\) and \(d=1-c^2-A^2\). The conditional angular entropy to Haar averaged over the donor phase is

\[
-\log\frac{d+\sqrt{d^2-4c^2 A^2}}2 .
\]

This follows by factoring \(1-|c+A e^{i\phi}|^2\) and integrating the log. The phase-blind excess subtracts the entropy of its best marginal \(P_c\), or equivalently adds \(\log(1-c^2)\) to the last expression before averaging over the two energies. The angle-blind radial-only comparator keeps the entire angular entropy as its excess. For the unrestricted energy–angle product comparator given full donor, subtract the donor-conditional angular marginal KL from the same angular entropy.

## Independent audit

The Fourier and radial quadrature gives \(0.00645188834\) nats for the unrestricted angle marginal floor and \(0.00665522293\) for the donor-copying angle-preserving floor. The refinements move these values by at most \(8.54\times10^{-9}\) nats. Best phase-blind conditioning on both energies costs \(0.23801178566\) nats. The donor-conditional energy–angle product floor is \(0.24104744578\), and the angle-blind radial-only gap is \(0.24770266871\). These are separate analytic expectations from the original zero-bias experiment, with numerical values obtained by quadrature.

A separate CPU FP64 audit sampled both transport directions, including zero donor and receiver cases. The maximum state closure error was \(7.11\times10^{-15}\), full autodiff log-determinant disagreement \(2.67\times10^{-15}\), and likelihood discrepancy \(4.67\times10^{-15}\). Direct angular integration verified both the conditional first moment of .08 and the sign-blind Poisson law within \(6.67\times10^{-16}\). The original fitted control results concern the zero-bias fixture.

[Independent runner](../../experiments/radial_angle_joint_teacher_bias.py) · [Separate archive](../../experiments/results/radial_angle_joint_teacher_bias.json)
