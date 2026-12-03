# A covariance-matched radial and signed-angular likelihood separation

## Normalized target and direct inverse

Take independent standard Gaussian planes \(W,X\in\mathbb R^2\). The donor \(W\) is retained, and the receiver starts with exponential energy \(E=\|X\|^2/2\) and an independent uniform angle. Set

\[
m=\mathbb E_{\operatorname{Exp}(1)}[E/(1+E)]=1-\mathrm e\,E_1(1),\qquad
\alpha=1-\beta m,\qquad
f_\beta(E)=E\left(\alpha+\frac{\beta}{1+E}\right).
\]

Here \(E_1\) is the exponential integral. For the fitted range \(|\beta|\le1.35\), \(\alpha\) and \(\alpha+\beta\) are positive. Since \(f'_\beta(E)=\alpha+\beta/(1+E)^2\), this map is smooth, increasing and onto the nonnegative half-line. It fixes zero and \(\mathbb E[f_\beta(E)]=1\). Given \(y=f_\beta(E)\) and \(b=\alpha+\beta-y\), its inverse is the nonnegative quadratic root

\[
E=\begin{cases}
2y/(b+\sqrt{b^2+4\alpha y})&b\ge0,\\
(\sqrt{b^2+4\alpha y}-b)/(2\alpha)&b<0 .
\end{cases}
\]

Write \(U=1-e^{-E}\), \(z=e^{2\pi iU}\), and \(w=(W_1+iW_2)/\sqrt{\tau^2+\|W\|^2}\). The angular center is

\[
a(E,W)=\frac{\rho w}{4}z(1-z)^2=-\rho w\,z^2\sin^2(\pi U),\qquad \rho<1.
\]

For receiver complex coordinate \(x\) and unit phasor \(u=x/|x|\), the generative map sends its energy to \(f_\beta(E)\) and adds the angular increment \(-\tfrac12\arg(1+\overline a u^4)\). Equivalently, it multiplies \(x\) by this unit rotation and the positive scale \(\sqrt{f_\beta(E)/E}\), analytically extended at zero. The fourth character goes to \(M_a(u^4)=(u^4+a)/(1+\overline a u^4)\). The right-half-plane argument is single-valued, and \(1-\bar a M_a(u^4)=(1-|a|^2)/(1+\bar a u^4)\) makes the negative-center increment the exact inverse on every sheet. Recover \(E\) from the output energy first, then evaluate the same \(a(E,W)\). Near a zero receiver, \(\sin^2(\pi U)/E^2\) has a smooth extension and \(E^2 u^4=x^4/4\). Thus the angular offset is smooth through zero. The softened donor is also smooth at zero.

The donor is copied and its derivatives enter off the determinant diagonal. The polar receiver volume element is \(r\,dr\,d\theta=dE\,d\theta\). The signed Cartesian determinant is therefore

\[
\det J=f_\beta'(E)\frac{1-|a|^2}{|1+\overline a u^4|^2}>0 .
\]

This includes derivatives through the radius and center. At a zero receiver it extends to \(\alpha+\beta\). The inverse determinant is its reciprocal at the paired state. The conditional angular density of the output, relative to Haar, is \(P_a(u)= (1-|a|^2)/|1-\overline a u^4|^2\) at recovered \(E\) and unchanged \(W\). The energy density at \(y\) is \(e^{-f_\beta^{-1}(y)}/f'_\beta(f_\beta^{-1}(y))\). Both factors are normalized.

## Two exact conditional likelihood floors

The two distinct Haar marginals follow from different averaging operations. At fixed full donor \(W\), \(U\) is uniform and every positive power of \(z(1-z)^2\) has zero constant coefficient. The absolutely convergent Poisson series therefore gives a uniform receiver angle after the receiver energy is integrated out. At fixed donor energy and output receiver energy, averaging the uniform donor phase instead gives the same uniform angle. Nevertheless the full conditional angular law at fixed donor and energy is nonuniform whenever its center is nonzero.

Let \(p\) denote the target law, and compare to models referenced to the same fixed standard Gaussian base. A flow that copies the donor and preserves the receiver energy fixes the conditional energy marginal to exponential. The chain rule gives the lower bound

\[
\Delta_R=D_{\rm KL}((f_\beta)_\#\operatorname{Exp}(1)\|\operatorname{Exp}(1))
=-\mathbb E_E[\log f_\beta'(E)].
\]

The usual energy-transform KL contains the additional expectation \(f_\beta(E)-E\), which vanishes. Integration by parts gives \(\mathbb E f_\beta'(E)=\mathbb E f_\beta(E)=1\), so strict Jensen gives \(\Delta_R>0\) for any nonzero admissible \(\beta\). The bound is attained by keeping the base energy law and using the target angular law as a function of the observed energy and donor. This conditional angular action is direct, using \(f_\beta^{-1}\) only in its center computation.

For \(\beta<0\), set \(c=\sqrt{-\beta/\alpha}\) and \(L(s)=\log s+e^s E_1(s)\). Factoring \(f_\beta'\) into its two linear numerator factors and integrating by parts yields \(\Delta_R=-\log\alpha-L(1-c)-L(1+c)+2L(1)\).

For a model that can fit any energy law but whose final angular density is allowed to see only the two energies, the best angular law is Haar at every pair of energies. For a model with arbitrary independent energy and angle factors at every full donor, the best angular law is again Haar. In either case the exact attainable gap is

\[
\Delta_A=\mathbb E_{E,W}[-\log(1-|a(E,W)|^2)] .
\]

For the first class this is the conditional mutual information between the receiver angle and the withheld donor phase given both energies. For the second it is the conditional mutual information between receiver energy and angle given the full donor. The equality follows from the chain rule, the two distinct Haar marginals, and the Poisson-kernel entropy. An angle-blind radial fit attains the same gap with its exact radial target parameters. If a sequence of layers moves other coordinates so that apparently radial descriptors encode the withheld phase, its final conditional density can leave the restricted class.

An arbitrary angle-preserving transport can represent this particular teacher if its radial update reads the full donor and realized receiver angle. Since the conditional angular marginal is Haar, the reverse-order conditional CDF can transport the radius to the target law given both quantities. Thus the original fixture requires the joint information rather than angular motion itself. The [biased-center extension](radial_angle_joint_teacher_bias.md) adds an exact positive floor even for fully general angle-preserving controls.

This angular expectation reduces to one dimension. At donor energy \(d\), put \(s_d=\rho\sqrt{2d/(\tau^2+2d)}\). Factor \(1-s_d^2\sin^4(\pi U)\) into \(1\pm s_d\sin^2(\pi U)\). The mean log of each factor over uniform \(U\) is \(2\log((1+\sqrt{1\pm s_d})/2)\), as is seen by a scalar factorization into a constant times \(|1+b e^{2\pi i U}|^2\) with \(|b|<1\). Averaging the negative sum of these logs over exponential \(d\) yields \(\Delta_A\).

The teacher has zero mean and covariance \(I_4\). Conditional on the donor and energy, the receiver mean is zero, and conditional covariance is \(f_\beta(E)I_2\), because the only nonzero angular Fourier orders are multiples of four. Averaging the covariance over energy gives \(I_2\) at every donor. This also makes the donor–receiver cross covariance zero. Thus a Gaussian fitted with arbitrary affine mean and covariance is optimally standard Gaussian, and its exact gap is \(\Delta_R+\Delta_A\). The teacher supplies a stylized energy contrast with angular conditional structure and Gaussian covariance. It makes no claim that these four coordinates describe real digit images.

## Bounds independent of individual plane layout

Let \(S=\|W\|^2/2+f_\beta(E)\) be the total energy. Any globally norm-preserving map from the fixed four-dimensional standard Gaussian has total-energy marginal \(\operatorname{Gamma}(2,1)\). This remains true if it changes the physical layout or mixes donor and receiver. In the teacher the donor energy is still exponential and independent of \(f_\beta(E)\), so convolution gives the density

\[
p_S(s)=e^{-s}\int_0^{f_\beta^{-1}(s)}e^{f_\beta(e)-e}\,de,\qquad s\ge0 .
\]

Data processing gives the layout-independent lower bound \(D_{\rm KL}(p_S\|s e^{-s})\). Among all distributions with that required total-energy marginal, it is the exact minimum by retaining the target conditional direction law. This statement does not require that a particular norm-preserving stack realize that conditional law.

A separate bounded test gives an elementary positive certificate. For the chosen \(\beta<0\), \(f_\beta(e)-e\) is negative below \(e_*=1/m-1\) and positive above, with zero expectation, and \(f_\beta(e_*)=e_*\). Since \(f_\beta\) is increasing, the interval between \(e\) and \(f_\beta(e)\) stays on one side of \(e_*\). For the strictly convex function \(g(e)=e^{-e}\), the secant slope below \(e_*\) is smaller than \(g'(e_*)\), and above it is larger. Hence \(\mathbb E[g(f_\beta(E))-g(E)]>g'(e_*)\mathbb E[f_\beta(E)-E]=0\). The bounded test \(e^{-S}\) and Pinsker give \(D_{\rm KL}\ge 2(\tfrac12\mathbb E[e^{-f_\beta(E)}]-\tfrac14)^2>0\).

A unit-volume-preserving diffeomorphism can change total energy, but its Gaussian pushforward \(q\) has \(\int q^2=\int\varphi_4^2\) by change of variables. The teacher instead has

\[
\int p^2=\frac{1}{(2\pi)^2}\int_0^\infty\!\int_0^\infty
\frac{e^{-2d-2e}}{f_\beta'(e)}\,\frac{1+|a(e,d)|^2}{1-|a(e,d)|^2}\,de\,dd,
\quad |a(e,d)|=\rho\sqrt{\frac{2d}{\tau^2+2d}}\,\sin^2\!\big(\pi(1-e^{-e})\big).
\]

Here \(d\) is donor energy and the angle integration uses the squared \(L^2\) norm of the Poisson kernel. The teacher integral strictly exceeds the Gaussian value. Since \(\beta<0\), \(f_\beta'\) is strictly increasing, so its mean at exponential rate two is below its mean of one at rate one. Convexity yields \(\mathbb E_{\rm Exp(2)}[1/f_\beta']>1\), and the angular factor is at least one. With \(M_p=\sup\varphi_4(1+\rho)/[(1-\rho)(\alpha+\beta)]\) as an upper bound on the teacher density and \(M_q=\sup\varphi_4\), the difference of the integrals of the squared densities is at most \((M_p+M_q)\|p-q\|_1\). Thus

\[
D_{\rm KL}(p\|q)\ge
\frac{(\|p\|_2^2-\|\varphi_4\|_2^2)^2}{2(M_p+M_q)^2}>0.
\]

This unit-determinant result applies even if the flow mixes both planes and changes every radius. A flow preserving both norm and volume leaves the standard Gaussian law unchanged. The displayed squared-density bound assumes a fixed base and unit determinant, whereas the general limitations of constant-determinant models with globally adjustable volume have a separate rearrangement theory. [Draxler et al., Theorems 4.1–4.2](https://arxiv.org/html/2402.06578#S4)

## CPU controls and checks

The experiment uses \(\beta=-1.24\), \(\rho=.76\), and donor softening \(\tau=.43\). The analytic radial and reduced angular expressions evaluate to 0.0723687851 nats for receiver-energy preservation, 0.2200613662 for radial-only, phase-blind, or product restrictions, and 0.2924301513 for the best affine Gaussian. The separate archive quadrature agrees with these values within \(4.3\times10^{-9}\) nats. The total-energy marginal KL is 0.01796408 nats and the bounded Laplace certificate gives 0.00130525 nats. The squared-density integrals are 0.01243172 for the teacher and 0.006332574 for the Gaussian, giving a unit-volume-preserving floor of \(3.41205\times10^{-5}\) nats. The lower bounds are analytic expressions. Their numerical evaluations are not certified interval bounds.

Four small fitted families isolate the mechanisms. The mixed fit learns the radial shape, angular magnitude, and phase offset from normalized NLL. The radial-only fit learns the same radial shape. The angular-only flow retains the physical radius, but learns its own inverse energy descriptor so it can exactly match target angles even while the base energy law disagrees. The phase-blind joint fit has three parameters and can fit the energy law, but its angular readout sees the donor radius instead of the donor's signed coordinates. In all four families the functional form is supplied. Every fit uses 8,192 training states, 16,384 independently sampled held states, and 288 Adam updates, with three independent seeds.

Mixed held excess ranges from 0.000011 to 0.000409 nats with typical sampling SE near 0.0002. Angular-only ranges from 0.07082 to 0.07306, radial-only from 0.20749 to 0.22613, and phase-blind joint from 0.20822 to 0.22632 nats. Their paired held analytic oracle scores are archived for comparison at the same sample draws. Both Haar marginal calibrations and conditional normalization agree within \(1.23\times10^{-15}\). In 52 FP64 forward or inverse ambient checks covering zero, tiny and large coordinates, the full determinant agrees with autodiff within \(1.34\times10^{-15}\) and inverse Jacobian products within \(9.77\times10^{-15}\). The largest independent density discrepancy is \(1.14\times10^{-13}\). All fitted densities agree with explicit inverse-based likelihood within \(5.32\times10^{-15}\) on their held states.

[Teacher and inverse](../../src/evaluators/radial_angle_joint_teacher.py) · [CPU experiment](../../experiments/radial_angle_joint_teacher_checks.py) · [Archive](../../experiments/results/radial_angle_joint_teacher_checks.json)
