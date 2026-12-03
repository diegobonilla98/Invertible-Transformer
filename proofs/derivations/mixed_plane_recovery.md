# Spectral recovery of two hidden planes from a conditional quartic

## Population identifiability

Use the [guarded order-(2,2) teacher](mixed_harmonic_teacher.md). Let \(D\) denote the Gaussian donor and \(Y=OX\) the four-dimensional receiver after an unknown fixed orthogonal change of coordinates \(O\). The unconditional receiver is exactly Gaussian. Each donor has conditional mean zero and covariance \(I\). Thus neither the full pooled law nor the conditional covariance identifies the two physical planes.

Write \(t\in\mathbb R^4\) for a test direction. Let \(z_1(t),z_2(t)\) be its complex components in the latent coordinates \(O^{\mathsf T}t\). Put \(w(D)=\tanh D\), and define the weighted directional fourth Gaussian Hermite polynomial

\[
P(t)=\mathbb E\left[w(D)\{(t\cdot Y)^4-6\|t\|^2(t\cdot Y)^2+3\|t\|^4\}\right]
=\operatorname{Re}\big(\gamma z_1(t)^2z_2(t)^2\big).
\]

The form follows from the teacher's fourth cumulant. If \(c(D)=\rho e^{i(\phi_0+2\pi\Phi(D))}\), the scalar \(\gamma\) equals \(\tfrac34\mathbb E_r[r_1^2r_2^2H(r)]\,\overline{\mathbb E_D[w(D)c(D)]}\). It is nonzero. After removing the constant phase, the real part of the donor expectation vanishes by oddness. For \(D>0\), \(w(D)>0\) while \(\sin(2\pi\Phi(D))<0\). For \(D<0\) the product is again negative. Hence the imaginary part is strictly nonzero. The estimator uses \(D\) itself and a bounded scalar weight. The Gaussian CDF appears only in the teacher and population calibration.

With \(P_1,P_2\) the two physical orthogonal projectors, holomorphic differentiation gives

\[
\|\nabla P(t)\|^2=4|\gamma|^2\|P_1t\|^2\|P_2t\|^2\|t\|^2.
\]

In each complex variable the gradient of the real part of a holomorphic polynomial has squared norm equal to the squared modulus of the ordinary complex derivative. Summing the two derivatives gives the identity. Away from the origin its zero set is exactly the union of the planes. On the unit sphere its value is \(4|\gamma|^2s(1-s)\) for \(s=\|P_1t\|^2\). Interior points with \(s\ne1/2\) can be moved to smaller value, and \(s=1/2\) maximizes the value. The two circles at \(s=0,1\) are the only local minima of this ambient-gradient-norm objective restricted to the sphere. The unordered planes are identifiable. A rotation within a plane can be reabsorbed into the center phase, and simultaneous reflection conjugates the central coefficient, so the proof does not identify particular oriented axes.

## Two exact eigensolves

Set \(J=P_1-P_2\), so \(J^2=I\), \(\operatorname{tr}J=0\), and define the homogeneous quartic

\[
A(t)=\frac{\|\nabla P(t)\|^2}{\|t\|^2}
=|\gamma|^2\big[\|t\|^4-(t^{\mathsf T}Jt)^2\big].
\]

Let \(\mathcal A\) act on real symmetric \(4\times4\) matrices by flattening the fully symmetric quartic tensor over two indices. For \(M=M^{\mathsf T}\), symmetrizing the two squared quadratic forms yields

\[
\mathcal A(M)=\frac{|\gamma|^2}{3}\left[(\operatorname{tr}M)I+2M-\langle J,M\rangle J-2JMJ\right].
\]

The eigenvalue at \(J\) is \(-4|\gamma|^2/3\), and the eigenvalue at \(I\) is \(4|\gamma|^2/3\). On matrices with zero diagonal \(2\times2\) blocks in the latent layout, \(JMJ=-M\), giving eigenvalue \(4|\gamma|^2/3\) in four dimensions. The two traceless symmetric diagonal blocks span the remaining four dimensions and have eigenvalue zero. Thus the unique negative eigenvector is proportional to \(J\). Its two matrix eigenspaces are the planes. Estimating 35 moment coefficients, forming a \(10\times10\) symmetric operator, and diagonalizing its lowest-eigenvalue matrix gives the solution without starting directions or iterative optimization on the sphere.

The implementation forms \(R=\|\nabla P\|^2\) from polynomial coefficients and extracts the quotient by Laplacians. With \(r^2=\|t\|^2\), define

\[
\mathcal L(R)=\frac{\Delta R}{24}-\frac{r^2\Delta^2R}{960}+\frac{r^4\Delta^3R}{46080}.
\]

When \(R=r^2 A\), Leibniz's rule and homogeneity give \(\Delta R=24 A+r^2\Delta A\), \(\Delta^2R=40\Delta A+r^2\Delta^2 A\), and \(\Delta^3R=48\Delta^2 A\). Substitution gives \(\mathcal L(R)=A\). An arbitrary degree-six homogeneous polynomial decomposes uniquely as a harmonic degree-six polynomial plus \(r^2\) times a quartic. In this case the same formula constructs the latter term, since \(\Delta(R-r^2\mathcal L(R))=0\). Their restricted spherical harmonics have disjoint degrees. Thus for an empirical \(R\), the formula is the orthogonal projection of the restriction to the unit sphere onto degrees at most four, represented as a homogeneous quartic. All the polynomial operations commute with orthogonal transformations.

## Sampling and perturbation

Let \(T,\widehat T\) be the true and empirical symmetric tensors for \(P\), set \(e=\|\widehat T-T\|_F\), and let \(g=4|\gamma|^2/3\). On the unit sphere the error in squared gradient norm is bounded by \(16(2\|T\|_F+e)e\), using the multilinear formula for the gradient and Cauchy–Schwarz. The extraction \(\mathcal L\) is an \(L^2\) spherical contraction. For a symmetric quartic coefficient tensor \(U\), its homogeneous polynomial has squared spherical norm at least \(\|U\|_F^2/80\). To see this, its degree-four Gaussian Hermite component alone contributes \(4!\|U\|_F^2\) in Gaussian \(L^2\), and Gaussian radial integration multiplies the spherical squared norm by \(\mathbb E\|G\|^8=4\cdot6\cdot8\cdot10=1920\). Consequently the operator perturbation \(\eta=\|\widehat{\mathcal A}-\mathcal A\|_{\mathrm{op}}\) is at most \(16\sqrt{80}(2\|T\|_F+e)e\).

For \(\eta<g/2\), the lowest eigenvalue of \(\widehat{\mathcal A}\) is simple and at most \(-g+\eta\). Orthogonally projecting its eigenvalue equation away from \(J\) bounds the sine of the eigenvector angle by \(\eta/(g-\eta)\), since \(\mathcal A\) is nonnegative on that complement. Normalize the resulting matrix to Frobenius norm 2. Its distance to the closer choice of \(\pm J\) is at most \(2\sqrt2\,\eta/(g-\eta)\). When this last bound \(b\) is less than one, the two ordered eigenvalue groups of the estimated matrix are separated. Projecting each eigenvector equation onto the wrong group of \(J\) gives a maximum sine of plane error bounded by \(\sqrt2 b/(2-b)\), up to swapping the plane labels. This explicit sufficient condition is conservative. It explains both consistency under convergent moment estimates and the weakening of the bound as \(|\gamma|\) vanishes.

Three unbiased weighted estimators use the raw fourth moment, the Gaussian Hermite polynomial above, or a spherical harmonic polynomial. The latter sets \(u=Y/\|Y\|\) and uses

\[
(u\cdot t)^4-\tfrac34\|t\|^2(u\cdot t)^2+\tfrac1{16}\|t\|^4.
\]

It is the harmonic projection of \((u\cdot t)^4\). Conditioning on the full radial pair before integrating the lower-degree terms keeps the same target quartic form. The only amplitude change is replacing \(\mathbb E_r[r_1^2r_2^2H(r)]\) by \(\mathbb E_r[r_1^2r_2^2H(r)/(r_1^2+r_2^2)^2]\). Its unit-direction moment tensor has squared norm \(5/16\). Indeed, harmonic projection is the tensor Frobenius projection onto trace-free tensors, so its squared norm is its inner product with \(u^{\otimes4}\), which evaluates the displayed polynomial at \(u\). This gives an upper bound \(\sqrt{5\mathbb E[w(D)^2]/(16n)}\) on tensor root mean square estimation error. The reserve estimator that omits \(D\) has exactly zero population quartic. An eigensolver can still return a spurious split for that sample tensor.

To calibrate the signal independently, choose a unit Frobenius test tensor on training rows and contract it against the Gaussian fourth Hermite tensor on held rows. Under the pooled model, the receiver is exactly standard Gaussian and this scalar contraction has mean zero and variance \(4!\). Under an independence null with donor weighting, the variance is \(4!\mathbb E[w(D)^2]\). Both statements follow from the fourth-order Hermite generating function and are valid conditional on the independent training tensor. The reported standardized statistics use the resulting exact null variance, with no normal approximation used to assign a significance level.

## General linear mixing

If \(Y=B X\) for any fixed invertible \(B\), the pooled covariance is \(C_Y=BB^{\mathsf T}\). Then \(C_Y^{-1/2}B\) is orthogonal. Apply the same recovery in population-whitened coordinates and unwhiten the resulting subspaces. This identifies the unordered images of the latent planes. It does not retrieve the arbitrary within-plane parametrizations.

The same equivariance holds with empirical centering and covariance on one sample. Write \(\widehat C_X,\widehat C_Y\) for the corresponding positive definite covariances. The whitened samples differ by the exact orthogonal matrix \(R=\widehat C_Y^{-1/2}B\widehat C_X^{1/2}\). The moment estimator, quotient extraction and spectral projections commute with this change when the selected eigenvalues have gaps. Finally \(\widehat C_Y^{1/2}R=B\widehat C_X^{1/2}\). Therefore unwhitening maps each estimated span by \(B\), and comparing errors after pulling it back by \(B^{-1}\) gives the same latent error as sample-whitened canonical recovery. Euclidean angle errors in the mixed coordinates can change with conditioning.

## Evidence and scope

The noiseless audit used 32 independently rotated quartics with coefficients spanning nearly four orders of magnitude. Largest plane error was \(7.26\times10^{-14}\) degrees and relative spectral error \(2.67\times10^{-15}\). In 12 independently rotated teachers, the weighted spherical estimator's median plane error at 1,024 / 4,096 / 16,384 / 65,536 samples was 3.719 / 2.237 / 1.124 / 0.519 degrees. The metric is the larger principal angle within a plane, minimized over which of the two true planes it is matched to. All 12 trials were below ten degrees at 1,024 observations, with maximum 8.650 degrees. Gaussian Hermite controls reached medians 27.40 / 7.24 / 3.17 / 1.73 degrees. Raw quartics reached 45.21 / 46.29 / 6.93 / 1.87 degrees, including a failure above 86 degrees at 16,384. Pooled Gaussian Hermite remained at medians of roughly 46–50 degrees, with zero successes within ten degrees. Across independently drawn 8,192-row held calibration sets, the weighted standardized scores were 14.27–17.52 Gaussian-null scale units and pooled scores −1.28 to +1.06.

The supplemental three-seed likelihood comparison supplied the known chart, recovered chart, or a new random chart to the same 338-parameter mixed lift. In every case the reflection parity was chosen by training-only comparison of the weighted sum and relative harmonic moments. Other within-plane rotations are learned through the center. Each model saw 16,384 training and 12,288 independently generated held observations and 832 Adam updates. Held excess NLLs relative to the true normalized teacher ranged from 0.001421 to 0.002753 nats on the known chart, 0.002843 to 0.006042 on the recovered chart, and 0.414643 to 0.420058 on the random chart. The raw Gaussian donor enters the same trained center network in every arm. The first full trial and the noiseless audit replayed exactly.

Six separate whitening stress repeats used 16,384 training observations and FP64 transforms of condition numbers 1, 3, 10 and 30. The pulled-back errors were 0.734–1.534 degrees across repetitions and unchanged to numerical tolerance as conditioning varied within each repeat. The estimates agreed with sample-whitened canonical recovery within \(2.75\times10^{-12}\) degrees, whitened covariance defect remained below \(1.07\times10^{-13}\), and raw coordinate subspace error was at most 2.70 degrees in these fixtures.

Fourth-moment ICA supplies established examples of orthogonal recovery from cumulants under independent latent components. Here the two planes are conditionally dependent, and the pooled Gaussian law makes ordinary unconditional fourth moments uninformative. The exact negative-eigenspace result uses the specific donor-weighted harmonic polynomial. It assumes four receiver coordinates, two latent planes, and the stated teacher orbit. The experiment leaves identification of arbitrary harmonics and broader latent models open. [Miettinen et al., fourth-moment ICA](https://arxiv.org/abs/1406.4765)

[Spectral evaluator](../../src/evaluators/mixed_plane_recovery.py) · [CPU recovery and likelihood runner](../../experiments/mixed_plane_recovery_checks.py) · [Recovery archive](../../experiments/results/mixed_plane_recovery_checks.json) · [Whitening runner](../../experiments/mixed_plane_recovery_whitening.py) · [Whitening archive](../../experiments/results/mixed_plane_recovery_whitening.json)
