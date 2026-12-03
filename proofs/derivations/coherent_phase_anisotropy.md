# Conditional anisotropy limit of windowed mean-phase transport

A sequence of first-order [windowed mean-phase layers](coherent_phase_window.md) with one physical pairing cannot reproduce a centered elliptical detail law from a circular conditional base. Increasing its context width does not remove this limitation. A four-logit replacement supplies anisotropic receiver detail motion while retaining the recoverable mean-phase chart.

## Fixed-matching quotient and circular moment restriction

For each fixed pair write \(u=(z+w)/\sqrt2\), \(v=(z-w)/\sqrt2\), \(e=\|v\|^2/2\), and \(\zeta=v/\|v\|\) when \(v\ne0\). Denote by \(Q\) the complete array of physical means \(u_i\) and detail energies \(e_i\). This is separate from the lower-dimensional signature bank recovered by one layer.

The chart rotates \(u_i\) by a phase depending on \(\|u_i\|\) and \(e_i\), and its signature contains no \(\zeta_i\). The radial update then depends only on the signature and its input energy. The inverse chart again rotates the mean using the recovered energy alone. It follows that
\[
Q'=B(Q),\qquad \zeta_i'=M_{a_i(Q)}(\zeta_i),
\quad M_a(\zeta)=\frac{\zeta+a}{1+\bar a\zeta}
\]
for some \(|a_i|<1\). The inverse induces the inverse of \(B\), because the same independence of detail angles holds in reverse. This property composes at a fixed pairing even if the windows or shear strengths vary by layer. Given the terminal quotient, the intermediary quotients and circle centers are determined. Each detail angle has undergone a composition of disk automorphisms, still a disk automorphism.

Assume the base detail angles are independent uniform conditionally on the full \(Q\), as for a centered spherical Gaussian or isotropic positive scale mixture in the fixed Haar coordinates. Then the modeled output angles conditionally on the full output \(Q'\) are independent Poisson kernels with respect to uniform angle measure. For each receiver the holomorphic moments satisfy
\[
\mathbb E(\zeta^k\mid Q')=a(Q')^k,\quad k=1,2,\ldots,
\qquad \mathbb E(\zeta^2\mid Q')=\mathbb E(\zeta\mid Q')^2.
\]
The center is the image of zero under the composed disk automorphism. The moment identity also follows by the mean value property. A pooled or binned empirical moment need not obey it, because averaging over different quotient values averages different centers. The theorem does not cover changed physical pairings, learned feature maps that alter the quotient, or a latent law whose conditional phases are not uniform. Adding even-order circle lifts can remove this particular Poisson restriction, but angle-independent radial laws still preserve the quotient and the isotropic first-order response at a zero detail.

An independent map-level separator is the transverse derivative at a coherent pair. The old branch has \(D_vv'=\sqrt{1+a_{\rm rad}}I\) at \(v=0\). Its guarded Möbius angle has derivative \(I\) there, and effects on the physical mean through the detail energy are second order. The transverse derivative stays scalar throughout same-pair stacks. Common fixed linear factors that preserve the coherent stratum can orient a fixed anisotropy, but along this slice a varying donor only multiplies the same matrix. A family of donor-conditioned detail normals with rotating covariance axes or changing condition-number ratio cannot arise from this fixed-basis scalar normal derivative.

## Elliptical detail counterexample and exact conditional KL floor

For a centered elliptical detail Gaussian with covariance eigenvalues \(\sigma_x^2>\sigma_y^2>0\), let \(\phi\) be its major-axis angle and set
\[
\kappa(e)=\frac{e}{2}(\sigma_y^{-2}-\sigma_x^{-2}).
\]
Conditionally on a positive detail energy \(e\), its angular density relative to uniform is
\[
p(\theta\mid e)=\frac{\exp(\kappa(e)\cos(2(\theta-\phi)))}{I_0(\kappa(e))}.
\]
This follows by substituting the polar coordinates into its Cartesian quadratic form, using \(r\,dr=de\). It has zero first circular moment and second moment \(e^{2i\phi}I_1(\kappa)/I_0(\kappa)\ne0\). In the fixed Haar chart the bivariate affine innovation of the [temporal comparator](temporal_bivariate_baseline.md) can create this Gaussian exactly, using the two unequal learned scales and rotation with identity splines. For the witness, the copied bank can be the means and the active bank the details, interleaved as adjacent donor–receiver slots. The example separates mechanisms in this controlled chart. It is not a statement that the fitted temporal model uses this particular chart.

For any antipodally symmetric target angular law \(p\), the best fitted first-order Poisson kernel is uniform. To see this, write \(k_a(\zeta)=(1-|a|^2)/|1-\bar a\zeta|^2\). The antipodally averaged logarithm obeys
\[
\frac{\log k_a(\zeta)+\log k_a(-\zeta)}2
=\log(1-|a|^2)-\log|1-\bar a^{\,2}\zeta^2|\le0.
\]
Integrate against \(p\) and compare to \(a=0\). For the smooth positive elliptical law, this inequality is strict in expectation for \(a\ne0\). By the KL chain rule the full joint target incurs at least its conditional angular KL to uniform, even if the model were allowed to choose the exact output quotient marginal and a separate Poisson center for every output quotient. For one ellipse this floor is
\[
\int_0^\infty p_e(e)
\left[
\kappa(e)\frac{I_1(\kappa(e))}{I_0(\kappa(e))}-\log I_0(\kappa(e))
\right]de.
\]
For eigenvalues \((2,.5)\), \(p_e(e)=e^{-1.25e}I_0(.75e)\), and numerical quadrature gives \(0.2100716121\) nats per detail. The target's conditional second moment at \(e=1\) is \(0.3508869132\) in its principal frame. If every fixed physical pair were an independent copy of the witness, the contribution would be \(0.0525179\) nats per physical scalar. These are synthetic separations. They leave the full density effect under shifted matching and feature shells open.

## Recoverable anisotropic replacement

In the established mean-phase chart, replace each detail update by two signed scalar rational warps, allowing independent controls for the two axes. For \(a\in[-A,A]\) with \(A<1\), define
\[
g_a(x)=x\sqrt{1+\frac{a}{1+x^2/2}}.
\]
With \(E=x^2/2\), the squared output energy is \(R_a(E)=E(1+a/(1+E))\). The observed sign gives the original sign, and the same positive-root quadratic used for radial detail recovers \(E\). Differentiating gives the full scalar determinant
\[
g_a'(x)=\frac{1+a/(1+E)^2}{\sqrt{1+a/(1+E)}}>0.
\]
The formula at zero is \(\sqrt{1+a}\), and both directions are smooth with their scales bounded. Two unequal gains already distinguish detail directions. At fixed radius a real-axis input and imaginary-axis input have different output energies in general.

To make the axes contextual, use the norm-preserving conjugation
\[
S_\vartheta(v)=R_{\vartheta/\sqrt{1+\|v\|^2}}v,\qquad
D(v)=S_\vartheta^{-1}\,(g_{a_1},g_{a_2})\,S_\vartheta(v),
\]
where \(R_\psi\) denotes a real planar rotation and all controls are produced from the recovered phase signature in the original mean-phase chart. The inverse uses the same \(S_\vartheta\) with the signed scalar inverses between the two shears. Both shears have determinant one, so the detail contribution is the sum of the two scalar log slopes. At \(v=0\),
\[
D'(0)=R_{-\vartheta}\operatorname{diag}\big(\sqrt{1+a_1},\sqrt{1+a_2}\big)R_\vartheta.
\]
The radial damping gives bounded physical response to the contextual axis parameter, since \(r/\sqrt{1+r^2}\le1\) and \(r|\partial_r(1+r^2)^{-1/2}|\le1\). The fixed-control scalar slopes are uniformly bounded above and below, and the parameter derivative of \(g_a\) is bounded by the supremum of \(|x|/[2(1+x^2/2)\sqrt{1-A}]\). These bounds apply to the inverse by differentiating its identity. The same attention block row/column argument as in the original proof then gives uniform joint conditioning for fixed supports, widths and bounded readout strengths.

The damping matters even though the scalar warps themselves have bounded displacement. For the undamped conjugation \(R_{-\vartheta}(g_{a_1},g_{a_2})R_\vartheta\), differentiating the output at \(v=(0,R)\), \(\vartheta=0\), gives horizontal derivative \(g_{a_2}(R)-R\,g_{a_1}'(0)\). This grows linearly in \(R\) for \(a_1\ne0\). A remote donor with nonzero derivative into \(\vartheta\) would therefore break uniform joint conditioning.

The output mean is synthesized by undoing the phase shear with the updated detail energy, exactly as in the old layer, and matched means still move inside the original plateau. Receiver detail angles can now affect both the new detail energy and the physical mean direction. Inside the chart the mean unit direction and mean window are unchanged. Hence the same signature is directly recovered even though the physical quotient \(Q\) is no longer independent of the detail angle. The complete determinant still adds to the original mean-spline term. The replacement uses the same four output slots and 368 default parameters, with one mean gain, two detail-axis gains and a damped axis angle. The new \(\texttt{axis\_limit}\) controls orientation. The inherited \(\texttt{angular\_limit}\) pertains to the old first-order angle actuator, which this variant replaces. The detail action retains zero and is odd at fixed signature. An optional subsequent guarded first-order angle can restore independently asymmetric detail motion at additional readout cost.

The two signed scalar energies change by at most \(2A\) in normalized detail units, and the added rotations preserve norm. Therefore bounded squared-norm change and bounded logdet of the complete guarded layer remain in force. This actuator removes the circular and transverse anisotropy restrictions locally and at intermediate magnitudes, without claiming exact elliptical Gaussian tails from a spherical base. The conditional bivariate comparator can generally change those tail scales. Uniform joint conditioning rules out contextual changes in leading homogeneous tail action: compare two fixed donors at the same detail \(rv\). If the two recipient outputs have distinct leading terms of order \(r\), their separation diverges while the full input difference remains a fixed donor distance.

## Independent numerical checks

A uniform grid of 4,096 input angles at fixed \(Q\) passed through up to three original layers with differing shear strengths and detail scales. Detail energy changed across angles by at most \(3.11\times10^{-15}\), and the quadratic and cubic Poisson-moment identities held within \(1.48\times10^{-16}\). One anisotropic layer with the same parameter count produced ranges \(0.58067\) in detail energy and \(0.27275\) in a physical mean component. For matched readouts at the coherent diagonal, the old detail singular values were both \(1.21030\), versus \(1.21030,0.73155\) for the new actuator.

The replacement's inverse closure, full Cartesian log-determinant disagreement and inverse-Jacobian defect were below \(9\times10^{-16}\) in the small FP64 ambient fixture. In the axis-tail intervention at \(R=10^6\), the guarded contextual derivative was \(0.25698\), versus \(2.57\times10^5\) for undamped orientation. Only generated synthetic inputs were used. [Implementation](../../src/candidates/coherent_phase_anisotropic.py) · [CPU audit](../../experiments/coherent_phase_anisotropy_checks.py) · [Archived results](../../experiments/results/coherent_phase_anisotropy_checks.json)

The disk-automorphism closure and Poisson family are established. The contribution is the fixed physical quotient and conditional impossibility result for the specified branch, with a matched-budget radial-direction actuator and conditioning proof. [Möbius and circular Cauchy, McCullagh](https://www.stat.uchicago.edu/~pmcc/pubs/paper28.pdf) · [Circle normalizing flows, Rezende et al.](https://proceedings.mlr.press/v119/rezende20a.html)
