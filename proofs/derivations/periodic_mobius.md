# Periodic Möbius lifts with contextual radii

[Candidate implementation](../../src/candidates/periodic_mobius.py) · [CPU checks](../../experiments/periodic_mobius_checks.py) · [Raw results](../../experiments/results/periodic_mobius_checks.json) · [Independent angular density analysis](harmonic_phase_density_separation.md)

## Lift, inverse, and ambient determinant

Pair tokens in a fixed order, optionally after a predetermined cyclic shift, and regard each paired feature as a Cartesian plane \(z=ru\), \(r\ge0\), \(u\in S^1\). Given \(k\in\mathbb N\) and \(|A|<1\), let

\[
M_A(v)=\frac{v+A}{1+\overline A v},\qquad D_A(u)=1+\overline A u^k,\qquad
L_{k,A}(u)=u\exp[-(2i/k)\arg D_A(u)] .
\]

The denominator lies in the open right half-plane, giving a smooth phase on the entire circle. On \(|v|=1\) the identity \(M_A(v)=v\,\overline{(1+\overline A v)}/(1+\overline A v)\) shows \(L_{k,A}(u)^k=M_A(u^k)\). Recomputing the reverse denominator gives

\[
D_{-A}(L_{k,A}(u))=\frac{1-|A|^2}{D_A(u)} .
\]

Its argument is exactly the negative of the forward argument within the same branch. Thus \(L_{k,-A}\) is the explicit inverse, including across all sector boundaries. Taking the principal \(k\)th root of \(M_A(u^k)\) alone would identify distinct phases related by \(k\)th roots of unity and fail even at \(A=0\). The lifted map instead respects sector translations without identifying them.

The angular slope of the lift is the slope of \(M_A\) at \(u^k\), since differentiating the \(k\)s on both sides cancels them. It is

\[
J_{k,A}(u)=\frac{1-|A|^2}{|1+\overline A u^k|^2}>0 .
\]

Use the amplitude \(A_i=\alpha g(r_i)B_i(\mathbf t)\) for each plane \(i\), with \(\alpha<1\), a noncausal conditioner \(B\) taking values in a product of complex unit disks, and

\[
t(r)=\frac{r^2}{1+r^2},\qquad g(r)=4t(r)(1-t(r)).
\]

Map \(z_i\mapsto r_i L_{k,A_i}(u_i)\), with zero planes fixed. All amplitudes recover from the output radii. In nonzero polar charts, the radial coordinates are fixed and the angle-by-angle block is diagonal. Radii can enter every angle row. The Cartesian factors \(r_i\,dr_i\,d\theta_i\) cancel, so the exact full log determinant is \(\sum_i\log J_{k,A_i}(u_i)\). With multiple modes, the same pass computes amplitudes for each mode, then evaluates their actions in order. Inversion negates amplitudes and reverses the order. The exact log determinant is the sum at the intermediate states. The two-harmonic sequence is a composition of exact flow maps, and does not claim to solve the simultaneous vector field sum in one step.

## Uniform Cartesian conditioning

Let \(L_B\) bound the Euclidean derivative of the conditioner from the stacked \(t\) coordinates to the stacked amplitudes before applying \(g\) and \(\alpha\). For the prototype, bounded Q/K/V rows, the margin of the normalized factored signed kernel, the fanout normalization in the readout, and the final disk projection give such a bound independent of pair and feature counts at fixed head widths, numbers of modes, and readout scale. The projective normalization is \(B=\xi/\sqrt{1+\lVert\xi\rVert^2}\), whose derivative norm is at most one. The argument for the factored kernel and readout is the same Frobenius-norm argument as in the [compact radial layer](compact_pair_radial.md#cartesian-conditioning).

On each nonzero plane, in orthonormal input and output polar frames, the full derivative is a block triangular matrix with identity radial block, diagonal angular block, and shear \(S\) from radial to tangential coordinates. The angular slopes are bounded above by \(M=(1+\alpha)/(1-\alpha)\) and below by \(1/M\). The phase shift's derivative with respect to the complex \(A\) has norm at most \(2/[k(1-\alpha)]\). The physical angular displacement derivative multiplies this by \(r_i\). From the closed forms,

\[
\sup |r g'(r)|=\frac{4}{3\sqrt3},\quad
\sup r g(r)=\frac{3\sqrt3}{4},\quad
\sup |t'(r)|=\frac{3\sqrt3}{8}.
\]

Therefore

\[
\|S\|\le \frac{2\alpha}{k(1-\alpha)}
\left(\frac{4}{3\sqrt3}+\frac{27}{32}L_B\right),\qquad
\|DF\|,\ \|DF^{-1}\|\le M+\|S\|_{\mathrm{bound}} .
\]

The inverse has the same bound because it simply negates \(A\). At zero radius, \(g(r)=O(r^2)\), so displacement is \(O(r^3)\), the angular multiplier tends to one, and radial and remote shears involving that vanishing plane tend to zero. The same holds for the inverse, establishing the globally \(C^1\) extension. Integrating the norm bounds gives global bi-Lipschitz continuity for each mode. Composition multiplies the bounds.

The receiver guard is essential to this proof. A fixed nonzero amplitude with no near-origin damping gives a homogeneous degree-one map on the plane. If such a map were differentiable at zero it would equal its linear derivative everywhere. A linear norm-preserving map cannot have the nonconstant angular slope of a nonzero \(A\). A donor-dependent amplitude without large-receiver damping also has no uniform bound. Take \(A_i=\alpha t(r_j)\) real for a foreign plane \(j\), a finite nonzero donor radius, and \(u_i^k=i\). The nonzero angular sensitivity to \(r_j\) is then multiplied by arbitrarily large receiver radius \(r_i\).

The real-arithmetic guard is evaluated in the prototype using max-scaled squared coordinates, so a large Cartesian square need not overflow. For \(D_A=x+iy\), the \(k=1\) phase factor is \(\overline D_A^{\,2}/|D_A|^2\), and the \(k=2\) factor is \(\overline D_A/|D_A|\). Both are evaluated as an incremental change from identity with positive denominators. Each mode costs constant work per plane, with one additional square root for its \(k=2\) factor. Signed factored attention has linear length scaling at fixed features and head widths.

## What the higher mode buys

At fixed positive radius, both real axes of each complex amplitude are available near zero using static table values. Along a fixed amplitude axis the hyperbolic parameter gives an exact one-parameter group. This follows from the addition rule for real Möbius parameters on that axis, and its continuous lift beginning at the identity. Differentiating at zero produces the two vector fields \(\sin(k\theta)\partial_\theta,\cos(k\theta)\partial_\theta\) up to nonzero constants. In the complexified algebra,

\[
[e^{im\theta}\partial_\theta,e^{in\theta}\partial_\theta]
=i(n-m)e^{i(m+n)\theta}\partial_\theta.
\]

Modes \(1,2,-1,-2\) generate the constant mode and all other Fourier modes, recursively bracketing \(1\) with each positive mode \(n\ge2\) and doing the same for negative modes. Thus the real generated algebra contains all trigonometric-polynomial vector fields. On one fixed circle this gives \(C^s\) approximation of smooth orientation-preserving circle diffeomorphisms at arbitrary depth, for each finite \(s\). A monotone lift \(h\) of the target admits the straight-line isotopy \((1-t)\mathrm{id}+t h\) with positive derivative. Approximate its smooth time-dependent Eulerian velocity by time-stepped Fourier polynomials. Lie–Trotter products approximate sums, and the four-flow commutator with step \(\sqrt{\epsilon}\) approximates a bracket flow step \(\epsilon\) with \(O(\epsilon^{3/2})\) local error in \(C^s\) on the circle. Smooth ODE dependence and refinement give the approximation. This argument supplies neither a useful depth rate nor simultaneous control across radii and planes with shared tables.

There is an exact population separation from all stacks using only the ordinary \(k=1\) mode with these fixed planes and radius-only context. Conditional on the radii, a \(k=1\) stack is a disc automorphism in each plane. A uniform incoming phase can only become a wrapped Cauchy with parameter \(B\), including the uniform \(B=0\) case. For the lifted \(k\)-mode target with a uniform input, deck symmetry forces \(E[u^n]=0\) unless \(k\mid n\), and \(E[u^{kn}]=A^n\) by averaging the analytic Möbius map over the circle. Its angular density is \(p_A(u)=(1-|A|^2)/(2\pi|1-\overline A u^k|^2)\). For a conditional \(k=1\) model \(q_B\), the absolutely convergent logarithmic Fourier series gives

\[
E_{p_A}\log(2\pi q_B)
=\log(1-|B|^2)-\frac2k\log|1-\overline B^{\,k}A|
\le 0 \quad (k\ge2).
\]

For \(B\ne0\) the inequality is strict because \(|1-\overline B^{\,k}A|>1-|B|^k\ge(1-|B|^2)^{k/2}\). The closest \(k=1\) conditional model is uniform and the exact population gap is \(-\log(1-|A|^2)\), the negative mean forward log determinant under uniform phase. The same result integrates over contextually varying \(A(\mathbf r)\) when the model and target use the same radial law.

There is also a shared obstruction across all modes at fixed pairing. All original radii stay fixed. Each phase evolves independently of other phases conditional on all those radii, even though its amplitude can depend on every radius. A Gaussian base therefore always gives a product conditional phase law, and target conditional total correlation is an irreducible KL term for this family. Changing fixed pair layouts or composing with radius-moving feature maps changes that argument. This is complementary to the earlier [relative-phase action](edge.md), which can directly transmit phase between selected planes.

## Evidence and scope

The prototype compares branch-free formulas with independent complex argument evaluation, runs full FP64 Jacobian checks including independent outputs, tests exact zeros and mixed \(10^{200}\) and \(10^{-230}\) inputs, and checks both input and parameter derivatives for orders \(1,2,(1,2),(2,1)\). Maximum reconstruction and full log determinant discrepancies were \(1.33\times10^{-15}\) and \(1.78\times10^{-15}\). A remote radius intervention shifted a receiver coordinate by \(0.07622\) while changing only the remote phase had exactly zero effect. At \(|A|=0.61685\), deterministic angular quadrature verifies the exact \(k=1\) conditional gap of \(0.47884\) nats, and the \(k=2\) target first harmonic vanishes to roundoff. The executed bracket commutator produces the predicted third harmonic.

The powered Möbius reduction, \(k\)-sector structure, and higher-harmonic sinusoidal dynamics appear in Gong and Pikovsky. Circle Möbius likelihood models and their closure under composition appear in Rezende et al. The contribution examined here is their contextual Cartesian lift with recoverable amplitude fields, a uniform length-independent distortion proof, and a matched angular density separation at fixed radii. CUDA performance, learned sequence modeling, and priority of this combination have not been established. [Gong and Pikovsky, §§III.B and IV](https://arxiv.org/pdf/1909.07718#page=4) · [Rezende et al., §2.1.1](https://proceedings.mlr.press/v119/rezende20a/rezende20a.pdf#page=2)
