# Radius-dependent phase charts for compact pair transport

[Implementation](../../src/candidates/radial_phase_transport.py) · [Independent scalar and ambient audit](../../experiments/radial_phase_transport_checks.py) · [Raw CPU results](../../experiments/results/radial_phase_transport_checks.json)

## Formula, recovery, and determinant

Use the [compact pair-radial layout and spline](compact_pair_radial.md). Each paired feature is a complex coordinate \(z=ru\), \(r=|z|\), \(u\in S^1\). Let \(C_r\) be a known radius-dependent circle diffeomorphism and set

\[
\Phi(ru)=r C_r(u),\qquad \chi=C_r(u),\qquad \psi(z)=\gamma(r)\chi .
\]

Set \(\Phi(0)=\psi(0)=0\). The \(\gamma\) taper equals one throughout the movement annulus \([a,b]\), and vanishes near zero and above a finite radius. Noncausal attention over all pair descriptors produces the compact quadratic radius spline \(f_\zeta\) for each plane. The map and inverse are

\[
F(ru)=R C_R^{-1}(\chi),\quad R=f_\zeta(r),\qquad
F^{-1}(Ru')=rC_r^{-1}(\chi),\quad \chi=C_R(u'),\quad r=f_\zeta^{-1}(R).
\]

The output recovers all signatures, since all radii that change stay in the plateau and all others are fixed. The same attention computation therefore recovers every table. If two inputs have identical outputs, their tables agree, their original radii agree by strict scalar monotonicity, and their phases agree by invertibility of \(C_r\). An output zero forces an input zero. The same inverse recipe applies to every independent output. No angle coordinate or branch unwrapping is needed in either implemented mode.

Equivalently, on the whole Cartesian product space \(F=\Phi^{-1}G\Phi\), where \(G\) is the original compact pair-radial map in the changed chart. Write \(A_r(u)>0\) for the angle derivative of \(C_r\) at \(u\). In the orthonormal polar frame, \(D\Phi\) is a rotation times a triangular matrix with diagonal \(1,A_r(u)\). The full Cartesian log determinant is the sum over active planes of

\[
\log f_\zeta'(r)+\log(R/r)+\log A_r(u)-\log A_R(u').
\]

The third and fourth terms can also be evaluated as the log angle derivative of \(C_R^{-1}C_r\) at fixed radii. Derivatives of \(R\) through attention and angle already enter \(DG\). They lie outside its determinant blocks, as in the compact radial proof. This chain-rule argument retains those dependencies even though evaluating the closed form treats the old and new radius as two known scalars. Each inverse has the opposite log determinant at its corresponding state.

## Two algebraic charts

**Rotation.** Let \(c(t)=(1+it)/(1-it)\) and use \(C_r(u)=\overline{c(\lambda r)}u\). Here \(\lambda\) is a learned bounded real coefficient per feature. The net physical output phase is the old phase multiplied by \(c(t)\), where

\[
t=\frac{\lambda(R-r)}{1+\lambda^2rR}.
\]

The denominator is positive and \(A_r=1\). The derivative of the angular chart in logarithmic radius has magnitude \(\lvert 2\lambda r/(1+\lambda^2r^2)\rvert\le1\). Therefore \(\Phi,\Phi^{-1}\) both have operator norm bounded by \((1+\sqrt5)/2\), the maximum singular value of a unit shear, uniformly over \(\lambda\) and radius.

**Möbius.** Let \(M_b(u)=(u+b)/(1+bu)\) for real \(b\in(-1,1)\). A learned coefficient \(|\beta|\le\alpha<1\) sets \(b(r)=\beta r/(1+r)\) and \(C_r=M_{b(r)}\). The net phase map is \(u'=M_t(u)\), with

\[
t=\frac{b(r)-b(R)}{1-b(r)b(R)}
=\frac{\beta(r-R)}{(1+r)(1+R)[1-b(r)b(R)]},
\qquad
\log A_r(u)-\log A_R(u')=\log(1-t^2)-\log|1+tu|^2.
\]

This follows from the real Möbius composition law and \(M_b^{-1}=M_{-b}\). Both chart parameters have the same sign at every nonnegative radius, which gives \(|t|\le\alpha\). For \(u=x+iy\), the directly evaluated unit-vector displacement is

\[
M_t(u)-u
=\frac{2ty}{(1+tx)^2+(ty)^2}\,[y-i(t+x)] .
\]

The denominator is uniformly positive. The corresponding rotation formula also evaluates the unit-vector displacement, so both modes return exact numerical identity when the radius displacement is zero. The implementation uses each formula only with safe radii near zero and at large inactive inputs, and never reconstructs an angle from an argument.

For \(\theta=\arg u\), the angular derivative of \(M_b\) lies in \([(1-\alpha)/(1+\alpha),(1+\alpha)/(1-\alpha)]\). The magnitude of the parameter derivative of its angle is \(2|\sin\theta|/(1+2b\cos\theta+b^2)\le2/(1-b^2)\). Squaring this inequality reduces it to \([(1+b^2)\cos\theta+2b]^2\ge0\). Consequently the radial shear of either chart direction satisfies

\[
|\partial_{\log r}\arg M_{\pm b(r)}(u)|
\le \frac{2|\beta|r}{1+2r+(1-\beta^2)r^2}
\le \frac{\alpha}{1+\sqrt{1-\alpha^2}} .
\]

Adding that bound to \((1+\alpha)/(1-\alpha)\) gives a uniform norm bound for each of \(\Phi,\Phi^{-1}\). At the origin, either chart satisfies \(\Phi(z)-z=O(r^2)\), its angular multiplier tends to one and its radial shear tends to zero. The same facts hold for its inverse. Thus the Cartesian charts are globally \(C^1\), including at zero and the real-axis argument seam. The compact radial plateaus, spline gluing, and boundedness then give a global \(C^1\) diffeomorphism. The one-layer forward and inverse Lipschitz bounds of \(G\) multiply by at most the product of the two chart bounds. The implemented chart adds \(O(PD)\) work and intermediate scalars and one learned number per feature. It adds no dense transform, new attention pass, or extra scalar solve.

## What expressivity changes

The rotation can cross a coordinate sign boundary. The Möbius chart can cross the real-coordinate sign boundary, retains the sign of the imaginary coordinate, and fixes the two real-axis directions. If \(r=R\), both actions fix the entire plane at that point. More generally the physical phase motion along a fixed recovered \(\chi\) is bounded by the chart's logarithmic-radius shear bound times \(|\log(R/r)|\). A near-identity radial warp thus gives a near-identity phase action. A remote donor can change radius and physical phase together, but its effect on one receiver plane lies in the single tangent of \(R\mapsto R C_R^{-1}(\chi)\). The compact chart's cross-pair differential rank ceiling survives this change of coordinates.

For a fixed pairing and chart, every depth preserves the complete vector of chart phases and membership in the inner and outer radial tails. Intervening feature transformations or changes in pairing or chart permit different invariants. This does not establish a finite-depth approximation guarantee.

An exact probability-transport witness uses a circular standard Gaussian in one plane and a direction-independent spline. Select four bins and interior slope deviations \(s,0,-s\) for \(s>0\). The integrated deviation is strictly positive in the movement annulus. Then \(R=f(r)>r\) there. With \(\beta>0\), \(t<0\) in the annulus and \(t=0\) elsewhere. Given \(R\), the old phase was uniform and the new phase is its image under \(M_t\). The conditional phase density is the wrapped Cauchy with parameter \(t\), and its first circular moment is exactly \(t\) by averaging the analytic disk automorphism over the unit circle. The unconditional first phase moment is therefore strictly negative. Every pure radial stack with the same physical pair planes preserves the original uniform phase marginal, irrespective of how its spline parameters depend on directions. In the static-spline rotation control the conditional phase stays uniform, because the rotation angle depends only on the radii. The Möbius witness thus isolates a joint density-and-direction effect beyond both fixed-origin radial transport and radius-preserving relative phase.

### Varying real Möbius charts at fixed pairing

Every real Möbius chart preserves the complete sign vector of right-token coordinates, even with layer-specific coefficients, arbitrary recoverable context, or inverse layers. Indeed, the new imaginary coordinate is the old one multiplied by \((R/r)(1-t^2)/|1+tu|^2>0\). The two real directions are fixed as well. If the annulus is shared, every radius outside its open interior is individually fixed. For a standard Gaussian base, the right-coordinate sign law therefore stays uniform. In the mixer-only model, the KL divergence from a target to the model is at least the divergence of their sign laws by data processing.

Within either open half-annulus, define \(s=\log|\tan(\arg(u)/2)|\) and \(H_\beta(r)=2\operatorname{atanh}(\beta r/(1+r))\). The tangential law is

\[
s'=s-2\operatorname{atanh}(t)=s+H_\beta(R)-H_\beta(r).
\]

For any realized radius path \(r_0,\ldots,r_L\), \(|s_L-s_0|\le\sum_{j=0}^{L-1}|H_\alpha(r_{j+1})-H_\alpha(r_j)|\) at coefficient bound \(\alpha\). For a fixed admissible radius path this bound is sharp as a supremum when the layer coefficients can be selected independently of the radius path. To see this, \(|\partial_r H_\beta|\) is increasing in \(|\beta|\), and taking each \(\beta_j\) to its positive or negative limit can align all increments. The earlier shear bound also bounds each increment by \(\alpha/(1+\sqrt{1-\alpha^2})\) times \(|\log(r_{j+1}/r_j)|\).

A two-layer construction achieves a pure phase action. Use a direction-independent spline \(f\) with coefficient \(\beta\), then its scalar inverse with coefficient \(-\beta\). The final radius is the original \(r\), and the half-angle log coordinate shifts by \(2[H_\beta(f(r))-H_\beta(r)]\). The resulting circle action is \(M_\tau\) with \(\tau=-\tanh[H_\beta(f(r))-H_\beta(r)]\). Its exact Cartesian determinant is the angular derivative of \(M_\tau\). The radial slope factors cancel and the \(r\)-dependence of \(\tau\) only enters a triangular off-diagonal. This cancellation requires the second radius layer to use the same scalar table as the first. Sharing learned attention weights alone does not ensure that, since changing the chart generally changes the recovered signatures at the intermediate state.

The second step explicitly uses the inverse evaluator. Any finite composition of direction-independent forward piecewise-polynomial splines with a globally identity radius map must consist of identity splines if each is \(C^1\) and has identity tails. Refine the positive radial axis by the preimages of all intermediate knots. On each open interval of the refinement all degrees multiply to one, so every constituent spline is affine on the entire image of each such interval. Strict monotonicity and surjectivity imply every nonempty spline piece is reached. Continuity of the first derivatives and the identity tails then force every constituent to equal the identity. Input-dependent spline tables fall outside this polynomial argument.

At any fixed interior radius use a spline with \(f(r)>r\). Varying the signed coefficient allows an interval of positive and negative translations of \(s\) around zero, so repeating the radius-restoring cycle reaches any phase in the same open half-circle in finitely many layers. Radius-only steps can reach every radius in \((a,b)\). For four bins the spline with interior deviations \(h,0,-h\), \(h>0\), moves every interior radius toward \(b\). Its iterates converge monotonically to \(b\) from anywhere inside. Adjusting the final step continuously from \(h=0\) to the chosen \(h\) hits any bracketed target, and inverse steps reach smaller radii. Thus each open half-annulus is one single-plane pointwise orbit, with the two real rays as separate orbits inside the annulus. This argument uses a direction-independent subfamily and applies to one plane at a time. It does not show simultaneous control of multiple planes with shared tables.

An alternate pairing can move a previously right-side token to the left side, where the coordinate can switch sign, as in the sign-crossing witness above. Schedules that keep a common set of right-only tokens preserve their signs regardless of the matching. Orthogonal feature conjugation can also break physical coordinate signs. Take a right token with chart coordinates \((1,1-\epsilon)\) and put the physical sign test along the difference of those two channels. Increasing only the second chart radius in the zero-phase subfamily reverses that difference for small \(\epsilon>0\). A common conjugating basis still preserves the corresponding chart sign vector, and any sequence of origin-preserving tokenwise feature maps at fixed pairing retains the zero set of each entire right-token row. A cheaper way to remove the sign barrier is to allow a complex axis per layer. For \(M_{tA}(u)=(u+tA)/(1+t\overline A u)\), \(|A|=1\), the same radius-restoring cycle applies in the rotated plane. Small signed \(t\) give local motions in both directions except at \(\pm A\). Two nonparallel axes have no common fixed directions, so on any fixed interior radius repeated cycles can reach every phase. This follows by compactness of the circle and the continuous nonvanishing maximum of the two small-parameter angular velocities. This complex-axis extension is an analytic proposal.

## Numerical and literature scope

The CPU audit compares independent complex scalar constructions in both directions, computes full Cartesian Jacobians at independent outputs, tests the seam, tests exact origin and cutoff cases, verifies recoverable global context and checks input and parameter derivatives. Maximum FP64 ambient determinant discrepancy was \(1.50\times10^{-15}\), reconstruction discrepancy \(4.44\times10^{-16}\), and inverse differential-product error \(6.66\times10^{-16}\). The independent scalar oracle agreed in state to within \(1.78\times10^{-15}\). In controlled sign-crossing fixtures the Möbius coordinate moved from \(10^{-4}\) to \(-0.06313\) and the rotation coordinate from \(-10^{-4}\) to \(0.24083\), both with nonzero log determinant. Deterministic Gaussian quadrature gave first angular moment \(-0.01197\) for the Möbius witness and zero to roundoff for the static rotation control.

Angular-conditioned radius maps and their radial Jacobians are established in Gerdes and Cheng. Their same-origin map keeps the physical direction fixed. Spiral-stretch mappings already combine radius changes and rotations. Circle Möbius layers and the concentration they produce from uniform phases are established. The contribution examined here is the radius-linked chart, recoverable pair-level contextual attention, and the same one-scalar inverse with an explicit Cartesian density certificate. The repository's earlier [relative-phase action](edge.md) uses paired phase contrasts while preserving the original radii. Neither the chart conjugacy nor the individual scalar and circular maps give a priority claim. The fused spline is an injected backend available to both modes. The audit checks its dispatch interface using the native evaluator and provides no CUDA or image-density measurements. [Gerdes and Cheng, §4.4](https://arxiv.org/html/2601.10774v1#S4.SS4) · [Astala et al., quasiconformal rotation and stretching](https://arxiv.org/abs/1303.2325) · [Rezende et al., §2.1.1](https://proceedings.mlr.press/v119/rezende20a/rezende20a.pdf#page=2)
