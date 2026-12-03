# Monomial signed invariants and conditioning

For \(P\) ordered pairs of complex coordinates, write \(q_i=z_i^2\overline{w_i}\). The invariants distinguish a signed pair from its simultaneous reversal, since \((z_i,w_i)\mapsto(-z_i,-w_i)\) sends \(q_i\) to \(-q_i\). Real and imaginary components can serve as two signed remote value channels.

## Fibre and determinant

Where \(z_i\ne0\), use the real coordinate chart \((z_i,w_i)\mapsto(z_i,q_i)\), with \(w_i=\overline{q_i/z_i^2}\). The chart determinant has absolute value \(|z_i|^4\), the absolute real determinant of \(w\mapsto z_i^2\bar w\). Suppose a pairwise family \(f_i(z_i;q)\) is a complex-coordinate diffeomorphism fixing zero and satisfies \(f_i(z_i;q)=s_i\rho_i z_i\), with \(s_i>0\) and \(|\rho_i|=1\). Its exact lift is \(z_i'=s_i\rho_i z_i\) and \(w_i'=s_i^{-2}\rho_i^2 w_i\). The inverse uses the same \(q\), first inverts \(f_i\) within the recovered fibre, and divides the second endpoint by \(s_i^{-2}\rho_i^2\).

The full ambient log absolute determinant is

\[
\sum_i \bigl(\log|\det D_{z_i}f_i(z_i;q)|-4\log s_i\bigr).
\]

In the chart the invariant block is the identity. All contextual derivatives through \(q\) occur in an off-diagonal block. A \(C^1\) Cartesian lift with a continuous candidate log determinant extends this identity to \(z_i=0\) by density. Its singular fibre \(q_i=0\) is the union of the coordinate axes \(\{z_i=0\}\cup\{w_i=0\}\). A multiplicative lift preserves each of those axes individually. Across any composition of pairings, a token exactly zero remains zero until a component that acts across that zero stratum is added.

For \(q_i\ne0\) the fibre is \(\mathbb C^\ast\). Its real coordinates are \((\log|z_i|,\arg z_i)\), and a complex scaling of \(z_i\) updates these independently, with the other endpoint forced by \(q_i\). Constant complex scalings can send any point of a fixed nonzero fibre to any other point. This is fibre-wise point reachability. Approximation of arbitrary contextual diffeomorphisms requires further control over the family on entire sets of fibres and changes of pairings.

## Failure of uniform Cartesian conditioning

Consider a smooth pairwise lift whose recipient \(F_j\) depends on a different pair \(i\) only through \(q_i\). If its derivative \(J=\partial F_j/\partial q_i\) is nonzero at some configuration, then by continuity choose a configuration with \(q_i\ne0\). Hold the entire recipient input and every \(q\) fixed. Vary the donor point along \(z_i=\epsilon e^{\mathrm i\theta}\), \(w_i=\overline{q_i/z_i^2}\). For a real two-dimensional infinitesimal perturbation of \(z_i\), with \(w_i\) fixed in the differentiation,

\[
D_{z_i}q_i[\delta z_i]=2z_i\overline{w_i}\,\delta z_i = (2q_i/z_i)\delta z_i .
\]

Complex multiplication is a scaled real isometry. The remote Jacobian block therefore has operator norm \(2|q_i|\|J\|_{\mathrm{op}}/\epsilon\) and diverges as \(\epsilon\to0\). Replacing \(q_i\) by any smooth compactification of \(q_i\) leaves this conclusion valid wherever the resulting response is nonconstant. For a conditional recipient diffeomorphism, the nonzero derivative with respect to the same fixed invariant persists in its conditional inverse by implicit differentiation. Applying the same donor path to the ambient inverse proves unbounded inverse derivative as well. This gives a finite-length obstruction to a uniform bi-Lipschitz bound for genuinely nonlocal maps of this form. On compact Cartesian sets the smooth diffeomorphism and its inverse have finite local derivative bounds.

The witness also explains why a guard that examines \(q_i\) alone cannot control donor-side differential sensitivity. The entire sequence lies on one fibre with an unchanged \(q_i\). A recipient-side guard independent of actual donor amplitudes has the same limitation whenever the chosen recipient remains active.

## Compact donor support with an invariant guard

There is a direct relaxation. Fix \(0<a<b\), a smooth invariant amplitude gate \(\chi(q_i)\) vanishing for \(|q_i|\ge Q\), and a smooth donor gate \(g_i=\beta(|z_i|^2+|w_i|^2)\). Let \(\beta=1\) through \(B>b^2+Q^2/a^4\) and \(\beta=0\) at and above \(B+1\). Permit local motion only if \(a<|z_i|<b\) and \(\chi(q_i)>0\), and ensure the motion stays inside that same annulus. Every moved pair has \(|w_i|\le Q/a^2\) by the invariant relation. Consequently \(g_i=1\) before and after each nonidentity action. At all other pairs the action is the identity. The \(g_i\) are thus recovered analytically everywhere, including the region where \(\beta\) transitions. The attention readout uses \(g_iq_i/\sqrt{1+|q_i|^2}\) and other compactly supported donor features derived from \(q_i\) and \(g_i\).

For explicit radial motion, use \(t=(r-a)/(b-a)\) and

\[
\Phi(t)=\frac{2t-1}{t(1-t)},\qquad
\Phi^{-1}(u)=\frac12+\frac{u}{2(2+\sqrt{4+u^2})},
\qquad t'=\Phi^{-1}(\Phi(t)+\chi(q_i)\tau_i).
\]

The contextual \(\tau_i\) is bounded and recovered from the guarded signatures. The inverse negates \(\tau_i\). The dimensionless shift is \(O(t^2)\) near zero and \(O((1-t)^2)\) near one, so gluing to the identity is \(C^1\). The derivative ratio in the active interval is \(\Phi'(t)/\Phi'(t')\), where \(\Phi'(t)=t^{-2}+(1-t)^{-2}\). It extends to 1 at the boundary. The radial contribution to the ambient log determinant is \(\log(\partial r'/\partial r)-3\log(r'/r)\).

A first-order circle Möbius map may precede the radial action. Its rotation \(\rho=(1+A\bar z)/(1+\bar A z)\) admits the same monomial lift, with \(s=1\). A bounded coefficient contains \(\chi(q)\) and a factor vanishing quadratically at both annulus boundaries. Its affected radii and donor gates are invariant. The inverse first inverts the radial action and then inverts the angular map by replacing \(A\) with \(-A\) at the recovered radius. The angular log determinant is \(\log(1-|Az|^2)-2\log|1+\bar A z|\). For the guarded architecture with a smooth bounded conditioner and fixed finite sequence length, the nonidentity local displacements are supported in compact recipient coordinates, and their contextual sensitivity to donors is supported in compact donor coordinates. Both Jacobians are uniformly bounded. This conclusion requires that the conditioner omit any unguarded function of a remote \(q_i\).

## Matched removal of signed remote information

Set \(h_i=g_iq_i/\sqrt{1+|q_i|^2}\). Use \(g_i\), \(|h_i|^2\) and identical lag features in all attention queries and keys. Include the same signed \(h_j\) directly in every recipient predictor. In remote values, compare the two-dimensional odd \(h_i\) with the two-dimensional parity-even directional signal \(h_i^2/\sqrt{\delta+|h_i|^2}\), for fixed \(\delta>0\). An additional energy-only arm fills those same two channels with separate standardized functions of \(|h_i|^2\), with identical parameter shapes. Excluding the recipient from the remote sum isolates a remote intervention at fixed local information.

For the manipulation check, replace one donor pair with its simultaneous sign reversal while fixing the recipient and every other input. This preserves donor energy, query and key descriptors, chart support, and all parity-even values. Compare recipient output displacement and its own log determinant, or replay the intervention in the remote value path while keeping local preprocessing fixed. The parity-even and energy arms have exact recipient invariance for this intervention by construction. A changed signed-arm recipient is a positive check of nonlocal use. This intervention does not estimate an effect on an observed weather process.

## Production variant and independent audit

The production layer works in \(E=|z|^2/2\), with a compact quadratic spline in the plateau of an energy window. Its recovered signature is the product of the window, an invariant product taper and the bounded signed monomial. The compact spline maps its whole support interval onto itself, so the signature immediately before and after the radial action is the same. Angular motion also preserves the signature. The componentwise eligibility mask only excludes points where the window or the product taper must already vanish. Near the source mask boundary, \(E\) reaches the outer window edge. Near the partner mask boundary, either \(E\) is below the lower window edge or \(|q|\) exceeds the product taper edge. This permits finite extreme inputs without evaluating the cubic product there.

The radial log determinant simplifies to \(\log(dE'/dE)-2\log(E'/E)\), since the Cartesian measure of the first complex coordinate is \(dE\,d\theta\). The angle-only arm composes three explicit circle lifts, and inverts them in reverse harmonic order with the same recovered coefficients. For order \(k\), the action changes \(\arg z\) by \(2\arg(1+A\bar u^k)/k\) with \(u=z/|z|\) and a radius-tapered \(A\). Differentiating with respect to the angle cancels the division by \(k\). The derivative is the same Poisson-kernel expression as for the fundamental character with \(\bar u\) replaced by \(\bar u^k\).

The normalized production attention has off-diagonal weights proportional to \(1+\gamma\,\hat Q_i^\mathsf T\hat K_j\) with \(\gamma=0.8\) and vectors of norm at most one. For \(P\ge2\) pairs, each weight after normalization is at most \(9/(P-1)\), the row sums are one, and the column sums are at most nine. Its linear operator norm over tokenwise Euclidean coordinates is at most three. For variations of a remote key or value, the corresponding output block derivative is \(O((P-1)^{-1})\) by the quotient rule and the lower row denominator \((P-1)(1-\gamma)\). Own-query and local-readout derivatives are bounded independently of \(P\). The compact Cartesian guard bounds the local map derivatives where context affects the transfer. Applying the same argument to the inverse and the block-matrix row and column sums gives length-independent Jacobian bounds at fixed widths, supports and parameter caps. Depth composes these layer bounds multiplicatively.

The independently executed production-source audit covered all four variants at odd, even and singleton lengths, both singular axes, both sides of spline and taper boundaries, and a hard eligibility boundary. Maximum FP64 closed-cycle state and ambient logdet discrepancies were \(6.67\times10^{-16}\) and \(2.23\times10^{-15}\). The inverse-Jacobian product differed from the identity by at most \(1.96\times10^{-13}\). The four-block shift and role-reversal stacks also passed independent complete Jacobian checks on an odd length. The explicit remote attention agreed with dense self-excluded attention to \(2.78\times10^{-16}\). All four experimental arms have 1,864 scalars. The same-weight remote reversal changed both recipient endpoints and its logdet in the signed arm, while the axis arm gave bitwise invariance on the fixture. The raw report includes the audited production source hash. [Executable audit](../../experiments/monomial_production_audit.py) · [Raw output](../../experiments/results/monomial_production_audit.json)
