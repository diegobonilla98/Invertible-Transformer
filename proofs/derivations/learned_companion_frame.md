# Learnable companion frames and an invariant torus guard

The width-four companion frame uses unit quaternions

\[
q_L=(1,l)/\sqrt{1+\|l\|^2},\qquad
q_R=(1,r)/\sqrt{1+\|r\|^2},\qquad l,r\in\mathbb R^3 .
\]

In the existing quaternion table convention, \(Qz=q_L z\overline{q_R}\). Norm multiplicativity makes \(Q\) orthogonal, and its determinant is positive by continuity from identity. At \(l=r=0\), the differential of the linear action sends a tangent to \(z\mapsto lz-zr\), viewing \(l,r\) as pure imaginary quaternions. A vanishing action at \(z=1\) forces \(l=r\). Commutation with every quaternion then forces \(l=r=0\). The six parameters span the tangent space of \(SO(4)\) at the identity.

The implementation forms \(Q\) as a bilinear contraction with a constant quaternion table. It normalizes the quaternion components with a scaled sum of squares. An external orientation-preserving basis \(Q_0\) can be supplied and is standardized to its orthogonal polar factor at construction. The frame becomes \(Q_0Q\), with \(Q_0\) stored in model state. The trained factor is initialized to identity by default. Freezing the frame disables gradients to its quaternion parameters and any optional radius slopes. The forward evaluation is free of Python scalar reads and uses explicit products for the four face gates.

## Full chart placement

As in the [original aligned chart](orthogonal_anchor_transport.md), use the orthogonal Haar sum and difference to write a token pair as anchor \(A\) and companion \(B\). The old frame \(F(u)\) depends on the preserved anchor direction \(u\). Replace it with \(F(u)Q\) everywhere, including the tail signatures and all companion coordinates. At fixed anchor coordinates the frame and fixed coordinate scalings have the same absolute Jacobian as before. Derivatives of the frame with respect to the anchor lie in the off-diagonal chart blocks.

The scalar spline preserves the original guard signature in these new coordinates. For the spherical action, the unit ball stays strictly within the companion unit cube and is mapped into itself. For the character action, its two plane radii are preserved in this same frame. On the active product of disks, each radius is less than one, so each learned coordinate stays in the corresponding unit interval. The taper is identically zero throughout that inner cube. At a physical companion eligibility boundary, any active input and output still satisfy \(\|B\|<\sqrt d\,V_{\mathrm{out}}\) from the coordinatewise tail bounds. Thus a change of orientation leaves the support and guard arguments valid.

The inverse reconstructs the same learned frame from the output anchor and recovers the contextual coefficients from the same invariant signature. It applies the original angular inverse and scalar-spline inverse in reverse order. The exact full determinant is the original scalar likelihood contribution, the anchor radial volume ratio, and the original angular contribution evaluated in the learned chart. With a zero learned factor and no external basis, this placement reproduces the original layer at the same weights.

## Angle-only placement

Keep the original spline and original contextual signature. Inside its angular stage use the conjugation

\[
\Psi^{-1}\circ H_{g,\theta}\circ\Psi,\qquad \Psi(v)=Q^\top v.
\]

At fixed \(Q\), the chart change has determinant one. It preserves the Euclidean radius and sends the original sphere into itself, so the spherical angular action needs no new support guard. For a character action, an arbitrary orientation can put the rotated product of two unit disks outside the original unit cube. In that case the old signature need not be recoverable. The measured witness moves an original coordinate from \(0.999999\) to \(1.01562\) with the unguarded rotated character. Its behavior therefore depends on the chart support.

One choice is the spherical taper

\[
g_s(v)=\operatorname{step}\!\left(\frac{1-\|v\|^2}{1-r_0^2}\right),\qquad
\operatorname{step}(t)=a^2(3-2a),\quad a=\min(1,\max(0,t)).
\]

This is a smooth taper in the \(C^1\) sense. It is constant one up to radius \(r_0\) and zero at and beyond radius one. The character preserves the two plane radii and thus the transported Euclidean radius and taper. When the added taper allows a move, both endpoints lie in the original inner cube. Hence the old contextual signature and scalar inverse remain valid.

### A larger invariant support

Let \(r_1,r_2\) be the two radii in the rotated plane coordinates and write \(Q_i^{(1)},Q_i^{(2)}\) for row \(i\) of \(Q\) restricted to the two planes. Over all phase pairs with these radii, the largest absolute original coordinate \(i\) is

\[
\sqrt{A_i}+\sqrt{B_i},\qquad
A_i=r_1^2\|Q_i^{(1)}\|^2,\quad B_i=r_2^2\|Q_i^{(2)}\|^2.
\]

The bound is attained by aligning the two independent plane directions with their projected row vectors. Thus the whole torus is inside the open unit cube exactly when, for all rows,

\[
M_i=1-A_i-B_i>0,\qquad D_i=M_i^2-4A_iB_i>0 .
\]

The sign restriction on \(M_i\) is needed before squaring the inequality. A guard for this open support is

\[
g_t=\prod_{i=1}^{4}\operatorname{step}(M_i/m)
                         \operatorname{step}(D_i/m^2),
\qquad m=1-r_0^2 .
\]

It uses the exact positivity condition for the safe orbit and avoids derivatives of square roots of vanishing projected energies. It and its first derivatives vanish on any boundary of the active set. Since both radii and the current frame stay fixed along the character orbit, the guard is recovered exactly in reverse. In polar coordinates its derivatives enter the radius-to-angle block. The diagonal phase determinants are those of the original character map evaluated with the new guard, giving the same exact logdet formula. At identity orientation, the region includes many states of total norm above one. The executable witness moves such a state by 0.02414 in maximum absolute coordinate while the spherical guard leaves it fixed.

### Radius-adaptive choice of frame

The angle-only frame can read \(s=\|v\|^2\) via a bounded learned change to both quaternion vectors proportional to \(s/(1+s)\). For this variable frame, \(\Psi(v)=Q(s)^\top v\) preserves \(s\), and its inverse is \(Q(s)v\). Its differential has the form

\[
D\Psi=Q(s)^\top\big[I+2Q(s)Q'(s)^\top v v^\top\big].
\]

Differentiating \(QQ^\top=I\) makes \(QQ'^\top\) skew-symmetric, so the matrix determinant lemma gives determinant one in the original Cartesian coordinates, including at the origin. Both quaternion normalizations have derivative norm at most one with respect to the unconstrained three-vector. With each radius slope bounded by one, \(\|Q'(s)\|\leq2\sqrt 3/(1+s)^2\). Therefore the forward and inverse radial frame changes have global derivative norm at most \(1+\sqrt3\). This is a bound for the chart conjugation only. The learned rotation, all guards and the conditioning parameters are re-evaluated in the inverse.

The full scalar transport can change the companion radius. That radius is admissible for the angle-only frame choice and would not by itself be sufficient to recover a frame chosen before the scalar transport. Likewise, the spherical action is orthogonally covariant, so replacing its angle-only frame rotates the effective spherical center. The trainable full chart and the learnable splitting into character planes provide additional ways to change the dynamics. The fixed-frame comparison needs to account for the guard whenever support changes.

## Independent numerical checks

CPU FP64 checks cover full ambient Jacobians of seven layer variants, both inverse loops, a frame parameter finite-difference probe, a frozen external matrix and the support witness. The largest full forward logdet error was \(1.50\times10^{-15}\). Both inverse loops had relative error at most \(8.33\times10^{-17}\), and the learned-frame parameter directional derivative agreed within \(2.80\times10^{-10}\). An isolated torus-gate transition had logdet error \(2.92\times10^{-16}\). The fixed external basis matched within \(1.12\times10^{-16}\), and the radius-adaptive chart determinant was one to rounding. These tests use no GPU. Independent timing and likelihood measurements are needed to quantify the cost and benefit of the added frame. Exact simultaneous initialization of all scalar and angular moves at identity gives zero initial frame gradient. The gradient becomes nonzero after other coefficients enable motion.

[Trainable frame implementation](../../src/candidates/learned_companion_frame.py) · [Executable checks](../../experiments/learned_companion_frame_checks.py) · [Raw FP64 evidence](../../experiments/results/learned_companion_frame_checks_v2.json)
