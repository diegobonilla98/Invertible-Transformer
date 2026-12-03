# Exact Haar mean/detail flow with signed fine-to-coarse feedback

The two-level block can change the global sum while preserving equality inside each finest pair. Optional feedback makes the transformed coarse means depend on fine details and breaks a coarse coherence invariant of the no-feedback version. Both versions use the same trainable parameters.

## Forward, inverse and log determinant

Let \(N\ge1\), \(m=\lfloor N/2\rfloor\), and use the even–odd Haar analysis \(H\) on the first \(2m\) physical vectors in \(\mathbb R^2\):
\[
u_j=(x_{2j}+x_{2j+1})/\sqrt2,\qquad v_j=(x_{2j}-x_{2j+1})/\sqrt2.
\]
Any raw singleton is a separate unchanged coordinate. \(H\) is orthogonal, including that coordinate. The fine [mean/detail layer](coherent_mean_detail.md) uses \(\beta=0\) aligned with this exact pair layout, so in the \(H\) chart it is \(A(u,v)=(u,G_u(v))\). Each \(G_u\) uses the attention-produced controls read off the same fine means, and fixes a zero detail. Let \(P\) be the [windowed mean-phase layer](coherent_phase_window.md) applied to the sequence of means. Without feedback the map in the Haar chart is \((u,v)\mapsto(P(u),G_u(v))\). For \(m<2\) take \(P\) to be the identity.

For the feedback extension, use the transformed fine details \(w=G_u(v)\), a fixed unit physical axis \(b\in\mathbb R^2\), a finite strength \(\kappa\), and define
\[
\begin{aligned}
f_j(w)&=\left\langle b,\frac{w_j}{\sqrt{1+\|w_j\|^2}}\right\rangle,\qquad
d(r)=(1+r^2)^{-1/2},\\
S_w(u)_j&=\exp\!\bigl(i\kappa f_j(w)d(\|u_j\|)\bigr)u_j,\qquad
P_w=S_w^{-1}P S_w.
\end{aligned}
\]
The overall Haar-chart map is \((u,v)\mapsto(P_w(u),w)\). Its inverse observes \(w\) directly, applies \(P_w^{-1}=S_w^{-1}P^{-1}S_w\) to recover \(u\), then applies \(G_u^{-1}\) to recover \(v\). The coarse stage leaves all fine details unchanged, but their values were changed during the fine stage. Both stages and their inverses reconstruct their controls from the available state. The map uses no cached values and does not change dimensionality.

At fixed \(w\), each shear is a translation in the mean's phase, conditional on its unchanged radius. It has determinant one in Cartesian area, likewise for the inverse. The source formula is smooth at mean zero and the determinant extends there. The combined map \((u,w)\mapsto(S_w(u),w)\) still has determinant one, since the cross derivatives through the fine details lie in a strict block triangle. Thus
\[
\log|\det DF|=\log|\det D_vG_u(v)|
+\log|\det DP(S_w(u))|.
\]
The coarse term is evaluated at the sheared input, so it may differ numerically from the no-feedback log determinant. The reverse sums the native inverse terms at the corresponding reverse stage inputs. Both directions use linear work and storage in \(N\) at fixed attention widths and head counts, with two ordered contextual stages and one sum reduction. This is a fixed two-scale depth with respect to sequence positions, including for the inverse.

Write \(Q(u,w)=S_w^{-1}P(S_w(u))\) and denote its partial Jacobian blocks by \(Q_u,Q_w\). Write \(G_u,G_v\) for the corresponding partial derivatives of \(G(u,v)\). The full Haar-chart derivative is
\[
\begin{pmatrix}
Q_u+Q_wG_u & Q_wG_v\\
G_u & G_v
\end{pmatrix}
=
\begin{pmatrix}Q_u&Q_w\\0&I\end{pmatrix}
\begin{pmatrix}I&0\\G_u&G_v\end{pmatrix}.
\]
Since \(G_v\) is invertible, the upward block is nonzero exactly when this conditional coarse map has nonzero fine-detail sensitivity. Without feedback it vanishes identically.

## Exact separation of coarse coherence

Use two means \(u_0=u_1=r>0\) on the real axis, with \(r^2\) inside the coarse mean-spline support. Set the fine stage to identity. Choose a coarse mean spline that has scale \(s\ne1\) at this radius, with constant learned gain and zero coarse detail update and phase strength. With fine details \(w_0=\lambda b\), \(w_1=-\lambda b\), the feedback shear gives the two means opposite angles
\[
\theta=\kappa \lambda (1+\lambda^2)^{-1/2}d(r).
\]
In the coarse layer's inner Haar chart these have a real common mean and an imaginary difference. Multiplying only the common mean by \(s(\theta)\) gives individual phases \(\pm\arctan(\tan\theta/s(\theta))\) and equal radii \(R(\theta)=r\sqrt{s(\theta)^2\cos^2\theta+\sin^2\theta}\). After the inverse shear the first phase is
\[
\arctan(\tan\theta/s(\theta))-\theta\, d(R(\theta))/d(r).
\]
Here \(s(0)=s\) and \(R(0)=sr\). The derivative in \(\lambda\) at zero is
\[
\kappa\bigl[d(r)/s-d(sr)\bigr]\ne0
\]
for any \(\kappa\ne0\) and \(s\ne1\), since equality would imply \(1+s^2r^2=s^2(1+r^2)\). The second phase has opposite derivative. Thus even a purely radial coarse mean action can break equality of coarsened means with signed feedback. For the no-feedback arm, equality of a matched pair of means is preserved in both directions. The no-feedback arm cannot reproduce this conditional map at the same Haar layout because it has no upward block at any parameters.

## Conditioning, ragged layouts and approximation limits

For each feedback pair, the Cartesian derivative of the rotated mean consists of its fixed-angle rotation plus a rank-one term involving \(rD\theta\). The two terms \(r|d'(r)|\le1\) and \(rd(r)\le1\) bound the own-mean and fine-detail contributions respectively, since \(w/\sqrt{1+\|w\|^2}\) has derivative norm at most one. The extended map \((u,w)\mapsto(S_w(u),w)\) therefore has operator norm at most \(1+\sqrt2|\kappa|\), independently of the size and number of pairs. Negative-angle inversion has the same bound. The complete forward and inverse norm bounds multiply the existing constants for \(A^{\pm1}\), \(P^{\pm1}\) and the two shears. Repeated levels may accumulate distortion, and these exact bounds do not control floating-point cancellation of small details against large means.

Since \(G_u\) fixes zero in both directions, every equation \(x_{2j}=x_{2j+1}\) defines an invariant submanifold of the finest fixed pairing. A constant sequence can nevertheless move in its sum for \(N\ge4\): choose its nonzero magnitude inside the coarse mean window and use a positive same-sign mean-spline gain at every active coarse pair. Its finest details remain zero and its matched means increase without compensation. For \(N<4\) there is no coarse action and the whole sum is preserved.

For odd \(N\) the raw singleton is always copied. If \(m\) is odd, the coarse layer leaves one mean unchanged, at the index set by its shift. On this mean the forward and inverse feedback shears cancel, even when the detail is nonzero. Its original two physical vectors can still move in opposite directions through the fine update. Over the admissible parameter family, these are exactly the common fixed linear projections: a fine radial-only move with the coarse stage identity eliminates any preserved detail covectors, testing one fine detail at a time with all others zero. To eliminate coarse covectors, set every fine detail to zero so the shears disappear. Within each active coarse pair, a detail-only move at zero coarse pair mean eliminates that pair's detail covectors, and a mean-only move on its plateau at zero coarse detail eliminates its mean covectors. Consequently the dimension of the mandatory unchanged linear projection is \(2(N\bmod2)+2(m\bmod2)\). This statement concerns the family of parameter values, so individual degenerate choices can preserve more. A change of fixed layout between blocks may release the equality and singleton constraints.

The fine and coarse families are bounded-displacement operators with bounded changes in squared norm under the stated guards. The feedback shears preserve squared norm, so its conjugation preserves the coarse family's bound on squared-norm change. The full fixed-depth stack therefore has bounded density ratio to a spherical Gaussian base in either direction at a fixed dimension. This limits exact tail changes. Recursing on retained means with a terminal movable coarse stage produces a possible deeper hierarchy, with geometry shrinking by two at each stage. The series of per-level work is \(O(N)\) for fixed widths and the number of ordered levels is \(O(\log N)\); reductions may add to the span. Neither that recursive variant nor its likelihood is measured here.

## Independent checks and prior work

Small FP64 full-Jacobian tests use an independently constructed dense Haar matrix and a complex phase-shear reference around the same frozen two child modules. Both inverse compositions were tested for balanced and ragged lengths from one to eleven. Maximum state closure error was \(8.89\times10^{-16}\), independent state discrepancy \(4.45\times10^{-16}\), and ambient autodiff log-determinant error \(1.34\times10^{-15}\). In the explicit analytic separation the derivative \(-0.06317877\) matched autodiff within \(6\times10^{-17}\).

At fixed means, reversal of one remote fine detail changed the maximum recipient coarse mean component by \(0.01593\), versus \(6.94\times10^{-18}\) for the no-feedback control. The corresponding upward remote Jacobian block was \(0.01751\), versus exactly zero. In another intervention initially equal coarse means finished \(0.14955\) apart, and a constant input's global sum changed by \(0.73924\) while its paired physical details remained zero. At magnitude \(10^6\) in the two-band stress fixture, singular values ranged from \(0.5340\) to \(1.3860\), normalized closure error was \(5.31\times10^{-12}\), and log-determinant closure was \(5.08\times10^{-12}\). These are synthetic CPU tests. [Source](../../src/candidates/multiresolution_coherent.py) · [Audit](../../experiments/multiresolution_coherent_checks.py) · [Archived results](../../experiments/results/multiresolution_coherent_checks.json)

The repository's earlier [Haar residual calibration](haar_energy_calibration.md) conjugates a radial energy transform by the full packed Haar matrix. Lifting and learned nonlinear two-bank updates already provide invertible feedback between frequency bands. Wavelet Flow models a fine detail density conditional on coarser coefficients. The contribution here is the particular zero-volume signed phase conjugation and its scoped coherence, conditioning and upward-response results for these physical pairs. This is not a priority claim for general multiresolution lifting or evidence from the separate wind comparison. [Sweldens](https://epubs.siam.org/doi/abs/10.1137/S0036141095289051) · [Wavelet Flow](https://proceedings.neurips.cc/paper/2020/hash/4491777b1aa8b5b32c2e8666dbe1a495-Abstract.html) · [Nonlinear wavelet flow](https://arxiv.org/abs/2101.11306)
