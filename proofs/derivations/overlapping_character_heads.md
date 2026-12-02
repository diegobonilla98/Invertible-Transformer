# Overlapping invertible character heads

## Exact joint angular action

Fix \(m\) positive complex-plane radii and an integer matrix \(K\in\mathbb Z^{H\times m}\) with full row rank, no zero column and bounded entries. Each row is a circle character \(q_h=\prod_i u_i^{K_{hi}}\), \(u_i=z_i/r_i\). All heads may use the same Cartesian planes. Let \(R=\operatorname{diag}(r_i)\) and define

\[
W=KR^{-1},\qquad S=WW^\top,\qquad
B=R^{-2}K^\top S^{-1},\qquad KB=I_H .
\]

The split \(B\) minimizes physical Euclidean displacement of the angles for a prescribed character displacement. Assume each complex amplitude \(A_h\) is a function of recoverable radii and \(|A_h|\le\rho<1\). With the right-half-plane argument, use

\[
\Delta_h=-2\arg(1+\overline A_h q_h),\qquad z'_i=z_i\exp\!\big(i(B\Delta)_i\big).
\]

The output characters are \(q'_h=q_h e^{i\Delta_h}=M_{A_h}(q_h)\) because \(KB=I_H\). Negate every \(A_h\) to invert all heads at once. The same branch reverses each \(\Delta_h\) exactly by the identity for the inverse Möbius denominator in the [single-character construction](phase_graph_depth.md#balanced-hyperedges-realize-the-high-order-target). This does not require the integer character cover to be one-to-one. At fixed radii the angular differential is \(I_m+B D K\), with \(D=\operatorname{diag}(\partial_{\arg q_h}\Delta_h)\). Sylvester's determinant identity yields

\[
\det (I_m+B D K)=\det(I_H+D)=
\prod_h\frac{1-|A_h|^2}{|1+\overline A_h q_h|^2}.
\]

Radial derivatives remain off diagonal, and the polar volume factors cancel. For Haar phase base the output fibre density is the product of wrapped Cauchy factors in the characters \(q'_h\). Full row rank of \(K\) ensures the characters have joint Haar law under the base. Indeed the Fourier moment at nonzero \(n\in\mathbb Z^H\) is the Haar moment at the nonzero full phase frequency \(K^\top n\). Distinct head controls affect disjoint quotient coordinates while jointly changing the same physical planes.

## Size-uniform conditioning at fixed head count

Adaptive allocation alone does not bound the angular operator. With \(K=\begin{pmatrix}1&1\\1&-1\end{pmatrix}\), unequal head slopes and disparate radii give a physical off-diagonal entry proportional to \(r_2/r_1\) even though each head slope is bounded. Define a conditioning factor and radial guard

\[
\chi=\frac{H}{\sqrt{\operatorname{tr}S\operatorname{tr}S^{-1}}},\qquad
G=\left(1+\eta\left[\frac1m\sum_i r_i^{-1}+\frac1m\sum_i r_i^2\right]\right)^{-1},
\qquad A=\rho G\chi C .
\]

Here \(\eta>0\), \(\max_h|C_h|\le1\), and the row stack of controls \(C\) has ambient derivative norm at most a fixed \(L_C\). The trace inequality gives \(\chi\le1\). The nonzero singular values of \(W\) imply

\[
\chi\,\frac{\sigma_{\max}(W)}{\sigma_{\min}(W)}\le H,\qquad
\frac{\chi}{\sigma_{\min}(W)}
\le\frac{H}{\sqrt{\operatorname{tr}S}}\le\frac H{\sqrt{\sum_i r_i^{-2}}}.
\]

The last step uses the nonzero integer columns. The angle variation of the characters has norm \(\sigma_{\max}(W)\), and \(\|RB\|=1/\sigma_{\min}(W)\). Each branch argument has derivative norm at most \(2/(1-\rho)\) as a function of its denominator offset. These imply a uniform bound \(2\rho HG/(1-\rho)\) for the phase-direction correction arising from variations of \(q\).

For the radius variation of \(B\), direct differentiation gives

\[
R(dB)\Delta=-2(I-R B K R^{-1})\,\operatorname{diag}(dr/r)\,RB\Delta .
\]

The operator in parentheses is an orthogonal projector. Its contribution is bounded by \(2\|B\Delta\|_\infty\|dr\|\). There is a bound \(\|B\Delta\|_\infty\le c_{H,K}\|\Delta\|_\infty\) whose constant depends on head count and the maximum integer entry, independent of \(m\) and radii. To see it, expand the Gram determinant by Cauchy–Binet,

\[
\det S=\sum_{J:|J|=H}\det(K_J)^2\prod_{i\in J}r_i^{-2}.
\]

Differentiate the logarithm with respect to each entry of \(K\). The left derivative is \(2B_{ih}\) for \(K_{hi}\), and the right is twice the weighted sum of \((K_J^{-1})_{ih}\) over invertible submatrices containing column \(i\), with convex weights given by their determinant-squared terms. Thus \(B\) is a convex combination of embedded submatrix inverses. Cofactors have a bound at fixed \(H\) and entry bound, while nonzero integer determinants have magnitude at least one.

The trace derivatives give \(\|\nabla_r\chi\|\le 2\chi\max_i r_i^{-1}\). In detail, \(-\tfrac12\partial_{r_i}\log\operatorname{tr}S\) has the form \(p_i/r_i\), with nonnegative \(p_i=r_i^{-2}\|K_{:i}\|^2/\operatorname{tr}S\) summing to one. Likewise \(\tfrac12\partial_{r_i}\log\operatorname{tr}S^{-1}\) equals \(p'_i/r_i\) with \(p'_i=r_i^{-2}\|S^{-1}K_{:i}\|^2/\operatorname{tr}S^{-1}\) summing to one. Divided by \(\sigma_{\min}(W)\), the derivative bound on \(\chi\) is at most \(2H\). Put \(T=\sum_i r_i^{-2}\), \(S_-=m^{-1}\sum_i r_i^{-1}\), \(S_+=m^{-1}\sum_i r_i^2\). The remaining terms obey the single-character bounds

\[
\frac{\|\nabla G\|}{\sqrt T}\le\eta G^2(S_-+2S_+/m),\qquad
\frac{G}{\sqrt T}\le\frac{1}{2\sqrt{\eta m}}.
\]

Combining these estimates gives

\[
\frac{\|D A\|}{\sigma_{\min}(W)}
\le \rho H\left[
\sqrt H\bigl(2G+\eta G^2(S_-+2S_+/m)\bigr)+L_C G/\sqrt T
\right].
\]

This bounds the remaining phase correction through the radius-dependent amplitudes. Both directions therefore have finite Euclidean Lipschitz bounds depending on \(H,\rho,\eta,L_C\), and the maximum entry of \(K\). All correction derivative bounds tend to zero when any supported radius \(r_s\) tends to zero. The displacement is at most \(2\rho H\sqrt H\,G/[(1-\rho)\sqrt T]=O(r_s^2)\) for fixed \(m\) because \(G\le m r_s/\eta\) and \(1/\sqrt T\le r_s\). Extending a singular hyperedge by identity yields \(C^1\) maps in both directions. The normal controller uses smooth normalized Cartesian energies, so its gradient extends when an outside-group radius vanishes. Bounds apply to a layer. Repeated composition can increase distortion.

## Hadamard specialization without a dense solve

Take \(H\) a power of two, let \(U\) be the symmetric Sylvester–Hadamard matrix of width \(H\), group the planes as \(g(i)=i\bmod H\), and set \(K_{hi}=U_{h,g(i)}s_i\) for chosen signs \(s_i\in\{-1,1\}\). Define subgroup masses and products

\[
T_g=\sum_{i:g(i)=g} r_i^{-2},\qquad
v_g=\prod_{i:g(i)=g}u_i^{s_i},\qquad S=U\operatorname{diag}(T_g)U^\top .
\]

The actual character phasors satisfy \(q_h=\prod_g v_g^{U_{hg}}\). A multiplicative butterfly with each pair \((v,w)\mapsto(vw,v\overline w)\) computes these in \(O(H\log H)\) work. After applying the head Möbius phase shifts, the subgroup shifts are \(U^\top\Delta/H\). Within subgroup \(g\), split that shift by \(s_i r_i^{-2}/T_g\). This is exactly the weighted right inverse \(B\). The trace factor reduces to

\[
\chi=\frac{H}{\sqrt{(\sum_g T_g)(\sum_g T_g^{-1})}}.
\]

No dense solve is needed. The implemented log-sum-exp uses centered logarithmic subgroup masses, each computed from ratios of a common small positive coordinate scale to its plane radius. Head mixing uses the additive Walsh transform. Each Cartesian plane contributes to every character, so the two- and four-head prototypes are jointly overlapping. Total geometry work is \(O(m+H\log H)\) with \(O(\log m+\log H)\) reduction depth, separate from the bounded radius-only controller. All arrays admit batch processing. When plane counts are not divisible by \(H\), padding contributes no statistics or phase displacement. The prototype supports an even feature dimension and at least \(H\) planes per hyperedge. Fixed \(H\) controls head count and keeps the prototype attention work independent of sequence length.

For independent identically distributed Rayleigh radii of scale \(\sigma\), the guard \(G\) converges to the positive limit in the single-character proof. The subgroup masses \(T_g\) also become balanced in relative terms at fixed \(H\), despite their infinite expectation. Let \(Y=R^{-2}\) for a Rayleigh radius \(R\). Then \(P(Y>t)=1-\exp[-1/(2\sigma^2 t)]\) and is asymptotic to \(\lambda/t\) with \(\lambda=1/(2\sigma^2)\). For \(n\) draws, the mean of \(Y\wedge n\) is asymptotic to \(\lambda\log n\), and its variance is \(O(n)\). Therefore the truncated sum, divided by \(n\log n\), converges in probability to \(\lambda\). The probability of a draw above \(n\log n\) is \(O(1/\log n)\). The expectation of the sum of residual terms truncated between \(n\) and \(n\log n\) is \(O(n\log\log n)\), negligible at this scale. This proves \(T_g/(m\log m)\to\lambda/H\) in probability since \(g\) contains \(m/H+O(1)\) independent planes. In particular \(\chi\to1\) in probability. For dependent or highly imbalanced radii, actual subgroup masses can be unbalanced and \(\chi\) can be small.

## Population comparison with fewer characters or small matching scopes

Fix radii and a target density \(P\) that multiplies the \(H\) wrapped factors in the head characters. A model density whose log depends only on characters in \(J\subseteq\{1,\ldots,H\}\) sees the same conditional likelihood under \(P\) as under the target \(P_J\) that keeps only factors in \(J\). This follows by independence of the characters under Haar. Thus

\[
D(P\|Q)=\sum_{h\notin J}-\log(1-|A_h|^2)+D(P_J\|Q).
\]

In particular, changing the depth of a fixed-character model does not remove a missed-character penalty when its log density still factors through that same character. Layers that switch between different characters fall outside this control.

The target factors overlap in physical coordinates. Their Fourier frequencies are \(K^\top n\) for \(n\in\mathbb Z^H\), from the absolutely convergent Fourier series of the wrapped densities. A marginal whose coordinates contain no support of any nonzero \(K^\top n\) is Haar. For the repeated-column Hadamard matrix each such frequency is supported on a union of whole subgroups, since \((K^\top n)_i=s_i(U^\top n)_{g(i)}\). A frequency supported on just one subgroup is obtained from the corresponding integer column of \(U\), since \(U^\top U=H I\). Hence every marginal omitting at least one plane from every subgroup is Haar. If all model logdet supports omit at least one plane from every subgroup, the local phase likelihood receives no signal from this entire overlapping spectrum:

\[
D(P\|Q)=\sum_h-\log(1-|A_h|^2)+D(\mathrm{Haar}\|Q).
\]

This includes matching stacks whose largest pulled-back logdet factor has fewer coordinates than the smallest subgroup. For example, \(2^L<\min_g |\{i:g(i)=g\}|\) suffices. Actual suffix support checks can give a stronger obstruction. The subgroup condition is specific to these overlapping characters; merely checking whether each individual head's full row can appear would miss frequencies formed by cancellations between heads.

Classical ingredients include circular Möbius maps, the Walsh butterfly, and a determinant-weighted identity for pseudoinverses. The construction investigated here is the radius-weighted angular lift with shared physical support, independent quotient actions, and a trace guard allowing ambient conditioning at growing hyperedge size. The prototype has a fixed discrete character geometry. It gives no claim about learned routing, a uniform condition bound as \(H\) grows, or per-plane likelihood competitiveness. [Implementation](../../src/candidates/adaptive_hadamard_hyperedge.py) · [Independent audit](../../experiments/adaptive_hadamard_hyperedge_checks.py) · [Raw JSON](../../experiments/results/adaptive_hadamard_hyperedge_checks.json) · [Diffeomorphisms on the circle](https://proceedings.mlr.press/v119/rezende20a.html) · [Volume sampling and pseudoinverses](https://jmlr.org/papers/volume19/17-781/17-781.pdf) · [Walsh butterfly](https://openaccess.thecvf.com/content/CVPR2021W/BiVision/papers/Pan_Fast_Walsh-Hadamard_Transform_and_Smooth-Thresholding_Based_Binary_Layers_in_Deep_CVPRW_2021_paper.pdf)
