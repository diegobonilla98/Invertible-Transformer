# Global Euclidean conditioning of guarded pair-polar transport

The pair-polar layer and its inverse are globally Lipschitz in the Cartesian Frobenius norm. The bound below is independent of sequence length and tends to one as the maximum spline slope deviation tends to zero. It applies to the actual derivative-table implementation and to its joint banded extension. For the image study's wide guard box, the explicit worst-case constant admits very little motion under a tight log-distortion budget.

## Statement

Use inner radii \(A=(A_a,A_b,A_c)\) and outer radii \(B=(B_a,B_b,B_c)\), with \(0<A_j<B_j<\infty\), and use the smoothstep guard of the implementation. A band has at least two features. The pairing and optional positional inputs are fixed for a given sequence length. Write \(q\ge3\) for the number of bins, \(\mu\in(0,1)\) for \(\texttt{max_deviation}\), and \(L_{\rm tab}\) for a uniform derivative bound of the conditioner from all tapered signatures to all table logits, including their grouping into bands. Every array uses the Euclidean or Frobenius norm, and every derivative norm is induced by these norms. Define

\[
\begin{aligned}
R_*&=\sqrt{e^{2B_a}+e^{2B_b}},&
K&=\cosh(B_c)\sqrt{e^{2B_a}+e^{2B_b}},\\
g_*&=\frac32\Big(\sum_j(B_j-A_j)^{-2}\Big)^{1/2},&
L_S&=K\sqrt{1+3g_*^2},\\
a_*&=\|A\|_2,&
\kappa_q&=\frac{\sqrt{q-1}}q,\\
C&=2R_*\left[K\left(1+a_*(g_*+5)\right)
+\frac{\|A\|_\infty\kappa_q}{2}L_{\rm tab}L_S\right].
\end{aligned}
\]

For the forward map \(F\) and its explicit inverse,

\[
\sup_X\|DF(X)-I\|\le \mu C,\qquad
\sup_Y\|DF^{-1}(Y)-I\|\le \frac{\mu C}{1-\mu}.
\]

Hence \(F\) and \(F^{-1}\) both have global Lipschitz constant at most \(1+\mu C/(1-\mu)\). Every Jacobian condition number of \(F\) is at most \((1+\mu C)(1+\mu C/(1-\mu))\). To impose bilateral log-Lipschitz budget \(b\), it suffices to set

\[
\mu\le\frac{e^b-1}{C+e^b-1}.
\]

The budgets sum across layers including any separately bounded feature shells. At fixed radii, heads, widths and band count, the implemented factored attention has \(L_{\rm tab}\) independent of the number of token pairs. The theorem concerns the underlying real-arithmetic map. [Pair transport](pair_polar_transport.md) · [Single-band implementation](../../src/candidates/pair_polar_transport.py) · [Joint banded implementation](../../src/candidates/banded_pair_polar_transport.py)

## Compact chart and singular branch

For a regular pair \(X=(x_1^\top,x_2^\top)^\top=R(t)U\), let \(r=e^a\), \(s=e^b\), \(u=x_1/r\), \(v=x_2/s\), \(\rho=u^\top v=\tanh c\), and \(\sigma=\operatorname{sech}c\). The three coordinate gradients are mutually orthogonal in the ambient two-row space. The gradients of \(a,b\) have norms \(1/r,1/s\). The \(c\) gradient consists of \((v-\rho u)/(r\sigma^2)\) and \((u-\rho v)/(s\sigma^2)\). It follows that

\[
\|Dt\|=\sigma^{-1}\sqrt{r^{-2}+s^{-2}}\le K
\]

on the outer box. Also \(\|DU\|\le 1/\sigma_{\min}(X)\le \|Dt\|\). To see the first inequality directly, write a variation \(H=R' U+RW\) with \(R'\) symmetric and \(W=DU[H]\). Put \(P=U^\top U\) and \(\Omega=WU^\top\), which is skew. The perpendicular part satisfies \(W(I-P)=R^{-1}H(I-P)\); the parallel part is determined by the Sylvester equation

\[
R\Omega+\Omega R=HU^\top-UH^\top.
\]

In the eigenbasis of \(R\), the Sylvester denominators are at least \(2\sigma_{\min}(X)\). The right side has norm at most \(2\|HU^\top\|\). Combine the two orthogonal parts to give \(\|W\|\le\|H\|/\sigma_{\min}(X)\). For the second inequality use \(\sigma_{\min}(X)\sigma_{\max}(X)=rs\sigma\) and \(\sigma_{\max}(X)\le\sqrt{r^2+s^2}\). The Sylvester calculation is the row form of the standard polar differential. [Gawlik and Leok, 2017](https://arxiv.org/abs/1608.04491)

The tapered signature is \(S=(\gamma U,\gamma)\), where \(\gamma=\prod_j\chi_j(t_j)\). Smoothstep gives \(|\chi_j'|\le3/(2(B_j-A_j))\) and \(\|D_t\gamma\|\le g_*\). Since \(\|U\|_F^2=2\) and \(\langle U,DU[H]\rangle_F=0\), its squared differential norm on a perturbation is \(\gamma^2\|DU[H]\|^2+3|D\gamma[H]|^2\). This gives \(L_S\). Direct sums over pairs and bands have the same norm bound. Flattening the signatures of the bands per token pair is an orthogonal rearrangement.

Support closure in \(X\) is compact since \(t\) ranges over a closed bounded box and the row Stiefel manifold of \(U\) is compact. It is at distance at least \(1/K\) from rank loss, by the singular-value bound and the characterization of the Frobenius distance to rank deficiency. Thus a rank-deficient pair has an open neighborhood with zero signature and exactly identity output at that pair, for all states of the other pairs. Derivatives of its signature and output correction there are zero. No singular frame appears. At the outer guard boundary the pair stays full rank, \(\gamma\) and \(D\gamma\) vanish, and the same zero derivatives extend across the branch. The code's preliminary row-peak gate has no additional boundary inside the mathematical support: \(r>e^{-B_a}\) implies \(\max_k|x_{1k}|\ge r/\sqrt D>e^{-B_a}/\sqrt D\), and \(r<e^{B_a}\) implies \(\max_k|x_{1k}|<e^{B_a}\). The second row obeys the corresponding inequalities. Positional inputs have zero state derivative. The absence of paired tokens gives the identity exactly.

## Derivatives of the reconstruction

The Cholesky factor of \(G(t)\) is

\[
L(t)=\begin{pmatrix}r&0\\s\rho&s\sigma\end{pmatrix}.
\]

Let \(f=(r+s\sigma,s\rho)\) and let \(O\) be the planar rotation of angle \(\vartheta=\arg f\) with positive first cosine. Then \(L O^\top\) is symmetric with positive leading principal minor and positive determinant, so \(R(t)=LO^\top\). Put \(R_0=\sqrt{r^2+s^2}\). The vector \((\rho,\sigma)\) has norm one and its first and second derivatives in \(c\) have norm \(\sigma\). Its first derivative is perpendicular to it. This gives

\[
\|L\|_F=R_0,\qquad \|DL\|\le R_0,\qquad \|D^2L\|\le2R_0.
\]

For the last inequality, the first row contributes \(r\eta_a\zeta_a\) on directions \(\eta,\zeta\). The norm of the second-row contribution is at most \(2s\|\eta_{bc}\|\|\zeta_{bc}\|\), by expanding its \(bb,bc,cb,cc\) terms. The two rows therefore obey the claimed bound. For \(f\), the \(b,c\) derivative columns are orthogonal with norms \(s,s\sigma\), and the \(a\) column has norm \(r\); hence \(\|Df\|\le R_0\). The directional second derivative has norm at most \(r|\eta_a\zeta_a|+2s\|\eta_{bc}\|\|\zeta_{bc}\|\le2R_0\|\eta\|\|\zeta\|\). The gradient and Hessian of the planar argument at \(f\) have norms \(1/\|f\|\) and \(1/\|f\|^2\), respectively. Since \(\|f\|\ge R_0\), the chain rule gives \(\|D\vartheta\|\le1\) and \(\|D^2\vartheta\|\le3\). A rotation and its first two angle derivatives each have matrix operator norm one. The product rule for \(L O^\top\) now gives

\[
\|DR\|\le 2R_*,\qquad \|D^2R\|\le 8R_*
\]

throughout the outer box. These bounds avoid a factor from inverse Gram eigenvalues in the reconstruction derivatives.

## Scalar tables, recoverability and the full derivative

For one coordinate \(t_j\), let \(z=t_j/A_j\). On \([-1,1]\) the normalized map adds the integral from \(-1\) of the piecewise-linear interpolation of the interior nodal values \((\mu/2)\gamma\,\Pi\tanh h_j\), where \(h_j\in\mathbb R^{q-1}\) are its logits and \(\Pi\) subtracts their response mean. Endpoint values are zero. All interior hats have integral \(2/q\). The interpolation therefore has zero total integral, has sup norm at most \(\mu\gamma\), and vanishes at both endpoints. The scalar map is jointly \(C^1\) in its state and controls, is the identity outside the inner interval, and maps the inner interval onto itself. Its slope lies in \([1-\mu,1+\mu]\). This verifies guard recoverability for the actual quadratic table, in addition to the compact bump model of the original proof. Recovering the frame and the guard thus gives the same table in both directions. [Integrated table implementation](../../src/candidates/grouped_quadratic_fibre.py)

Write \(d_j(t_j;\gamma,h_j)\) for the forward displacement in the original \(t_j\) units. Then

\[
|d_j|\le\mu A_j,\qquad
|\partial_{t_j} d_j|\le\mu,\qquad
|\partial_\gamma d_j|\le\mu A_j,\qquad
\|\partial_{h_j}d_j\|\le\frac{\mu A_j\kappa_q}{2}.
\]

The displacement estimate uses either endpoint for the integral, so its path length in normalized coordinates is at most one. For the table estimate, the vector \(\beta(z)\) of interior hat integrals up to \(z\) has every entry in \([0,2/q]\). The sum of squared deviations from its mean is at most \((q-1)/q^2\), by the variance bound for entries in an interval. Therefore \(\|\Pi\beta(z)\|\le\kappa_q\). The diagonal derivative of \(\tanh h_j\) has norm at most one. On exterior coordinates all displacement derivatives vanish.

After taking direct sums of these estimates, the full derivative of the simultaneous forward chart displacement satisfies

\[
\|Dd^+\|\le\mu\left[K(1+a_*g_*)+
+\frac{\|A\|_\infty\kappa_q}{2}L_{\rm tab}L_S\right].
\]

The inverse displacement equals the negative forward displacement at the reconstructed coordinate and therefore has the same magnitude bound. Differentiating the scalar equation \(t_{\rm out}=t_{\rm in}+d(t_{\rm in};\gamma,h)\) in original chart units gives the derivative of the inverse displacement. Each of the same three residual derivative terms is divided by \(1+\partial_t d\) evaluated at the reconstructed coordinate. Its full derivative bound is the forward bound divided by \(1-\mu\), because the guard and table are recomputed from the inverse input. This calculation uses the exact inverse and imposes no smallness condition on the complete Cartesian derivative. For the original compact bump \(d_j=\gamma v_j(S)\psi_j(t_j)\), the identical argument uses \(\max_j(2v_j/A_j)\) for the scalar slope deviation, \((\sum_jv_j^2)^{1/2}\) for displacement and guard derivative bounds, and a Lipschitz bound for \(S\mapsto (v_{ij})\) for the table derivative term.

In either direction the Cartesian correction for a supported pair is \([R(t+d)-R(t)]U\). Both endpoints \(t,t+d\) lie in the same outer box by scalar guard invariance. The segment between them lies there by convexity. The three derivative terms of this correction are

\[
\big(DR(t+d)-DR(t)\big)[Dt]\,U,\qquad
DR(t+d)[Dd]\,U,\qquad
\big(R(t+d)-R(t)\big)DU.
\]

The first and third cost at most \((8R_*+2R_*)\mu a_*K\) together, by the per-pair displacement bound and the direct-sum norm. The middle term costs at most \(2R_*\|Dd\|\). This proves the claimed differential bound in both directions. Straight-line integration in the full Cartesian space gives the global Lipschitz bounds, including across guard boundaries. With \(m\) bands and \(P\) pairs, the whole tensor displacement is at most \(2R_*\mu a_*\sqrt{mP}\), even though the derivative bound has no \(P\) dependence.

## Conditioner and verified scope

Let \(W_p,W_o\) be the effective matrices after the tanh entry bound and input-width normalization in the implementation. For \(H\) heads of width \(w\), the normalized positive kernel gives row-stochastic weights with every element at most \(3/P\). The three derivative contributions through raw query, key and value have Frobenius operator norms bounded by \(c_0,\sqrt3\,c_0,\sqrt3\), respectively, with \(c_0=\frac53(4-2\sqrt3)\). The proof uses the bounded log-score derivatives and the weighted variance of the values. Mean-query averaging followed by broadcasting is an orthogonal projection over positions and has norm one. Combining the terms before the two learned matrices gives

\[
L_{\rm tab}\le \sqrt{3+4c_0^2}\ \|W_p\|_2\|W_o\|_2
\le \sqrt{3+4c_0^2}\,\sqrt{3Hw}\,\sqrt{3m(q-1)} .
\]

The last step uses the Frobenius bounds on the effective matrices. The same calculation covers all bands jointly because a pair's band signatures are concatenated before the projection. A controller whose values are bounded can still oscillate faster with increasing length. A length-uniform conclusion requires the uniform derivative bound used here. [Positive-kernel derivative proof](budgeted_fit.md#theorem-d2-an-explicit-bound-for-paired-kernel-attention)

The chart- and attention-based determinant proof remains valid with banding. Within each coordinate, activity refers to membership of its inner interval, so varying an active coordinate has zero derivative on every band's recoverable signature. At a boundary its own scalar displacement and slope correction vanish. All band frames and all inactive chart coordinates have identity outputs in these coordinates, so derivatives through guards and the joint controller appear off the determinant's diagonal blocks. Rank-deficient bands contribute an ambient identity block and constant state signature in a neighborhood, leaving the determinant argument intact for the other bands. There is no need to evaluate a volume form on a singular frame.

## Size of the budget and an actual conditioning witness

Using bounds uniform across parameters, the default single-band parameters with \(H=2,w=8,q=4\), \(A=(0.65,0.65,0.60)\), \(B=(1.50,1.50,1.50)\) give \(C=9{,}130\) to the nearest unit. The wide image-study parameters with \(H=2,w=10,q=6\), \(A=(1.55,1.55,1.05)\), \(B=(2.60,2.60,2.35)\) give \(C=415{,}529\). Certifying \(b=0.1\) permits \(\mu\) of about \(1.15\times10^{-5}\) and \(2.53\times10^{-7}\), respectively. These are sufficient caps from a conservative proof. The wide-box estimate even with \(L_{\rm tab}=0\) remains \(72{,}147\). Consequently this certificate alone is too restrictive for a useful tight training budget with the wide guards and test settings. [Image-study radii](../../research/pair_polar_image_protocol.md)

For a learned-only refinement, let \(\nu\le\mu\) bound the scalar slope deviation with guard set to one on the actual table-logit range. Each projected value context lies in \([-1,1]^{Hw}\), so logit \(j\) in any table lies in \([\mathrm{base}_j-\|(W_o)_{j:}\|_1,\mathrm{base}_j+\|(W_o)_{j:}\|_1]\). Apply \(\tanh\) and bound each centered response using the worst opposing endpoints of the other logits in the same table. This gives a valid \(\nu\) after multiplication by \(\mu/2\) and maximization over the tables. One can then use \(\nu\) in place of \(\mu\) in the geometric, scalar-input and guard terms and in the inverse denominator. The table derivative term retains \(\mu\) and uses the actual effective matrix norms. In particular zero readout with constant base responses within each table gives the identity bound exactly. This refinement has no quantitative training result here.

Some radius dependence is intrinsic when the conditioner can use the polar frame. Consider one pair in \(D\ge3\), \(q=4\), one scalar attention head, \(c=0\), and \(X=(r e_1,s e_2)\) with \(a=\log r=A_a/2\) and \(b=\log s=-A_b\). All guard derivatives vanish. Set every base-table value to zero and choose the only value projection to read \(U_{2,3}\) with effective coefficient \(\eta\). The scalar attention over one pair returns this projected value after tanh. Let the only nonzero readout coefficient be \(\xi\) into the \(a\)-table's last interior logit. All logits are zero at the reference pair. At normalized \(a/A_a=1/2\) the three interior hat integrals are \((1/2,1/2,1/4)\), so the centered last coefficient is \(-1/6\). The state derivative in row two along \(e_3\) leaves the Gram unchanged and changes \(U_{2,3}\) at rate \(1/s\). The Jacobian at the reference state is a shear from this entry into row one's first entry with off-diagonal coefficient

\[
\lambda=-\frac{\mu A_a\eta\xi}{12}\frac r s.
\]

The linear map at that point has condition number \(\exp(2\operatorname{arsinh}(|\lambda|/2))\), since the correction is a rank-one shear between orthogonal entries. This establishes growth with admitted scale imbalance for bounded nonzero projection coefficients. A radius-independent budget based on scalar slopes alone therefore cannot cover this family as the guard radii vary.

A CPU FP64 spot check used fixed effective coefficients \(\eta=0.1,\xi=0.2\), \(A_a=1\), \(\mu=0.8\), and varied \(b\) over \(-1,-3,-5\). Full automatic differentiation gave off-diagonal magnitudes \(0.00597559,0.04415394,0.32625591\), matching the formula within \(10^{-12}\). A separate CPU check of 18 full Jacobians in both directions used lengths 2, 5 and 8, \(\mu\) of \(10^{-4},0.03,0.8\), selected rank-deficient and oversized pairs, and random finite weights. All checked Jacobians satisfied the bounds. Their observed maximum departures from identity at the three settings were \(2.45\times10^{-5}\), \(0.00636\) and \(0.374\) rounded upward. The checks test selected fixtures. The uniform result follows from the proof.
