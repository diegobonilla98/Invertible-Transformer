# Spline transport in a moving token direction

The moving-fibre spline extends the [rank-one Gram map](gram_adaptive.md) from a common gain to independent nonlinear changes in the feature coefficients along the same moving token direction. It changes the recoverable feature Gram and can change the feature row span at rank-deficient inputs. It uses one radial inverse and independent scalar spline inverses.

## Forward map and inverse

Let \(X=(z,w_1,\ldots,w_{D-1})\in\mathbb R^{N\times D}\) with a fixed first-feature probe \(z\). For \(z\ne0\), write \(l=\|z\|\), \(u=z/l\) and

\[
b_j=u^\top w_j,\qquad r_j=w_j-u b_j,\qquad q_j=\|r_j\|^2,\qquad
\lambda_j=\frac{l^2}{1+l^2+q_j}.
\]

For each feature choose a family \(g_{j,\lambda}\) of monotone rational-quadratic splines with endpoint slopes one and identity tails outside \([-B,B]\) for a fixed \(B>0\). Multiply their bounded width and height logits and interior logderivatives by \(\lambda\). This yields \(g_{j,0}=\mathrm{id}\), and every member is an orientation-preserving bijection of \(\mathbb R\). Both the fixed bin count and the scalar parameter bounds have strict positive lower margins on widths, heights, and derivatives.

Use the positive-ray warp

\[
f_a(l)=l\sqrt{\frac{1+a l^2}{1+l^2}},\qquad a\in[e^{-\tau},e^\tau]
\]

with a fixed \(\tau>0\). Then define

\[
F(X)=\left(u f_a(l),\ r_1+u g_{1,\lambda_1}(b_1),\ldots,
r_{D-1}+u g_{D-1,\lambda_{D-1}}(b_{D-1})\right).
\]

At \(z=0\) set \(F(X)=X\). If the output probe is nonzero, its direction gives \(u\). Its length \(l'\) determines \(l\) by the algebraic positive-ray inverse. Projection of the output companions onto \(u^\perp\) recovers the \(r_j\). Hence \(q_j,\lambda_j\) are recomputed and \(b_j=g^{-1}_{j,\lambda_j}(u^\top w_j')\). The spline inverse follows the positive branch in an explicit quadratic in its bin. An output with zero probe is its own preimage. This proves injectivity and surjectivity on all Cartesian matrices and needs no saved angles or projections.

The radial algebra can be written without ever forming an unbounded square. Define \(\gamma=a-1\), \(e=l^2/(1+l^2)\), \(r=1+\gamma e\). An output has \(e'=(l')^2/[1+(l')^2]\) and recovers

\[
d=r-1=\frac{2\gamma e'}{1+\sqrt{1+4\gamma e'(1-e')}}.
\]

The stable branch agrees with the nonnegative root for \(s=l^2\) of \(a s^2+(1-(l')^2)s-(l')^2=0\). It is regular even for contractions because the discriminant is bounded below by \(\min(1,a)>0\).

## Full ambient differential determinant

On a local sphere chart for \(u\), put \(r_j\) in orthonormal coordinates. The change of variables from \(X\) to \(u,l,b_1,\dots,b_{D-1},r_1,\dots,r_{D-1}\) gives the volume factor \(l^{N-1}\). The companion change of coordinates at fixed \(u\) is orthogonal. In these coordinates the \(u,r_j\) blocks are fixed, the length block changes by \(f_a\), and the \(b_j\) blocks are a diagonal spline map at fixed \(u,r_j,l\). Their derivatives through \(r_j\), \(l\) and \(u\) are outside the diagonal blocks. Therefore

\[
\log|\det DF(X)|=
(N-1)\log\frac{f_a(l)}l+\log f'_a(l)+
\sum_{j=1}^{D-1}\log \partial_b g_{j,\lambda_j}(b_j)
\]

for \(l>0\). The first two terms are \(\frac N2\log r+\log(1+\gamma e(1-e)/r)\). Recover their inverse from \(d,e'\) using \(\gamma e(1-e)/r=4\gamma e'(1-e')/(1+\sqrt{1+4\gamma e'(1-e')})^2\). The inverse determinant negates the appropriate forward quantities. At \(l=0\) the differential is the identity by the argument below and the logdet is zero. For \(N=1\) the sphere direction is a discrete sign, and the polar factor is one. For \(D=1\) the companion sum is empty.

## Smoothness and a global derivative bound

The families \(g_{j,\lambda}\) are jointly \(C^1\) in \(b,\lambda\). At a moving interior breakpoint \(x_i(\lambda)\), both piecewise values agree and both input slopes are \(d_i(\lambda)\). Differentiating the common value on the breakpoint curve shows that the two \(\lambda\)-derivatives agree as well. Endpoint slopes one and fixed endpoint values give the same conclusion at the tails. The inverse family has this regularity by the inverse function theorem. Piecewise mixed derivatives are uniformly bounded on the compact admitted spline parameter family, since the finite bin count and strictly positive minimum widths and slopes keep the rational denominators away from zero. The first derivatives agree on the interfaces. Thus \(\lambda\mapsto \partial_b g_{j,\lambda}(b)\) is Lipschitz with a parameter-independent constant at fixed \(b\). One can see this by integrating the bounded derivatives along finite analytic breakpoint branches on any compact gate interval, with identically coincident breakpoints interpreted by the continuous one-sided slope. This applies also to the inverse family.

Let \(h_\lambda(b)=g_{j,\lambda}(b)-b\), or its inverse displacement. It vanishes when \(|b|\ge B\), and \(|h_\lambda|+|\partial_b h_\lambda|\le C\lambda\), \(|\partial_\lambda h_\lambda|\le C\) within the support. These bounds come from compactness and \(h_0=0\). For one companion write \(d=1+l^2+q\) and suppress \(j\). In the \(l,u,w\) chart,

\[
\begin{split}
|D_l\lambda|&=2l(1+q)/d^2\le1,\qquad
\|D_w\lambda\|=2l^2\|r\|/d^2\le1,\\
D_z b[H]&=\langle D_z u[H],r\rangle,\qquad
D_z q[H]=-2b\,\langle D_z u[H],r\rangle,\qquad
\|D_z u\|\le1/l .
\end{split}
\]

Only \(|b|\le B\) contributes derivatives through the update. In that region the angular part of \(D_z\lambda\) has norm at most \(2l B\|r\|/d^2\le B\). The term \(\partial_b h_\lambda D_z b\) is bounded by \(C\lambda\|r\|/l\le C/2\), and the derivative of the moving reconstruction direction is bounded by \(C\lambda/l\le C/2\). Consequently all derivatives of the companion update \(w\mapsto w+u h_{\lambda}(b)\) with respect to both \(z\) and \(w\) are bounded uniformly in \(l,r,b\). Each \(w\)-to-output block is diagonal across companions at fixed \(z\). The shared probe-to-companion part can contribute a factor of order \(\sqrt{D-1}\) when bounding its full Frobenius operator norm. The bound is uniform in \(N\) for a fixed \(D\) and fixed numerical margins.

At \(l\to0\) in any bounded neighborhood, \(\lambda=O(l^2)\), so the companion correction is \(O(l^2)\). The same derivatives above are \(O(l)\) for the probe and tend to zero in the companion variables. The radial correction is \(O(l^3)\) with derivative \(O(l^2)\). Hence the map extends \(C^1\) at the zero-probe set with identity differential. Apply the same proof to \(g^{-1}\) in the output chart with \(l=f^{-1}_a(l')\). The radial inverse derivative and \(l'/l\) are uniformly bounded above and away from zero over the admitted \(a\), so the chain rule gives the corresponding global inverse derivative bound and \(C^1\) extension. Integrating derivatives along straight segments gives global bi-Lipschitz continuity. The flow can fail to be \(C^2\) at spline knots and at the zero-probe patch. Its likelihood gradient is used almost everywhere. Central finite differences of the logdet at an exact spline endpoint do not test a derivative that is required to exist.

## Gram change, interaction and cost

Let \(m=(l,b_1,\ldots,b_{D-1})^\top\). Then \(X^\top X=mm^\top+R^\top R\) with the zero first column in \(R\). The output Gram has the same residual Gram and the new active coefficients \(m'\). For \(l>0\), both \(m\) and \(R^\top R\) are determined by \(X^\top X\): \(l=\sqrt{C_{00}}\), \(b_j=C_{0j}/l\), and \(R^\top R=C-mm^\top\). The inverse similarly recovers them directly from \(C_Y\). Thus the moving statistic itself is invertible on attainable Grams and may change its feature eigenspaces and its range. In fact \(F=X[I+e_0(m'-m)^\top/l]\) and the right factor has determinant \(f_a(l)/l>0\). This changes the feature row span on generic rank-one matrices even when the input and output column spans and matrix rank coincide. The fixed-direction rank-one homothety preserves both spans.

The fixed-probe module remains \(O(N)\)-equivariant on the token axis and cannot change the token column span. It uses dense signed projections across tokens in the shared \(u\), followed by an independent nonlinear coefficient for each companion feature. There is no arbitrary pair-addressing score in this module. A trainable invertible feature chart can reposition the fixed feature probe in a stack. Such a composition remains explicit but inherits all its other layers' conditioning factors. The multiply and reduce operations cost \(O(ND)\), and a bounded \(K\)-bin spline adds \(O(DK)\) to form its per-feature knot tables. The inverses across companions are parallel.

## Floating-point implementation and audit

The implementation normalizes token and companion columns separately by powers of two before squaring. It computes the projected coefficient before dividing by the angle norm to preserve simple exact cancellations. It applies the companion change as \(w+u\,\Delta b\), and uses a cancellation-free formula for the spline displacement. On one bin of width \(w_0\), height \(h_0\), secant \(s_0=h_0/w_0\), normalized position \(t\), and endpoint slopes \(d_0,d_1\), the rational displacement is

\[
\Delta b=(y_L-x_L)+(h_0-w_0)t
+h_0\frac{t(1-t)\big[(d_0-s_0)(1-t)+(s_0-d_1)t\big]}
{s_0(t^2+(1-t)^2)+(d_0+d_1)t(1-t)}.
\]

The inverse negates this expression at the recovered normalized position. The differences vanish exactly on numerically identity tables before differentiating in \(b\). This matters because the residual norm may be very large while the gate is tiny. Subtracting separately evaluated mapped and original coefficients can leave unit-scale derivative cancellation errors of order machine epsilon, which the derivative of the moving projection amplifies. The centered logdet uses the same difference structure. With naive subtraction an FP64 nuisance fixture with a \(10^{60}\) off-axis companion had ambient Jacobian-product error of order \(10^{44}\), although output values passed round trip. The exact displacement repairs that numerical derivative.

The current [CPU implementation](../../src/candidates/moving_fibre_spline.py) and [audit](../../experiments/moving_fibre_spline_checks.py) cover ten FP64 fixtures including zero probe, rank one, endpoint knots, contraction, both norm-asymmetric extremes and independent inverses. The worst explicit forward logdet error was \(8.88\cdot10^{-16}\). The largest condition number among selected cases was 23.2. The previously failing nuisance fixture had condition 1.48 after the repair. At fixed data the tested differential approaches identity linearly in \(l\) as \(l\to0\). The implementation promotes reduced-precision states to FP32 for the local arithmetic. There are no learned density results for this draft. [Raw audit](../../experiments/results/moving_fibre_spline_checks.json)

Extreme cancellation and ambient rounding remain distinct issues. In an exact orthogonal fixture with probe \(2^{200}(72,56,32,48)\) and companion \(2^{200}(36,12,-30,-48)\), the target projection coefficient is zero. Naively normalizing the probe fully before the dot product yields a spurious coefficient of about \(8.56\cdot10^{45}\), which would misclassify it as a spline tail even though its gate is order one. Power-of-two scaling and the reordered dot give the correct audited forward logdet on this fixture. Even then the true finite change along the probe direction is smaller than the spacing between representable ambient companion coordinates. Every computed output entry rounds back to the input. The inverse logdet evaluated at this rounded state leaves a residue of approximately 0.758. This does not contradict the real-arithmetic derivative bounds, and a small or zero relative reconstruction error alone cannot detect this density error at extreme dynamic range. [Reproducible witness](../../experiments/results/moving_fibre_spline_checks.json)

The spline, its exact inverse and its boundary convention are established in neural spline flows. Direction-conditioned exact scalar warps also have direct radial-flow precedents. The distinguishing geometric choice here is the jointly moving first-feature direction and the positive-rank Cartesian fibre lifting multiple changing Gram coefficients. These related works constrain any eventual claim of mathematical priority. [Durkan et al., Neural Spline Flows](https://proceedings.neurips.cc/paper/2019/hash/7ac71d433f282034e088473244df8c02-Abstract.html) · [Gerdes et al., Analytic Bijections](https://proceedings.mlr.press/v306/gerdes26a.html)
