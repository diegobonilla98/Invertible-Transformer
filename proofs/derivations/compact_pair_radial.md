# Compact radial splines in cross-token feature planes

Code and CPU evidence are in [CompactPairRadialTransport](../../src/candidates/compact_pair_radial.py), [the runnable audit](../../experiments/compact_pair_radial_checks.py), and [raw results](../../experiments/results/compact_pair_radial_checks.json). The arguments here are conventional proofs. The audit evaluates the implementation independently through full Cartesian automatic differentiation.

## Definition and direct inverse

Fix \(N,D\geq1\). After a fixed cyclic shift of token indices, pair consecutive tokens and leave an odd last token alone. The \(P=\lfloor N/2\rfloor\) pairs each split into \(D\) planes by feature. Write \(v_{if}=(X_{\ell_i f},X_{r_i f})\in\mathbb R^2\), \(r_{if}=\lVert v_{if}\rVert_2\), and \(u_{if}=v_{if}/r_{if}\) for \(r_{if}>0\). Fix four finite radii \(0<c<a<b<d\). Define the taper and signature

\[
s(t)=\bar t^2(3-2\bar t),\quad \bar t=\min(1,\max(0,t)),\qquad
\gamma(r)=s\!\left(\frac{r-c}{a-c}\right)s\!\left(\frac{d-r}{d-b}\right),\qquad
\psi(v)=\gamma(r)u .
\]

Set \(\psi(0)=0\). The layer concatenates the \(D\) two-dimensional signatures to form each pair descriptor. A \(C^1\) noncausal conditioner \(T\) produces a table \(\zeta_{if}\in\mathbb R^{K-1}\) for each pair and feature. The implementation uses bounded learned projections, factored attention with positive weights and signed or positive similarity, and a bounded readout plus a learned featurewise base table. Fixed positional harmonics are optional. The shared-query control replaces each query by its head's mean over pairs.

For \(K\ge3\) and \(0<\delta<1\), let \(f_\zeta\) be the identity outside \([a,b]\). On \([a,b]\) its derivative is the piecewise-linear interpolation of the \(K+1\) equally spaced knot slopes. Endpoint slopes equal one; for \(1\le j<K\) the slopes are

\[
1+\frac{\delta}{2}\left(\tanh\zeta_j-\frac1{K-1}\sum_{h=1}^{K-1}\tanh\zeta_h\right).
\]

Integrate from \(f_\zeta(a)=a\). The centered interior slope deviations have zero trapezoidal integral, because the knots are uniformly spaced and the two endpoint deviations vanish. Thus \(f_\zeta(b)=b\). All slopes lie between \(m=1-\delta(K-2)/(K-1)>0\) and \(M=1+\delta(K-2)/(K-1)\). The scalar map is a \(C^1\) diffeomorphism of \([0,\infty)\), jointly \(C^1\) in radius and table, with both boundary derivatives equal to one. For a known output radius, locate its bin in the strictly increasing vector of mapped knots. If a bin has physical width \(h=(b-a)/K\), endpoint slopes \(s_0,s_1\) and output offset \(h\eta\) from its mapped left endpoint, its input fraction is

\[
\tau=\frac{2\eta}{s_0+\sqrt{(1-\lambda)s_0^2+\lambda s_1^2}},\qquad
\lambda=\frac{2\eta}{s_0+s_1}.
\]

This solves \(\eta=s_0\tau+(s_1-s_0)\tau^2/2\) by using \(s_0^2+2(s_1-s_0)\eta=(1-\lambda)s_0^2+\lambda s_1^2\). The formula also covers \(s_1=s_0\). Independent spline inversions require a bin lookup and one positive square root per radius.

Set \(F(v)_{if}=f_{\zeta_{if}}(r_{if})u_{if}\) for \(r_{if}>0\), and zero at \(v_{if}=0\). Angles stay fixed. Each active radius remains within the same interval \((a,b)\), where the taper is identically one. For all other radii the scalar map is the identity. Consequently every input signature recovers from the output, including the signatures of inactive but tapered donors. The inverse computes those same descriptors and tables from the output, evaluates all inverse scalar splines in parallel, and undoes the fixed token shift. Both directions use the same parameters.

The signature is identically zero near every vanishing plane, and that plane is locally fixed. Its influence on other planes also vanishes there. At \(r=a,b\), the displacement and its table derivative vanish, and the radial derivative agrees with the identity. The taper is \(C^1\) across all four endpoints. Away from the origin each map is a composition of \(C^1\) functions, with a \(C^1\) inverse by the explicit scalar formula or the implicit function theorem. Thus the Cartesian map and its inverse are globally \(C^1\). The implementation's early exclusion of planes with \(\lVert v\rVert_\infty\le c/\sqrt2\) or \(\lVert v\rVert_\infty\ge d\) leaves the mathematical map unchanged and avoids forming a radius at zero or on arbitrarily large inactive inputs.

## Full nonlinear determinant

Work first in a local polar chart in every nonzero plane. Order the coordinates as all angles, then radii outside the open movement interval, then active radii. Angles and inactive radii map identically. Every changing radius appears in the conditioner only through its unit direction because the taper is one there. Thus the active-by-active radial Jacobian is diagonal with entries \(\partial_r f_{\zeta_{if}}(r_{if})\). Attention contributes derivatives in the block from angles and inactive radii to active radii. Those blocks can be dense, and leave the determinant unchanged because the full local Jacobian is block triangular.

Each plane's Cartesian volume element is \(r\,dr\,d\theta\). Its factor changes from \(r\) to \(r'=f_\zeta(r)\). Therefore the signed determinant is positive and the exact ambient log-absolute-determinant is

\[
\log|\det DF|=\sum_{if:a<r_{if}<b}
\left[\log \partial_r f_{\zeta_{if}}(r_{if})+\log\!\left(\frac{f_{\zeta_{if}}(r_{if})}{r_{if}}\right)\right].
\]

The formula extends to all endpoint and zero cases by continuity, or by the locally decoupled identity at zero. In reverse it uses the inverse slope and inverted radius ratio. An unchanged plane can affect another plane's output through the taper without adding any term to its own determinant. The number of active radii times \(2\max(-\log m,\log M)\) bounds the absolute layer log determinant.

## Cartesian conditioning

The constants below are uniform over inputs, token and feature counts, and finite trainable parameters at a fixed guard, bin count, head configuration, and readout scale. They bound single-layer operators in Euclidean norm.

For \(r>0\), the radial and tangential derivative eigenvalues of \(\psi\) are \(\gamma'(r)\) and \(\gamma(r)/r\). The two taper transition intervals are disjoint, and the maximum smooth-step slope is \(3/2\). Stacking signatures over orthogonal planes gives operator norm at most

\[
L_\psi=\max\{1/c,\,3/[2(a-c)],\,3/[2(d-b)]\}.
\]

With the table frozen, the Cartesian radial map in one plane has eigenvalues \(f_\zeta'(r)\) and \(f_\zeta(r)/r\) in an orthonormal radial and tangential frame. Both are in \([m,M]\), the latter by integrating the slope from zero. The frozen inverse has norm at most \(1/m\). The centering projection in the table has norm one. The slope interpolation coefficients have Euclidean norm at most one when the two fixed endpoints are understood to have zero table derivative. Since \(\tanh\) has derivative bounded by one, the table-to-radius derivative is bounded by \(L_f=\delta(b-a)/2\), and the inverse table-to-radius bound is \(L_f/m\). Sending scalar radial changes to their respective two-dimensional rays is an isometry.

To bound attention sensitivity, write one head as \(A_i=\sum_j W_{ij}v_j/\sum_j W_{ij}\), with \(\lVert v_j\rVert\le \sqrt w\). For signed weights \(W_{ij}=1+\rho\langle \hat q_i,\hat k_j\rangle\), \(\rho=0.8\) in the implementation, both normalized vectors have norm at most one. The normalization \(u\mapsto u/\sqrt{\lambda^2+\lVert u\rVert^2}\) has derivative norm at most \(1/\lambda\), where \(\lambda=0.5\). The denominator is at least \(P(1-\rho)\). The first variation from queries has rowwise coefficient bounded by \(2\sqrt w\rho/[\lambda(1-\rho)]\) times \(\|\Delta q_i\|\). The key term has the same constant times the mean \(\frac1P\sum_j\|\Delta k_j\|\), because the quotient derivative applies to \(\Delta W_{ij}(v_j-A_i)\). The value term is bounded by \((1+\rho)/(1-\rho)\) times the mean value perturbation norm. Taking Frobenius norms over all \(P\) receivers, \(\sqrt P\) times a donor mean is at most the corresponding donor Frobenius norm. The sum of the three constants is a valid joint operator bound \(L_A\) independent of \(P\) and of the number of independent heads. For positive weights \(\langle1+q_i/2,1+k_j/2\rangle\), the denominator is at least \(Pw/4\). The query, key, and value terms admit constants \(6,6,9\), respectively, by the same reasoning. Mean-query averaging followed by broadcasting has norm one.

Every projected row has weights bounded by the reciprocal square root of the descriptor width and thus has norm at most one. The joint Q/K/V map with tanh output has operator norm at most \(\sqrt{3Hw}\) for \(H\) heads of width \(w\). The readout from \(Hw\) context coordinates to \(D(K-1)\) logits divides each bounded weight by \(\sqrt{DHw}\) and multiplies by a configurable scale \(s_R\). Its operator norm is at most \(s_R\sqrt{K-1}\) from the Frobenius bound. Hence with \(C=L_f\,L_\psi\,L_A\sqrt{3Hw}\,s_R\sqrt{K-1}\),

\[
\|DF\|\le M+C,\qquad \|DF^{-1}\|\le (1+C)/m,\qquad
\sigma_{\min}(DF)\ge m/(1+C).
\]

The inverse table derivative is evaluated against signatures recovered directly from output, so the very same \(L_\psi\) applies. Integrating the two differential bounds along lines shows global bi-Lipschitz continuity. Bounds are conservative and their products may grow with depth. Tightening guard transitions or increasing readout strength increases the certificate. Without the feature-dimension factor in readout normalization, the same arguments would yield a possible \(\sqrt D\) growth from a common context driving all features. The normalized default trades context per plane against this bound.

## Communication and its limits

There are up to \(D\) changing scalar coordinates per token pair, with both physical token vectors subject to updates. If the conditioner is frozen, a single plane \(v=(l,r)\) maps to \(\alpha(\lVert v\rVert)v\) with \(\alpha(t)=f(t)/t\). The local cross-token derivative is \(lr\,\alpha'(\lVert v\rVert)/\lVert v\rVert\). A nonzero spline displacement at the center knot with derivative one, and two nonzero Cartesian coordinates, make this coefficient nonzero. Taking a copy across features yields rank \(D\) from one token to its fixed partner. The block is diagonal in the current feature chart. Full differential rank here does not provide direct swapping or unrestricted routing, since the incoming value multiplies the receiver's current coordinate.

At another pair, changes pass through at most \(Hw\) context coordinates at the receiver and leave its directions unchanged. The remote pair block therefore has rank at most \(\min(Hw,A_i,B_j)\), where \(A_i\le D\) counts active receiver planes and \(B_j=\operatorname{rank}D\psi_j\le2D\). Within a donor plateau only angular changes affect the signature, so \(B_j\le D\) if all donor features are in their plateaus. Taper transitions can transmit radial changes as well. Constant queries and keys and \(w\) independent value entries measuring angular perturbations give a local witness that attains the smaller of \(w\) and \(D\) at one receiver for one head. True query variation also changes outputs at identical learned weights relative to the pooled-query control.

Every layer preserves each plane's ray, hence its angle, both coordinate signs, zeros, and the partition of each radius into the movement interval and its two tails. Reusing the same pairs and feature basis keeps all these invariants at any depth, and the angular marginal of a transported distribution stays fixed. Changing the pairing or adding invertible feature transformations permits different rays and does not by itself establish universality. Coordinate signs remain invariant under shifted pairing if there is no intervening feature transport. A one-layer map is equivariant to permutations of complete token pairs that keep each pair's order when positional harmonics are off. The fixed pairing, shift, and optional positional terms constrain stronger token symmetries.

## Computational scope and evidence

At \(P\) pairs with \(D\) features, \(H\) heads of width \(w\), and \(K\) spline bins, each direction uses \(O(PD)\) geometry, \(O(PH w (2D+p))\) Q/K/V projection with \(p\in\{0,4\}\) optional positional coordinates, \(O(PH w^2)\) factored attention, and \(O(PHwD(K-1))\) dense readout. Building and looking up the table uses \(O(PDK)\) work, including \(O(PD\log K)\) lookup in the native inverse. The materialized working memory is \(O(P(D+Hw+DK)+Hw^2)\), excluding parameters. Parallelism is across sequences, pairs, and planes. A configurable quadratic evaluator can use the existing fused interface. The CPU audit tests dispatch in both directions. It does not evaluate CUDA latency, fused kernel correctness, deep reduced-precision composition, or likelihood.

Replacing a shared three-coordinate Gram action with up to \(D\) independent radial maps removes matrix roots and changes the geometry. Its wider descriptor and \(D(K-1)\)-coordinate readout can dominate wall time and amplify activation memory. When comparing density capacity per latency, measure active occupancy as well as time and learned likelihood. An active radius admits deformation and can remain close to identity after training. The zero base and readout give exact identity at initialization, and only the base and readout can receive an immediate training signal through these zero offsets.

The CPU audit covers exact branch boundaries, zero and extreme inputs, odd shifted layouts, singleton and multiaxis batches, both inverse directions, full Jacobians at independent outputs, input and parameter derivatives, and controlled remote perturbations. The largest FP64 ambient determinant discrepancy was \(9.99\times10^{-16}\), the two-sided reconstruction maximum was \(4.44\times10^{-16}\), and the inverse differential composition differed from identity by at most \(3.33\times10^{-16}\). One-layer maximum coordinate reconstruction errors under FP32, FP16, and BF16 were \(2.38\times10^{-7}\), \(1.95\times10^{-3}\), and \(1.56\times10^{-2}\), respectively. Local cross-token rank reached \(D\) for \(D=1,4,12\); remote pair rank reached one and three in width-one and width-three controls. The exact zero receiver effect beyond the donor taper accompanied measurable lower- and upper-taper interventions. These are CPU floating-point controls of the mathematical map, and establish neither hardware advantage nor learned practical utility.

## Prior work

Angular-conditioned scalar radial transport and its polar determinant already occur in Gerdes and Cheng. Their single radial construction includes a learned direction conditioner and discusses regularity constraints at the origin. Piecewise-quadratic monotonic warps obtained by integrating linearly interpolated slopes already occur in Müller et al. Here the specific mechanism is a product of cross-token feature planes with a signature held constant along every potentially changing radius. An unmapped transition donor can provide radius-dependent context while preserving one-pass inverse reconstruction and the finite conditioning bound. This is a scoped extension of known radial transport and admits comparison with the repository's [guarded additive pair radius](guarded_additive_radius.md) and [pair-polar transport](pair_polar_transport.md). The component formulas and the general idea of conditioning on angle do not support a priority claim. [Gerdes and Cheng, §4.4](https://arxiv.org/html/2601.10774v1#S4.SS4) · [Müller et al., §4.2](https://arxiv.org/html/1808.03856#S4.SS2)
