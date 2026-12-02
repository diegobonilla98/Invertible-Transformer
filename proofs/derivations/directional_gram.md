# A Gram-changing lift with directional attention

Let \(X\in\mathbb R^{N\times D}\) and fix an admissible probe \(v\) with \(\|v\|\le1\). Write \(z=Xv\), \(s=\|z\|^2\), \(T=\|X\|_F^2\), \(q=z/\sqrt{s}\) for \(s>0\), and \(P=qq^\top\). Let \(g\) be a \(C^1\) scalar readout on the unit sphere satisfying \(|g(q)|\le b<1\). The forward rule is

\[
r=1+\frac{g(q)s}{1+T},\qquad F(X)=(I+(\sqrt r-1)P)X.
\]

Implement the update as \(X+[g(q)/((1+T)(1+\sqrt r))]zz^\top X\). At \(s=0\) set the map to identity. Acting along \(q\) changes the Gram while preserving \(q=F(X)v/\|F(X)v\|\). In particular, output normalization by any positive global scalar leaves the readout input unchanged. The fixed-gain inverse formula and full logdet in the [moving probe derivation](gram_adaptive.md) apply with \(g(q)\) recomputed at the supplied input in either direction. On \(s>0\), derivatives of the gain do not alter the determinant. At fixed \(X\), changing the scalar gain moves along \(PX\), which preserves \(q\). Equivalently, if \(F_\gamma\) fixes \(q\) for every fixed \(\gamma\), differentiating this invariant identity gives \(Dq(F_\gamma(X))\,\partial_\gamma F_\gamma(X)=0\) and \(Dq(F_\gamma(X)) DF_\gamma(X)=Dq(X)\). The determinant lemma applied to \(DF_\gamma+\partial_\gamma F_\gamma Dg\) cancels the extra rank-one term.

The update is \(O(s)\) for bounded \(X\) near the zero-probe stratum. On \(s>0\), the added derivative from \(Dg\) is \(O(\sqrt s)\), because \(\|Dq\|\le\|v\|/\sqrt s\), and the fixed-gain derivative tends to identity there. Hence the contextual forward and inverse extend as \(C^1\) maps, with identity derivative and exact zero logdet on the stratum. Arbitrary directional readouts at the zero stratum need not yield \(C^2\) maps.

## Conditioning

The contextual term in \(DF\) has norm at most

\[
\|\partial_\gamma F_\gamma\|\|Dg\|
\le
\frac{\operatorname{Lip}(g)\,\|v\|\sqrt{s}\|X\|_F}
{2\sqrt{1-b}(1+T)}
\le
\frac{\operatorname{Lip}(g)\|v\|^2}{2\sqrt{1-b}} .
\]

This follows from \(\partial_\gamma F_\gamma=PX\,s/(2\sqrt{r}(1+T))\). In the inverse, at fixed gain, \(\partial_\gamma F_\gamma^{-1}(Y)=-(DF_\gamma(X))^{-1}\partial_\gamma F_\gamma(X)\). The factor \(1/\|Yv\|\) from \(Dq(Y)\) is at most \((1-b)^{-1/2}/\|Xv\|\), so both contextual derivatives are uniformly bounded in input if the fixed-gain maps and their inverses are. A stack multiplies the per-layer bounds, which gives no depth-uniform claim.

## Noncausal readout

The implementation sends \(u_i=\sqrt{N}q_i\) and optional known position harmonics through bounded query, key and value maps. A multihead, noncausal attention pass followed by scalar mean pooling chooses \(g(q)\). The kernel variant uses positive shifted-tanh queries and keys and contracts values associatively in \(O(NHw^2)\) for \(H\) heads of width \(w\). The moving-probe arithmetic costs \(O(ND)\). The dense softmax variant costs \(O(N^2Hw)\) score arithmetic. Without positions, the shared query/key/value calculation and invariant pooling are permutation invariant, and the complete layer is permutation equivariant.

At fixed parameter norms and fixed width, the derivative bound on \(g\) can be taken independently of \(N\). For softmax each normalized weight is bounded by \(C/N\), as the query and key entries are bounded. For the positive kernel the same bound follows from bounded unnormalized weight ratios. The variation of the output at query \(i\) is bounded by a constant times \(|du_i|+\sum_j w_{ij}|du_j|\) for both kernels. Averaging over queries and applying Cauchy–Schwarz bounds the readout variation by \(C'\|du\|_2/\sqrt N\). This cancels the \(\sqrt N\) used in \(u\). The calculation covers the pooling ablation as well. Q/K score differentiation, including the normalization, is included in this bound.

Several different probe directions can be composed and inverted in reverse order. A single layer has one scalar gain and a single moving rank-one token action even if the gain uses several attention heads. The construction provides contextual direction-sensitive scale, rather than a single-layer ability to route arbitrary values to independent destinations. The zero-probe set and the current condition are fully included in the audited definition.

## Weighted residual energy

Write \(U=\|PX\|_F^2\) and \(V=\|(I-P)X\|_F^2\). For a fixed \(\mu\in(0,1]\), replace \(1+T\) by \(A=1+U+\mu V\). The projector and \(V\) are invariant. The active chart scales \(U\) and \(s\) by \(r\), so the inverse quadratic and determinant remain exactly as in the unified-gain construction with \(1+\mu V\) in place of its constant residual term. In particular use \(e=s/A\) and \(h=sU/A^2\). The bound \(h\le e\) and the sharper \(e-h\le 1/4\) follow from \(s\le U\) and \(A-U\ge1\). The directional gain depends on \(q\), which is recovered without using \(\mu\).

Uniform state bounds hold at fixed \(\mu\). With \(A\ge\mu(1+T)\), all terms involving derivatives of the explicit \(zz^\top X\) update are bounded after weighted normalization. Differentiating \(A=1+\mu T+(1-\mu)U\) yields an additional \(DU\) term bounded by \(2\|X\|+2\|X\|^2\|v\|/\sqrt{s}\), multiplied by a coefficient of order \(s\|X\|/A^2\). It is bounded in state and tends to zero locally as \(s\to0\). The inverse expressions have separated denominators and the same bounds after recomputing \(q\). These constants need not remain small as \(\mu\to0\). The weighted option is \(C^1\) throughout, whereas the fixed-gain, unweighted update is analytic. [Independent FP64 audits](../../experiments/results/weighted_probe_checks.json)
