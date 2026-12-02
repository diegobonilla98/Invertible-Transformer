# Complementary radial attention

Split features into head groups of dimension \(d\geq 1\). Within a head, choose disjoint pairs of tokens by a fixed adjacent or bipartite matching. Each group can be paired with a shifted feature group of its partner. Different heads can use different token offsets. The grouping and matching form a permutation of the original coordinates and leave one token per head unpaired at odd lengths.

For a pair of endpoint vectors \(x,y\in\mathbb R^d\), write

\[
r=\|x\|^2,\quad s=\|y\|^2,\quad S=r+s,\quad
\rho=\frac S{1+S},\quad p=\frac r{1+S}.
\]

Let the signed strength \(c\) be a smooth function of all pair totals, transported through a normalized noncausal attention over the descriptors \(\rho\). An unpaired token can also supply its unchanged totals. Fixed position inputs are permitted. Require \(|c|\leq\gamma<1\). Set

\[
A=1+c\rho,\qquad B=1+cp,\qquad
x'=\sqrt{A/B}\,x,\qquad y'=B^{-1/2}y.
\]

Both positive factors are bounded away from zero. The definition is smooth at the origin and whenever either endpoint is zero. In the implementation, sums of squares are scaled before normalization to avoid intermediate overflow. The detached scale is algebraically irrelevant to the normalized expression and its real derivative.

## Inverse

The output pair has squared norms \(r'=Ar/B\) and \(s'=s/B\). By \(Ar+s=SB\) it preserves \(S\), so all attention statistics and strengths are recoverable from the output. At \(S>0\), the share \(u=r/S\) transforms as

\[
u'=\frac{Au}{1+(A-1)u}.
\]

This fractional linear map has inverse obtained by replacing \(A\) by \(A^{-1}\). For interior shares it translates the log odds by \(\log A\). An equivalent implementation uses a swap \(P\) of all matched endpoints, leaves the unmatched coordinates fixed, and computes

\[
F^{-1}=P\circ F\circ P.
\]

Indeed evaluating \(B\) on the opposite endpoint of the pair gives \(A-(A-1)u'=A[1+(A^{-1}-1)u']\). The inverse shares the same parameters and recomputes context. The identity extends to zero endpoints and exactly matches the smooth Cartesian formulas. The construction provides a global diffeomorphism for all finite trainable parameters under the stated strength bound.

## Full log-determinant

Work first where every paired endpoint is nonzero. On each pair use radial coordinates \((S,u)\) and angular coordinates for the two directions. The original Euclidean measure acquires factors \(r^{d/2-1}s^{d/2-1}\), a factor \(S\) from \((r,s)=(Su,S(1-u))\), and fixed angular-chart factors. For \(d=1\), the directions reduce to local sign charts.

The full map is block triangular in the coordinates that list all totals first, followed by all shares and directions. The totals and directions are unchanged. Each share at fixed totals has derivative

\[
\frac{\partial u'}{\partial u}=\frac A{B^2}.
\]

Because \(c\) is conditioned only on invariant totals, all derivatives through all attention parameters from other pairs enter the lower block from the totals. They do not enter the diagonal derivative in the shares. Cancel the unchanged factors and multiply by the ratio of the two squared-radius volume factors. The exact Cartesian determinant for each matched group is positive and equals

\[
\frac{A}{B^2}\left(\frac A B\right)^{d/2-1}
\left(\frac 1 B\right)^{d/2-1}
= \frac{A^{d/2}}{B^d}.
\]

Sum \((d/2)\log A-d\log B\) over matched groups. Smoothness of the Cartesian action extends the equality to every zero-radius stratum. The swap used for inversion has absolute determinant one, so applying the same formula after the first swap gives the exact inverse log-determinant.

## Conditioning

The uniform strength bound alone does not ensure a globally bounded Jacobian. Consider two matched groups, and a conditioner with nonzero sensitivity to the second total. If both endpoints of the first pair increase in norm together, a fixed change in the second pair can modify the first pair's rescaling by an order-one amount. Its output derivative grows proportionally to the large endpoint. In the executable counterexample, queries and keys are zero and the values depend on each pair's total. The first pair's strength depends on the uniform mean of these values. The cross-pair derivative grows without bound as the first pair grows while the second pair remains moderate.

The default architecture damps the nonlocal context. It lets \(h_i(\rho)\) be a bounded attention readout with \(|h_i|\leq1\) and \(\|Dh\|\leq L_h\), and sets for each group

\[
c_i=\gamma\tanh\left(b_i+w_i\rho_i+\frac{h_i(\rho)}{\sqrt{1+S_i}}\right),
\qquad |w_i|\leq1.
\]

The local bias and slope can still produce nontrivial reallocation at large radii. Let \(R_i=\sqrt{S_i}\). Each total uses disjoint input coordinates, so the derivatives of the arrays of local statistics are block diagonal. In Euclidean operator norm they obey

\[
\|D\rho\|\leq1,\quad
\|\operatorname{diag}(R)D\rho\|\leq\frac12,\quad
\|\operatorname{diag}(R)Dp\|\leq2.
\]

The first two inequalities follow by differentiating \(\rho_i=R_i^2/(1+R_i^2)\). For the third, on the full pair vector \(z_i\), \(\nabla p_i=2(P_x-p_iI)z_i/(1+S_i)\), where \(P_x\) projects onto the first endpoint. Its factor \(P_x-p_iI\) has norm at most one. For \(\eta_i=(1+S_i)^{-1/2}\), one also has \(\|\operatorname{diag}(R)D\eta\|\leq1\) and \(R_i\eta_i\leq1\). Thus

\[
\|\operatorname{diag}(R)Dc\|\leq\gamma(3/2+L_h).
\]

With \(K_A=\gamma(2+L_h)/(1-\gamma)\) and \(K_B=\gamma(7/2+L_h)/(1-\gamma)\), the weighted log derivatives of \(A\) and \(B\) are bounded by \(K_A,K_B\). For instance \(R_i D\log B_i=R_i(p_i Dc_i+c_i Dp_i)/B_i\). The output derivative includes the direct scaling and a scaled endpoint times its scalar log-scale derivative. Both direct scales are at most \(M=\sqrt{(1+\gamma)/(1-\gamma)}\). Summing those terms gives

\[
\|DF\|\leq M(1+K_A/2+K_B).
\]

The swap relation gives the same bound on \(DF^{-1}\) globally. Consequently the smallest singular value is at least the reciprocal of this bound and the Jacobian condition number is bounded by its square. These are per-layer bounds at fixed parameters. Composition multiplies the bounds.

### Length dependence of the conditioner

Both implemented kernels give a bound on \(L_h\) independent of sequence length at any fixed width and weights. For one head of width \(w\), all query, key and value coordinates are bounded by one. Softmax scores lie in \([-\sqrt{w},\sqrt{w}]\), so over \(m\) edges, an attention weight \(\alpha_{ij}\) is at most \(C/m\) with \(C=e^{2\sqrt w}\). The positive linear kernel uses unnormalized weights in \([1/2,3/2]\), giving \(C=3\). The gradient of a softmax score or the logarithm of a linear kernel weight with respect to the corresponding query or key vector has norm at most one.

For a head output \(o_i=\sum_j\alpha_{ij}v_j\), the value derivative has operator norm at most \(\sqrt C\) by the row and column sum bound. Differentiating normalized weights gives the remaining terms \(\sum_j\alpha_{ij}(v_j-o_i)D\log K_{ij}\). The value difference has norm at most \(2\sqrt w\). Query terms act locally in \(i\). Key terms have block norms bounded by \(2\sqrt w\alpha_{ij}\), giving operator norm at most \(2\sqrt{wC}\). The finite projection and readout operator norms complete the bound. Uniformity here is across sequence length, with weights and head dimensions fixed.

## Expressivity and integration

The map moves amplitude between contextual token partners with neither endpoint copied. Each layer preserves total energy in every matched group, each endpoint's direction, and the zero support in the chosen coordinates. Static matchings repeated at all depths cannot reach a transport that changes those pair totals. Alternating shifted or bipartite matchings can move amplitude beyond an individual pair. Combining with an angular edge map can change both directions and amplitude allocations while using the same vector dimensionality. Both primitives preserve overall sequence norm and therefore preserve the radius marginal when stacked by themselves. A feature transformation that changes norm or shifts the origin can supply the missing radial transport, as well as rotate which feature groups form an allocation.

With a fixed number of heads and features, the linear kernel and all pair operations use linear time and storage in the sequence length. The softmax kernel has quadratic pairwise arithmetic. The exact inverse has the same operations as the forward augmented by endpoint swaps. The pass that forms the Jacobian determinant uses one elemental contribution per group and does not construct the full input Jacobian.

## Prior action and broader lift

The share map on \((u,1-u)\) is the two-component perturbation by \((A,1)\) from compositional data analysis. Aitchison gives the normalized componentwise product and inverse in his course manuscript. On each nonzero pair sphere this is also the normalized linear map with matrix \(\operatorname{diag}(\sqrt A,I_d,I_d)\). The angular central Gaussian construction uses that projective action and the existing sphere determinant \(|\det L|/\|L\omega\|^{2d}\) for a fixed invertible matrix \(L\) and unit direction \(\omega\). These precedents identify the scope of the present use as a contextual Cartesian lift with recoverable pair totals and a global conditioning bound under amplitude damping. [Aitchison, eq. 7](https://www.iamg.org/images/File/documents/bios/Krumbein_recipients_pdfs/1997-Aitchison-One-hour-course-reduced.pdf#page=5) · [Fisher-Bingham-like normalizing flows, §3.2](https://arxiv.org/html/2510.04762v1#S3.SS2)

The same calculation permits a full contextual projective action on any fixed pair. For a combined pair vector \(z\), let \(S=\|z\|^2\), \(\rho=S/(1+S)\), and \(L=I+\rho K\), where \(K\) depends smoothly only on total descriptors and has operator norm less than one. Define

\[
B=1+\frac{2z^\top Kz}{1+S}+\frac{S\|Kz\|^2}{(1+S)^2},\qquad
z'=Lz/\sqrt B.
\]

For \(S>0\), \(B=\|Lz\|^2/S\). The expression extends smoothly across \(S=0\). Applying the projective action of \(L^{-1}=I-\rho L^{-1}K\) gives the inverse. The radial block is identity. The angular determinant is \(|\det L|B^{-d}\) because the ambient pair dimension is \(2d\). Derivatives through the contextual matrices enter the radial-to-angular block. Off-diagonal \(K\) between partners can exchange directional information; rank-one \(K\) gives a direct determinant and inverse by the matrix determinant lemma and Sherman–Morrison. At a fixed matching, compositions still act as one projective matrix on each pair sphere conditioned on the same totals. This extension has a mathematical formulation and has not been run as part of the complementary-radial prototype.

[Implementation](../../src/candidates/radial_pair.py) · [Executable checks](../../experiments/radial_pair_checks.py) · [Raw evidence](../../experiments/results/radial_pair_checks.json)
