# Communication cuts for local invertible transport and shared summaries

## C3. A dimension bound on temporal cuts

Represent a finite stack by a fixed directed acyclic computation graph. A vertex \(v\) stores a state \(Z_v\in\mathbb R^{d_v}\) computed continuously from its parents, or one input register if \(v\) is a source. Shared summaries are ordinary vertices with all their actual dependencies as incoming edges. A token kept between layers can be one \(D\)-dimensional vertex, or several feature registers when its blocks are updated separately. State-independent positions and parameters do not need input vertices. For disjoint input source and receiver groups, fix every input outside the designated source vertices \(B\). Let \(F_A\) be the output on the designated receiver vertices \(A\). Let \(C\) be any vertex separator of every directed path from \(B\) to \(A\), allowing a cut to include the endpoint vertices. Write \(k(C)=\sum_{v\in C}d_v\).

**Cut theorem.** Continuous contents of the cut vertices form a transcript \(s_C\) taking values in \(\mathbb R^{k(C)}\), and equal transcripts give equal receiver outputs when the other input registers are fixed. If the receiver map is differentiable at an input, then \(\operatorname{rank}D_B F_A\le k(C)\). In particular this holds with \(k(C)\) minimized over all separators. If the source coordinates have dimension \(m>k(C)\), a target receiver map which is affine isometric in those coordinates incurs uniform receiver error at least \(a\) on every radius-\(a\) source sphere in the domain.

The transcript is continuous by topological evaluation order. Compare two runs with equal non-source inputs and equal transcript. A vertex can differ only if it is an input in \(B\) or has a differing parent. Thus a differing receiver would yield a backwards path to \(B\) that never encounters a matched transcript value, contrary to the cut property. On a source sphere of dimension \(m-1\), the Borsuk–Ulam theorem, padding the transcript with zeros, gives antipodes with equal transcript. The target receiver values at those antipodes have distance \(2a\), so at least one error has norm at least \(a\). This applies to the signed quarter-turn target in [C1](shared_summary_obstruction.md). [Borsuk's original paper](https://doi.org/10.4064/fm-20-1-177-190)

The rank argument needs continuity of the transcript and differentiability of the receiver map. Suppose its derivative in the source coordinates has rank \(r>k(C)\). Choose an \(r\)-dimensional subspace on which the derivative is injective, with least singular value \(\sigma>0\). On every sufficiently small sphere of radius \(\tau\) about the evaluation point in that subspace, Borsuk–Ulam gives two antipodes \(x\pm \tau u\) with equal receiver values. Differentiability yields their output difference \(2\tau D_BF_A(x)[u]+o(\tau)\), uniformly for unit \(u\) in the subspace. Its norm is at least \(2\tau\sigma-o(\tau)>0\) for small \(\tau\), a contradiction. This proves the differential bound even at a differentiable receiver state where the transcript fails to be differentiable, including some singular factorization charts. When the target receiver derivative is an isometry on \(m\) input coordinates, the block error has operator norm at least one and Frobenius norm at least \(\sqrt{m-k(C)}\) if \(k(C)<m\), by restricting to the kernel of the actual block.

A concrete separator is obtained by splitting each vertex into an input and output joined by an arc of capacity \(d_v\). Dependency arcs get capacity larger than the sum of all finite vertex capacities. Connect a super-source to the \(B\) inputs and the \(A\) outputs to a super-sink using those large capacities. Any minimum cut of this capacitated graph picks only capacity arcs corresponding to vertices. This gives a finite algorithm for the tightest separator bound for a specified graph, even if a different receiver-side partition is used at each stage. The bound is on the map's possible rank and uniform transport error. It does not interpret a real entry as a fixed number of digital bits. [Ford and Fulkerson, max-flow/min-cut](https://doi.org/10.4153/CJM-1956-045-5)

## C4. Local matchings plus global summaries

Consider \(L\) stages of fixed pairings on the token indices. At stage \(\ell\), within feature head \(h\) of width \(d_h\), an output uses only its two endpoint registers and a shared summary of dimension \(k_\ell\) for the stage. The controllers may read both endpoints arbitrarily in addition to the summary. Token-local feature transports between stages do not cross a fixed positional cut. For a position partition \(A\mid A^c\), let \(m_{\ell h}(A)\) be the number of matching edges with one endpoint on each side. A valid cut transcript consists of all shared summaries and the \(A^c\)-side input register of every crossing edge before each stage. Therefore

\[
\operatorname{rank}D_{A^c}F_A
\ \le\
\sum_{\ell=1}^{L}k_\ell
+
\sum_{\ell=1}^{L}\sum_h d_h\,m_{\ell h}(A).
\]

Indeed, after fixing the receiver-side initial state, each stage keeps all data necessary to evaluate the receiver-side outputs. Internal edges use only already-computed receiver data. A crossing edge's missing endpoint is explicitly in the transcript. A weighted temporal cut can give a lower capacity. For instance, if the only direct crossing for all stages is the repeated edge from position two to position zero, with the other two positions isolated and no shared summary, the derivative can carry only one token's coordinates between the two halves. It is enough to cut the input vertex at position two. The simple static bound counts the repeatedly used edge at every stage.

For differentiable layers one can also hold the shared summary fixed at the actual evaluation value. Write the layer derivative as \(A_\ell+U_\ell V_\ell\), where \(A_\ell\) is the local dependency derivative and the second term is the chain derivative through the \(k_\ell\)-dimensional summary. A telescoping formula shows the full derivative differs from \(A_L\cdots A_1\) by rank at most \(\sum_\ell k_\ell\). This gives a second upper bound on the cross block, consisting of the smallest cut of the direct temporal graph plus the sum of global dimensions. It also shows why the full derivative is a block-diagonal matrix plus a low-rank perturbation only in the special case of token-local direct graphs. A pair transport adds genuine off-diagonal direct blocks.

For a contiguous cut in a one-dimensional sequence, if all direct edges have length at most \(R\), there are at most \(R\) crossing disjoint pairs per head in each stage. At fixed head widths, the right side is at most \(\sum_\ell k_\ell+LDR\), with \(D=\sum_h d_h\). A half exchange of source dimension \(ND/2\) cannot approximate uniformly below the sphere radius when that capacity is smaller. A short global receptive field from summaries or long-path connectivity does not change this dimension count. The associated graph bottleneck is related to established over-squashing work. The result here bounds exact cross-derivative rank and uniform recovery of a specified Euclidean transport under a weighted temporal cut. [Alon and Yahav](https://arxiv.org/abs/2006.05205) · [Di Giovanni et al.](https://proceedings.mlr.press/v202/di-giovanni23a.html)

The scope concerns fixed dependency graphs or separators valid uniformly over the input set. A sorted input-dependent matching can switch when the input changes. Its locally constant ordering can be used for a derivative proof on one strict-order region, with the smooth gate dependencies also included. The single observed matching alone is insufficient to cut the global map. The isolation gates can themselves carry information from other tokens, independently of the chosen attention kernel.

### Constructive attainment

Within an enlarged static class that may choose the base angle separately at each pair and stage, a local temporal cut is sharp for achievable cross-block rank. Consider independently switchable registers of equal width \(d\), and take the graph that includes both stay and swap transitions for each paired register. The vertex-capacity-one flow problem gives a maximum family of vertex-disjoint paths, whose count \(p\) equals the minimum cardinality of a separator. For each matching switch a chosen path requests either a stay (angle zero) or a swap (angle \(\pi/2\)). If two paths use the same switch, vertex-disjointness forces the same request for both. Otherwise they would enter distinct inputs and exit at the same output. Use the requested angles and choose zero at unused switches. This realizes all selected paths by exact signed coordinate transfers. As a result at least \(dp\) units of cross derivative rank are attained, and the cut bound shows equality. Every stage is orthogonal with determinant \(+1\). This proves existence of some full transfer between the source and receiver sets when the cut permits it. Choosing a particular prescribed bijection is a separate routing problem.

The additive role of shared summaries is also attainable in simple invertible examples. Use disjoint scalar source/receiver pairs and quarter-turn \(r\) pairs on the direct graph. For a disjoint additional \(k\) pairs broadcast their \(k\) source values and use the reversible shear \(y_A=x_A+x_B,\ y_B=x_B\). Distinct pairs give direct-sum maps with determinant one. The receiver block has rank \(r+k\), exactly the sum of direct and transcript dimensions. This example attains rank, while the shear target differs from a two-sided quarter-turn for the shared channels.

The current [paired rotation](paired_token_rotation.md) has per-head base angles and its attainable cuts can be smaller than the enlarged per-edge switch class. Its highest-bit pairing at power-of-two length is one exact full-capacity case within the implemented class. Setting the contextual readout to zero and the base angle to \(\pi/2\) sends all the source-half features across the cut in one step. The necessary direct graph is large enough even when the shared summary dimension is zero. At a fixed set of parameters, genuine contextuality may coexist with full cross rank locally by continuity near that witness. Contextual derivatives can cancel direct terms elsewhere. No general rank lower bound follows from computing a nonzero contextual angle.

## Spectral summary check at wide, tall and deficient states

For the mathematical spectral layer, put \(g_a(s)=\sqrt{a+(1-a)/(1+s)}\) for \(a>0\). Functional calculus gives

\[
F(X)=Xg_a(X^\top X)=g_a(XX^\top)X.
\]

For each positive singular value both products scale by the same \(g_a\). Null singular spaces give no contribution, and \(g_a\) is analytic near the nonnegative axis with \(g_a(0)=1\). The right factor therefore supplies a valid \(D(D+1)/2\)-dimensional common summary for tall and wide matrices and at every singular rank. The inverse scalar squared-radius map has strictly positive derivative even at zero, giving the same smooth spectral interpretation for the inverse right factor. A fixed length normalization only changes the scale in the Gram argument. These are exact maps. Distinct finite-precision implementations can disagree on nearly singular spectra as reported in the [backend audit](gram_spectral_backend.md).

At a wide shape the right factor lies on a lower-dimensional Gram image. A dimension count for one smooth rank stratum does not supply a single global Euclidean chart across all rank changes. Local derivative bounds can instead use the actual Gram differential below.

For disjoint source and receiver row sets \(B,A\), differentiation of the right-factor representation gives

\[
D_BF_A[H_B]
=
X_A\,Dg_a(X^\top X)[X_B^\top H_B+H_B^\top X_B].
\]

If \(r_B=\operatorname{rank}X_B\), the image of the Gram differential is the symmetric matrices with vanishing \(\ker(X_B)\)-to-\(\ker(X_B)\) block. To see the reverse inclusion, express \(X_B\) in a row-space basis as \((G,0)\), with \(G\) full column rank. Then \(G^\top H_B\) can be arbitrary in its nonzero block, and symmetrization reaches every allowed block pattern. Its dimension is \(r_BD-r_B(r_B-1)/2\). The same dimension with \(r_A\) is the rank of the map \(S\mapsto X_A S\) on symmetric \(S\), since its kernel consists of symmetric matrices supported on \(\ker X_A\). Thus the cross-block rank is at most the smaller of these two numbers. The bound includes cases in which either set has zero rows and so contributes zero cross rank. In the exact wide execution, the thin eigensolve or SVD avoids computing the large right factor. That numerical shortcut changes no rank claim.

The smaller left factor \(g_a(XX^\top)\) at wide shapes is not a token-local summary by itself. Take \(N=2\), receiver row \(x=e_1\) and source row \(y=e_1+e_2\) in \(\mathbb R^D\), with \(D\ge6\). A source perturbation \(h\) perpendicular to both rows fixes \(XX^\top\) to first order. Yet the receiver derivative is \(g_a(XX^\top)_{12}h\). This coefficient is nonzero for \(a\ne1\), since \(g_a\) is strictly monotone and the two by two Gram has distinct eigenvalues and a nonzero off-diagonal entry. Thus the cross rank is at least \(D-2>3\), whereas the left Gram contains only three scalars. The left algorithm mixes source values explicitly when multiplying by \(X\).

In fact the receiver block in this example is full rank for \(a\ne1\) sufficiently close to one. Write \(S=XX^\top\). The expansion \(g_a(S)=I+\tfrac12(a-1)S(I+S)^{-1}+O((a-1)^2)\) is smooth in both \(X\) and \(a\). For \(y=(u,v)\) in the first two coordinates, the corresponding left-factor first-order output correction before the factor \((a-1)/2\) is \((1+u^2+v^2,uv)/(2+u^2+2v^2)\). At \(u=v=1\) its derivative in that plane is

\[
\frac1{25}\begin{pmatrix}4&-2\\3&1\end{pmatrix},
\]

while the perpendicular block is \((1/5)I\). Both are invertible, so the full block is invertible for sufficiently small nonzero \(a-1\).

## Independent proof and implementation checks

The [paired rotation](paired_token_rotation.md) preserves the full feature Gram in each pair and head. Holding a pair/head norm \(R=\|W\|_F\), differentiation gives a uniform operator bound of two for \(a=\operatorname{diag}(W^\top W)/(1+R^2)\). The angle derivative gains a factor \(R\) in the output, which the damping controls since \(R/\sqrt{1+R^2}\le1\) and \(R^2/(1+R^2)^{3/2}\le1\). For a context Lipschitz bound \(L_c\) and magnitude bound \(c_{\max}\), a conservative forward and inverse bound is \(1+2L_c+c_{\max}\). The inverse uses the same invariant descriptors, and changing the angle sign does not change the norm estimate. The full determinant proof by recoverable actions is valid at degenerate pair Grams, since no coordinate chart or inversion of a Gram is involved. At half exchange the learned base angle parametrization admits \(\pi/2\) exactly in real arithmetic.

An independent CPU FP64 full-Jacobian probe for the wide \(N=2\) example at \(a=1.5\) found cross rank \(D\) for \(D=6,8,16\), for the direct SVD, QR-SVD, Gram, and Rayleigh Gram backends. On the perpendicular blocks the numerical discrepancy from the explicit scalar multiple of identity was at most \(1.12\times10^{-16}\). Tall or deficient probes with \((N,D)=(8,2),(4,6),(3,8)\) had rank/cap \(3/3,6/6,0/0\); their right-factor parity error was at most \(3.11\times10^{-15}\). Finally, for \(N=16,D=4,H=2\) with contextual readout zero, the highest-bit paired-rotation cross block was exactly the negative 32-dimensional identity at reported FP64 precision. These are finite checks of the chart, critical wide counterexample and constructive cut claim. The general theorems use the arguments above.

An independent combinatorial check sampled 40 schedules with six scalar registers and three matching stages. It enumerated all \(2^9\) switch assignments for each schedule and compared maximum source-to-receiver rank with the split-vertex maximum flow. The counts agreed in every case.
