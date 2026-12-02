# Joint banded pair-polar transport

## Formulation and exact inverse

Fix a matching of the \(N\) rows and an orthogonal decomposition of the feature coordinates into \(k\) bands of dimensions \(d_b\ge2\), with \(\sum_b d_b=D\). At pair \(i\) and band \(b\), write \(X_{ib}\in\mathbb R^{2\times d_b}\). For regular local Gram matrices use the [pair-polar coordinates](pair_polar_transport.md)

\[
X_{ib}=G(t_{ib})^{1/2}U_{ib},\quad
U_{ib}U_{ib}^T=I_2,\quad
t_{ib}=(a_{ib},b_{ib},c_{ib}).
\]

Take the same compact \(C^1\) cutoff \(\gamma_{ib}=\prod_j\chi_j(t_{ibj})\), which is constant on each scalar movement interval and zero outside a wider regular box. Define the pair signature by concatenation,

\[
S_i=\bigoplus_{b=1}^{k}(\gamma_{ib}U_{ib},\gamma_{ib}).
\]

A band of zero guard contributes zeros, including on an open neighborhood of its rank-deficient locus. A jointly conditioned attention map over all \(S_i\) produces one context \(C_i\in\mathbb R^{Hw}\) for each pair. A readout supplies separate bounded-slope spline tables \(g_{ibj}\) for all \(3k\) chart coordinates in that pair. Each table carries its local gate \(\gamma_{ib}\), is identity outside the corresponding movement interval, and maps the interval onto itself. Output \(Y_{ib}=G(t'_{ib})^{1/2}U_{ib}\) with \(t'_{ibj}=g_{ibj}(t_{ibj})\). When the local chart is unavailable or the guard vanishes the band is left unchanged.

The local polar frame \(U_{ib}\) is preserved. Each scalar coordinate stays inside the same movement interval or is unchanged outside it, so every \(\chi_j\) and consequently \(\gamma_{ib}\) are preserved. Recomputing each output pair signature therefore recovers all spline tables exactly, using the same parameters in both directions. Each scalar inverse is the increasing solution of a quadratic. The scalar coordinates, bands and pairs require no inversion order. Outside regular support the identity and the zero signature handle singular bands without imposing a condition on other bands in the same pair. The group count and feature decomposition are known architecture parameters. No activation cache is needed.

## Full ambient determinant

In the product polar chart, frame and inactive-coordinate outputs are identity. Active scalar coordinates have zero derivative through each \(\chi_j\), including at the support boundaries. The remaining active-to-active derivative is diagonal with entries \(g'_{ibj}(t_{ibj})\) at fixed table. Cross-band and cross-pair table derivatives enter only in the off-diagonal block from the invariant variables. Each product-chart volume density contributes a factor proportional to \(\exp(d_b(a+b))\operatorname{sech}^{d_b-1}c\). Thus the forward log-determinant is

\[
\sum_{i,b}\left[
d_b(\Delta a_{ib}+\Delta b_{ib})
-(d_b-1)\log \frac{\cosh(c'_{ib})}{\cosh(c_{ib})}
+\sum_{j=1}^3 \log g'_{ibj}(t_{ibj})\right].
\]

Zero-guard bands contribute zero. The same formula with reversed chart displacement and inverse scalar derivatives gives the inverse. The product map and inverse are globally \(C^1\). On a regular compact box the chart and its inverse are smooth. At the outer guard boundary the guard and its first derivative vanish, which also removes that band's dependence as a context source. A rank-deficient band lies in the interior of the zero-guard region. The scalar tables are jointly \(C^1\) in coordinate and parameters, including at the knots, from the [bounded quadratic construction](grouped_quadratic_fibre.md).

## Remote rank, a tight witness, and invariants

Fix distinct pairs \(i,j\) and a regular interior input. In pair \(i\), a perturbation from \(j\) can act only through \(C_i\) and the active receiver chart coordinates. Let \(r_i\) be the number of these receiver coordinates with positive guard and with input inside the open movement support. Let \(s_j=\operatorname{rank} DS_j\) on pair \(j\). The chain rule gives the structural bound

\[
\operatorname{rank} D_{X_j}F_i\le\min(r_i,Hw,s_j).
\]

An active donor band on the guard plateau has \(s_{jb}=2d_b-3\), the dimension of its row Stiefel manifold. If \(d\gamma_{jb}\) is nonzero, its signature rank increases by one. Indeed \(d(\gamma U,\gamma)=(\gamma\,dU+U\,d\gamma,d\gamma)\) is injective on the independent frame and guard differentials for \(\gamma>0\). Outside guard support the signature derivative is zero. In particular with all bands on the plateau,

\[
\operatorname{rank} D_{X_j}F_i\le\min(3k,Hw,2D-3k).
\]

This improves the rank-three ceiling of one band but has a dimension tradeoff. When every band has width two, each donor band on the plateau has only one visible frame direction. Even with many output coordinates the plateau donor rank is then at most \(k\).

For \(d_b\ge3\) and \(Hw\ge3k\), rank \(3k\) is attainable with all guards on the plateau. Put both pairs at \(U_{ib}=[e_1^T;e_2^T]\) and \(t_{ib}=0\). In each donor band, \(U_{1,2},U_{1,3},U_{2,3}\) are three independent tangent linear observations there. Choose Q and K constant and use distinct value channels for these observations across bands, through a tanh with nonzero derivative at zero. Let the readout for each receiver chart coordinate vary only the slope pair at input knots \(\pm 1/2\), in opposite directions, for four-bin normalized tables. The induced spline displacement at zero has a nonzero derivative in the readout direction, because it integrates the positive left slope perturbation on \([-1,0]\) and the compensating negative perturbation is to the right of zero. Assigning the observations to receiver bands by a cyclic band permutation gives a \(3k\)-dimensional remote chart derivative with genuine cross-band dependence. The Cartesian reconstruction at fixed receiver frame is injective in the Gram coordinates, so the ambient derivative maintains rank \(3k\). For width-two donor bands, selecting \(U_{1,2}\) alone yields the plateau ceiling \(k\).

Each band preserves its own pair row span, rank, polar frame and guard. Different bands can have different two-by-two left actions. This can change the full pair row span. For instance \((e_1,e_1)\) and \((e_2,e_2)\) in two bands start in the diagonal subspace of the band sum. A change of only the first row norm in the first band moves it outside that subspace. An unbanded pair-polar layer, or any pure unbanded stack even with different token matchings, preserves the overall feature row span. A product of independent band-polar layers can change that span but cannot realize the witnessed cross-band derivative. The joint construction has both properties.

## Scaling and conditioning tradeoff

For fixed guard boxes the per-band ambient-to-chart and reconstruction derivatives on support have uniform bounds from observable row norms, the correlation margin, and the two-by-two root. These bounds are independent of \(d_b\) in Frobenius norm. Direct sums over disjoint pairs and bands preserve the bound in Frobenius norm. Input and output transition regions use the same zero derivatives of their compact guards, so the bounds also apply where some bands are inactive.

The positive factored attention has a derivative operator bound independent of pair count. This follows by bounding its key-value mean moment derivative by \(O(P^{-1/2})\) in the Frobenius norm, cancelling the \(\sqrt P\) size when multiplied into \(P\) queries. Its denominator is bounded below by \(w/4\). At fixed \(H,w\), the bounded Q/K/V projection has an operator bound independent of its input signature width, since each weight row has Euclidean norm at most one. For \(K\) spline bins, the bounded table readout has \(3k(K-1)\) rows of norm at most one and hence operator norm at most \(\sqrt{3k(K-1)}\). Positive scalar slope margins bound both inverse and forward responses to table perturbations. Combining these estimates yields valid upper bounds on ambient derivative norms of both directions of the form \(C(1+\sqrt{k})\) at fixed \(H,w,K\), with \(C\) independent of number of pairs, input magnitude and band width. Growing \(Hw\) to exploit the maximum possible rank changes the setting of that bound.

The \(\sqrt{k}\) growth is possible even with one value channel. In width-three bands select the same vanishing tangent entry \(U_{1,2}\) from every donor band, with equally weighted input entries and projection normalization \(1/\sqrt{7k}\). At two identical reference frames, take a unit donor perturbation with equal components over bands. The derivative of the shared value response is a nonzero constant independent of \(k\). Map that response to the same spline slope contrast in every receiver band. The receiving corrections lie in disjoint feature blocks and have equal nonzero norm, so the remote operator norm grows exactly as a constant times \(\sqrt{k}\). This is a lower bound on worst-case sensitivity and does not by itself give a matching lower bound for the full inverse condition number. Multiplying the readout by \(1/\sqrt{k}\) would remove this particular worst-case growth but change the amplitude budget. The implemented model retains the original bounded readout convention.

For independent isotropic Gaussian input rows, row norm and normalized row directions are independent. In each band the norm has the usual \(\chi_{d_b}\) law and squared directional correlation has distribution \(G_1^2/(G_1^2+\cdots+G_{d_b}^2)\) for independent standard Gaussians. Decreasing the band width tends to increase the directional correlation magnitude, reducing the fraction inside a fixed correlation guard. The log-norm occupancy can move in the opposite direction if a wide unbanded norm lies above its radial interval. The net occupancy and conditioning depend on the data and configured guard box.

With \(P\) pairs, chart work is \(O(PD)\) and table setup is \(O(PkK)\). The shared controller uses \(O(PHw[2D+k+p+3k(K-1)]+PHw^2)\) work, for \(p\) optional positional coordinates. No \(P\times P\) matrix is formed. Equal contiguous bands are batched in the implementation. Unequal widths obey the same mathematics but would need separate tensor layouts. Fixed feature partitioning is familiar in normalizing flows. The distinction here is simultaneous modification of the product Gram charts under a common output-recoverable descriptor, and the resulting remote rank bounds and witnesses. The literature search did not establish broad novelty. [Original Glow construction](https://arxiv.org/abs/1807.03039)

## Reproducible checks

Run `python -m experiments.banded_pair_polar_checks`. The [saved CPU audit](../../experiments/results/banded_pair_polar_checks.json) covers both inverse compositions and full FP64 Jacobian determinants on eight cases, including active and singular bands in the same pair. The largest relative reconstruction error is \(2.72\times10^{-16}\), the largest full determinant discrepancy is \(3.52\times10^{-15}\), and one-band parity agrees elementwise with the unbanded implementation. The audit verifies rank 3/6/9 for one/two/three width-three bands, rank two for two width-two bands at plateau, and the \(\sqrt{k}\) fanout at \(k=1,2,4,8\). The witness changing ambient row span had relative defect 0.0358. This argument and the original pair-polar proof are conventional proofs. The finite tests do not certify every possible input.

## Cross-band teacher experiment

The independent teacher constructs two width-three band charts per pair. Its chart movement is a fixed symmetric quadratic bump plus a gain proportional to a sequence-wide mean of observable entries of the other band's polar frame. It uses no candidate attention or scalar table code. The receiver band in either direction obtains the same donor frames and guards after reconstruction, so the exact scalar bump inverses apply. The teacher's independent FP64 audit includes both inverse compositions and full ambient determinants with maximum error \(3.17\times10^{-15}\). Held-out output motion is nonzero in both bands, with mean bandwise RMS values near 0.0157 and 0.0162.

For each of three seeds use 1,024 random length-eight training sequences, 165 AdamW updates on the same batches of size 40, and forward state and logdet loss normalized by the corresponding identity error. Evaluation uses 256 held-out inputs and independently sampled inverse inputs at lengths eight and 16. The jointly conditioned model and unbanded pair-polar control each use 774 parameters, with different head shapes. The independent two-band control uses 810 parameters and restricts each band’s conditioning to itself. These are geometry and context controls for a designed teacher.

In the order joint, unbanded, independent, length-eight forward relative MSE was 0.3411, 0.7279 and 0.7947. Independent inverse relative MSE was 0.3182, 0.7307 and 0.7584. Forward logdet RMSE per token was 0.02807, 0.03991 and 0.05530. At length 16 the forward state errors were 0.2630, 0.7800 and 0.6225. The joint model improved state fit over both controls for all three seeds. Orthogonally projecting both teacher output rows onto each original full pair row span gives a pointwise lower bound on squared reconstruction loss for an unbanded layer. Its mean identity-normalized length-eight value is 0.5469, above the joint model's 0.3411. This bound applies to each single unbanded layer with this pairing.

The donor intervention negates both rows of the second band of the last pair, keeping that band's Gram matrix and guard unchanged. Score the response in the first band of the first pair. The independent model must predict zero response because it sees identical first-band inputs. The measured intervention error relative to that zero response was 0.3744 for joint, 0.4631 for unbanded and 1.0 for independent. The teacher's receiver RMS was 0.0140 and the joint model's was 0.00592, so the learned intervention still underreacted. This demonstrates trainability on a task requiring a cross-band mechanism and outputs outside the unbanded pair span. It does not isolate a contribution from varying queries, since the teacher uses a mean donor signal, or establish density-estimation performance.

Run `python -m experiments.stage_b_banded_pair_polar`. [Settings, audits, raw fits and aggregate results](../../experiments/results/stage_b_banded_pair_polar_v1.json)
