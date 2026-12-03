# Learning a recoverable diagonal metric

Use the [signed pair incidence](pair_metric_cycle_phase.md) with \(m\ge2\) groups. Let \(v_g=(\tau^2+\|x_g\|^2/2)^{-1}\) be the reference weight of pair \(g\). Use \(v\) in the softened Cartesian character and the original angular guard. For allocation only, set \(w_g=v_g\exp(h_g(r))\), where \(r\) is the collection of plane radii, \(h\) is smooth in Cartesian states, \(\|h\|_\infty\le M\), and \(\|Dh\|_{\mathrm{op}}\le L_h\) uniformly in sequence length. Write \(a_i=v_i+v_{i-1}\), \(b_i=w_i+w_{i-1}\) and \(H_i=a_i/(\sqrt2(a_i+\mu))\).

## Exact maps

The implementation predicts \(h\) from bounded squared radius descriptors, static position features and signed factored attention. Each \(w_g\) is shared by the two planes in its pair. The diagonal Gram \(C=KWK^\top=2\operatorname{diag}(b)\) therefore persists for every learned metric and every state. The rotation angles are \(B\delta\), where \(B=WK^\top C^{-1}\) and \(\delta\) is the original guarded quotient update. The two ratios in each row of the lifted update are evaluated as exponentials of log-weight differences.

The allocation keeps all radii fixed, so the inverse recomputes both \(h\) and the original center and guard from the output. The right inverse still satisfies \(KB=I\). Reversing the circle center gives exactly the inverse \(\delta\), with the same \(B\). Softened Cartesian formulas extend both compositions over zero radii. Keeping the guard and soft phase products tied to \(v\) gives the same one-layer quotient map and the same full logdet for every \(h\) at identical center parameters. Mixing with the complementary layout changes the joint conditional density, as the earlier [likelihood separation](changed_layout_cycle_density.md) describes.

## Uniform Cartesian derivative bounds

On positive radii, \(\|R W^{1/2}\|\le\sqrt{2e^M}\), where \(R\) is the diagonal matrix of plane radii. For the \(B D\delta\) term, \(W^{1/2}K^\top C^{-1/2}\) has orthonormal columns and \(b_i\ge e^{-M}a_i\). The reference angular derivative bound gives

\[
\|RB\,D\delta\|\le \sqrt{2e^M}\,\|C^{-1/2}D\delta\|
\le \sqrt2\,e^M\,\|(2\operatorname{diag}a)^{-1/2}D\delta\|.
\]

The final reference term is uniformly bounded in length by the guard and radius-only center bounds. For the metric derivative use

\[
D B[u] = (I-BK)\operatorname{diag}(D\log w[u]) B,
\qquad
\|D\log w\|\le \sqrt2/\tau+L_h
\]

in grouped coordinates. Conjugating \(I-BK\) by \(W^{-1/2}\) gives an orthogonal projector. If the center magnitude is at most \(\rho<1\), the softened character magnitude is at most one, and \(|\delta_i|\le A_\rho H_i\) for \(A_\rho=2\rho/(1-\rho)\). Consequently

\[
\max_i\frac{|\delta_i|}{b_i}\le\frac{A_\rho e^M}{\sqrt2\,\mu}.
\]

Each pair component of \(B\delta\) is bounded by a fixed constant times \(w_g\) via the two ratio formulas. After multiplication by \(w_g^{-1/2}\), this is bounded uniformly because \(\sqrt{w_g}\le e^{M/2}/\tau\). Thus the metric derivative term after multiplication by \(R\) is uniformly bounded as well. The same calculation applies with centers negated. Adding the Euclidean direct rotation term and extending by continuity gives finite global Cartesian bounds for both directions, at fixed weights and guards.

For the implemented controller a fixed-width bounded key/value moment has derivative of order \(m^{-1/2}\) from the Frobenius norm of the token fields into its small broadcast statistic. Broadcasting it to \(m\) recipients has norm \(\sqrt m\). The local normalized query derivative and the inverse of the attention denominator are uniformly bounded. Positional features have no derivative in the Cartesian state. The bounded linear and scalar operations therefore meet the stated \(L_h\) hypothesis. Each direction has linear work in plane count at fixed widths, and the attention reductions have logarithmic parallel depth in that count.

## Matched interventions

The joint and pooled controllers share parameter counts and positional descriptors. The pooled controller broadcasts one common attended value, but its final nonlinear readout combines that value with each local descriptor. It can in principle use multiple labeled global summaries. The exchange control uses the same pooled structure and ties the position descriptors in the first two quarters, making its receiver metrics invariant to their simultaneous swap if the quarters have equal size. The local control sees only its own pair and static position when predicting a metric. The angular-center controls are separate from the metric readout.

The role-separated controller forms a separate key/value moment for each of the first two quarter blocks. Query normalization and the positive attention denominators still yield bounded derivatives. The source group sizes are comparable to the complete pair count, so the two broadcast moment bounds remain independent of length. This variant omits the within-quarter sinusoidal positions from its metric features. With tied donor descriptors and an average of the two role outputs, the exchange control remains invariant under swapping the donor banks. The labeled pooled controller keeps both output vectors and is outside that symmetry restriction.

[Implementation](../../src/candidates/contextual_pair_metric.py)
