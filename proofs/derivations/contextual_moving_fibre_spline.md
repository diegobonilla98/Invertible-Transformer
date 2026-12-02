# Noncausal attention on moving fibres with invariant tail damping

## Construction and hypotheses

Let \(N\geq1\), \(D\geq1\), and \(X=[z,W]\in\mathbb R^{N\times D}\) with columns \(W_j\), \(1\leq j<D\). Write \(l=\|z\|_2\). For \(z\ne0\), define

\[
u=z/l,\qquad b_j=u^TW_j,\qquad r_j=W_j-u b_j,\qquad
\nu_j=(|b_j|-B)_+^2,\qquad
\widehat r_j=\frac{r_j}{\sqrt{1+\|r_j\|^2+\nu_j}},\qquad
\lambda_j=\frac{l^2}{1+l^2+\|r_j\|^2}.
\]

Here \(B>0\) is the spline tail boundary, the bin count is at least two, and attention has \(H\geq1\) heads of width \(w\geq1\). All parameter entries are finite reals. An optional deterministic positional vector \(\pi_i\) is bounded and independent of the input. Set \(s_i=(u_i,\widehat r_{i1},\ldots,\widehat r_{i,D-1},\pi_i)\). Each head applies affine projections to \(s_i\) and produces \(Q_i,K_i\in(1/2,3/2)^w\) by \(1+\tfrac12\tanh\), and \(V_i\in(-1,1)^w\) by \(\tanh\). The effective projection matrices are \(\tanh(A)/\sqrt{d_\text{in}}\) and effective biases \(\tanh(c)\). With products per head, let

\[
M=K^TV/N,\qquad m=K^T\mathbf1/N,\qquad A_i=\frac{Q_iM}{Q_im},\qquad
\omega_{ij}=u_i^2+\widehat r_{ij}^2,\qquad
c_j^{(h)}=\frac{\sum_i\omega_{ij}A_i}{\sum_i\omega_{ij}}.
\]

Concatenate \(c_j^{(h)}\) over heads. A bounded linear readout of this vector adds to the per-feature base width, height and inner-slope logits. As in the [base moving-fibre spline](moving_fibre_spline.md), bound the width and height logits by a scaled tanh, and the inner log-slopes by another scaled tanh, before multiplying them all by \(\lambda_j\). The softmax bin fractions have a positive uniform floor and fixed endpoint knots \(\pm B\). The exponential of the effective inner log-slopes gives positive slopes, with unit endpoint slopes. Write \(g_j\) for the resulting scalar monotone rational-quadratic spline with identity tails. The scalar mapping has the analytical inverse from neural spline flows. [Durkan et al., Neural Spline Flows](https://papers.neurips.cc/paper_files/paper/2019/hash/7ac71d433f282034e088473244df8c02-Abstract.html)

Let \(a=\exp(A_0\tanh\theta)>0\) with fixed \(A_0>0\). Use

\[
f_a(l)=l\sqrt{\frac{1+a l^2}{1+l^2}},\qquad
F(z,W)=\big(f_a(l)u,\;[r_j+u g_j(b_j)]_j\big)\quad(l>0),\qquad
F(0,W)=(0,W).
\]

## Theorem 1. Invariants and direct global inverse

For all parameters, the map is bijective. Both directions use the same context parameters, can be computed without cached activations, and perform all companion spline operations in parallel.

The probe direction \(u\) is invariant because \(f_a(l)>0\) if \(l>0\). The residual \(r_j\) is invariant by orthogonal projection onto \(u^\perp\). The tail quantity \(\nu_j\) is invariant because \(g_j([-B,B])=[-B,B]\) and \(g_j(b)=b\) for \(|b|>B\). Thus every attention signature, query, key, value, head context and readout is the same when evaluated on either endpoint. At the output, recover \(u,r_j,\nu_j\) directly. If \(s=\|z'\|^2\), obtain original \(t=l^2\) as the nonnegative solution of \(a t^2+(1-s)t-s=0\). The proof of positivity and smoothness of the probe map is given in the base construction. Compute \(\lambda_j\) using this recovered \(l\) and \(r_j\). Apply the analytical inverse \(b_j=g_j^{-1}(u^TW'_j)\) for all companions simultaneously. If \(z'=0\), the inverse is identity on that stratum. The two formulas compose in both orders, since they use the same \(u,r_j,\nu_j,l\) and the same conditional spline.

## Theorem 2. Full determinant and global regularity

The ambient map is an orientation-preserving \(C^1\) diffeomorphism. The exact log-determinant for \(l>0\) is

\[
(N-1)\log[f_a(l)/l]+\log f'_a(l)+\sum_j\log g'_j(b_j),
\]

where each scalar derivative holds its table fixed. At \(l=0\) the determinant is one. Forward and inverse have globally bounded derivatives with constants depending on \(B,D,H,w\), bin count and \(A_0\) but independent of \(X,N\) and raw parameters.

For the determinant, the probe output depends only on \(z\). At fixed \(z\ne0\) use the orthonormal splitting of each companion into \(r_j\in u^\perp\) and \(b_j\in\mathbb R\). Residual rows are identity and can be put first. In the remaining coefficient Jacobian, place indices \(\{j:|b_j|>B\}\) first. Those output coefficients are identity. For every other index \(\nu_j=0\) and \(\partial_{b_j}\nu_j=0\) on the interval and at its boundary. Hence only tail input coefficients can influence the attention table through their \(b_j\), and the derivative on the remaining diagonal block is \(\operatorname{diag}(g'_j)\). This triangular argument includes derivatives through the attention and moving split. The \(z\) block is radial, with angular eigenvalue \(f_a(l)/l\) of multiplicity \(N-1\) and radial eigenvalue \(f'_a(l)\). The determinant follows, including tail boundaries because the piecewise-defined \(\nu\) and splines are \(C^1\).

For regularity and conditioning, use the Euclidean or Frobenius norm. Each derivative below is a linear map of perturbations \((\delta z,\delta W)\). First \(\|Du\|\le1/l\), and

\[
\delta b_j=u^T\delta W_j+\delta u^T r_j,\qquad
\delta r_j=(I-uu^T)\delta W_j-b_j\delta u-u(\delta u^Tr_j).
\]

Set \(d_j=\sqrt{1+\|r_j\|^2+\nu_j}\). Because \(|b_j|\le B+\sqrt{\nu_j}\) and \(|\nu'_j(b_j)|\le2\sqrt{\nu_j}\),

\[
\|\delta\widehat r_j\|\le
2\frac{\|\delta r_j\|}{d_j}+\frac{|\delta b_j|}{d_j}
\le C_B(\|\delta W_j\|+\|\delta z\|/l).
\]

Here \(\|r_j\|/d_j\le1\) and \(|b_j|/d_j\le B+1\). This estimate holds at a tail boundary. It controls arbitrary inactive along-probe amplitudes in other companions, including those with nearly zero residual.

The attention map \(S\mapsto A\) has a derivative operator bound independent of \(N\). Indeed, \(Q_i m\ge w/4\), \(\|M\|=O(1)\), and a perturbation of \(K,V\) obeys \(\|\delta M\|_F\le C(\|\delta K\|_F+\|\delta V\|_F)/\sqrt N\) by the product rule and \(\|K\|_F,\|V\|_F=O(\sqrt N)\). Likewise \(\|\delta m\|\le\|\delta K\|_F/\sqrt N\). Multiplying these perturbations by \(Q\) costs at most \(O(\sqrt N)\), while the terms through \(\delta Q\) carry bounded \(M,m\). Apply the quotient rule with the uniform denominator lower bound and the bound \(|A_{ik}|\le1\) from positive attention weights. Bounded affine projections and tanh give the claim for \(S\). The weighted readout has \(1\le\sum_i\omega_{ij}\le2\), and

\[
\sum_i|\delta\omega_{ij}|\le2\|\delta u\|+2\|\delta\widehat r_j\|.
\]

The derivative through \(A\) is bounded by the Frobenius–Euclidean Cauchy–Schwarz inequality because the normalized weight vector has Euclidean norm at most one. The derivative through weights is bounded by their \(\ell^1\) derivative times the uniform bound on \(A_i\). Thus the context satisfies \(\|\delta c_j\|\le C(\|\delta W\|_F+\|\delta z\|/l)\). The mean-query control also satisfies this estimate since reducing by the mean and broadcasting preserves the derivative scaling.

On an active spline write \(\Delta_j=g_j(b_j)-b_j\). There is a constant \(C\) such that

\[
|\Delta_j|+|\partial_{b_j}\Delta_j|+\|\partial_{c_j}\Delta_j\|\le C\lambda_j,
\qquad |\partial_{\lambda_j}\Delta_j|\le C.
\]

The compact ranges of effective logits and slopes give uniformly positive knot gaps, positive lower bounds for the rational denominator and derivative, and bounded piecewise derivatives in all table coordinates. At an interior knot both sides match value and input derivative. Differentiating those matching values along the moving knot shows that the two parameter derivatives match too. At \(\lambda=0\) the spline is identity. The displacement and derivative formulas have numerators proportional to differences of widths/heights or distances of slopes and secants from one. These differences are \(O(\lambda)\) uniformly over all bins. Differentiation with respect to the context gives the additional \(\lambda\) from its explicit factor on the effective logits. The same estimates for inverse displacement follow from \(g'_j\ge c>0\) and implicit differentiation, or by the closed scalar inverse formula.

In an active spline \(|b_j|\le B\). Let \(E=1+l^2+\|r_j\|^2\). Then

\[
|\delta\lambda_j|\le \frac{2l(1+\|r_j\|^2)}{E^2}\|\delta z\| +
\frac{2l^2\|r_j\|}{E^2}\left(\|\delta W_j\|+(B+\|r_j\|)\|\delta z\|/l\right).
\]

All coefficients are uniformly bounded. Each tends to zero as \(l\to0\) on bounded sets of \(W\). Also \(\lambda_j/l=l/E\le1/2\) and \(\lambda_j\|r_j\|/l=l\|r_j\|/E\le1/2\). The derivative of the companion correction \(u\Delta_j\) is therefore uniformly bounded by the product and chain rules, including dependence through \(b_j,c_j,\lambda_j\). It vanishes when \(l\to0\) on bounded sets, because \(\lambda_j/l=O(l)\), \(\lambda_j=O(l^2)\), and the displayed bound is \(O(l)\) there. The correction itself is \(O(l^2)\). On the open tails the correction and its first derivatives vanish, and the matching endpoint derivatives extend that to the tail boundary. The radial block deviates from identity by \(O(l^3)\) in values and \(O(l^2)\) in its derivative. Hence \(DF(0,W)=I\) and the derivative is continuous. For the inverse, radial inversion is uniformly bi-Lipschitz with \(\|z'\|/l\) bounded above and below. The same argument applies with \(l=f_a^{-1}(\|z'\|)\) in the gates and with \(g_j^{-1}\) in each companion, using the inverse displacement bounds. This gives bounds on \(\sup\|DF\|\) and \(\sup\|DF^{-1}\|\). Integration on straight segments proves global bi-Lipschitzness.

## Why damping uses the identity tails

The apparently simpler permissible invariant \(r_j/\sqrt{1+\|r_j\|^2}\) alone does not give a global derivative bound for general conditioners. At \(u=e_1, l=1, W_1=R e_1\), this invariant is zero and its derivative under \(\delta z=e_2\) is \(-R e_2\), however large \(R\) is. This companion is outside the spline support, but some other companion can have an interior coefficient and a fixed positive gate. For a conditioner with a nonzero derivative from the nuisance residual to that active scalar displacement, the output derivative there grows linearly with \(R\). A bounded conditioner output does not control this derivative. Including \(\nu_1=(R-B)^2\) divides this perturbation by \(\sqrt{1+(R-B)^2}\), while leaving it independently recoverable from the output. This mechanism generalizes to other \(C^1\) scalar diffeomorphisms with common identity tails and parameter derivatives vanishing at the unwarped gate.

## Complexity, interaction and limitations

Factored attention uses the standard associativity of positive-kernel linear attention. Forming \(M,m\) and computing and pooling all queries requires \(O(HN(w^2+Dw))\) work. Input projections add \(O(HNDw)\). Per-feature readout and knot preparation use \(O(DHwK+DK)\) for \(K\) bins. Bin selection is \(O(D\log K)\) and scalar inversions have constant complexity. The auxiliary memory is \(O(N(D+Hw)+Hw^2+DK)\), without an \(N\times N\) array. Both directions have the same asymptotic cost and all token interactions are unmasked. [Katharopoulos et al., Transformers are RNNs](https://proceedings.mlr.press/v119/katharopoulos20a.html)

Heads share the recoverable statistics but have different projections and readout coefficients. Their outputs jointly select one monotone spline per companion, so invertibility applies to the combined transformation. With no positional vector the map is token-permutation equivariant. Turning on the fixed positional features usually breaks this symmetry while preserving inversion. At nonzero probe the matrix update is right multiplication by an invertible, input-dependent upper triangular feature matrix. It preserves rank and column span and can change feature row span and Gram matrices. Each layer updates companions along only one token direction and preserves all residuals, as well as the probe direction. Composition with invertible feature transformations changes the probe, while a separate span-changing primitive is needed for a stack made solely of these updates and linear feature mixers. The construction provides no universal approximation or density-benchmark result.

The original kernel aggregation and the scalar spline are prior work. The proposed combination is the recoverable tail statistic, feature-indexed query pooling in the moving chart, and an exact determinant with a global conditioning proof despite unbounded inputs and a vanishing probe. Claiming literature novelty for recoverable statistics in general would require a wider search. See also learned moving bases with scalar spline transformations in [SE(3) Equivariant Augmented Coupling Flows](https://papers.neurips.cc/paper_files/paper/2023/hash/fa55eb802a531c8087e225ecf2dcfbca-Abstract-Conference.html).

For any query, source weights have ratio at most three because each entry of \(K_i\) lies in \([1/2,3/2]\) and queries are positive. Thus every normalized source weight is at most \(3/(N+2)\). The construction can distinguish query positions and produce unequal feature contexts, but a single head cannot concentrate strongly on a single source as sequence length grows. Query width one also cancels the query in the normalized attention formula. The mean-query ablation preserves model parameters, replaces all query rows per head by the mean query, and necessarily returns identical pre-readout contexts for every companion. Distinct feature spline logits and gates remain in both models.

## Optional concentration by recoverable source energy

Define \(e_i=u_i^2+\sum_j\widehat r_{ij}^2\) and use \(M=K^T\operatorname{diag}(e)V\), \(m=K^Te\). This replaces the uniform source measure with a contextual probability measure. It is an invariant of the fibre and retains the inverse and determinant theorem. At \(l>0\), \(1\le\sum_i e_i\le D\). Each \(e\)-weighted key sum has lower and upper bounds independent of \(N\), and \(\sum_i|\delta e_i|\le2\|\delta u\|+2\sum_j\|\delta\widehat r_j\|\). These facts give \(\|\delta M\|,\|\delta m\|\le C\|\delta S\|_F\) since all key, query and value entries and their local derivatives are bounded. The attended values then satisfy \(\max_i\|\delta A_i\|\le C\|\delta S\|_F\). Use this supremum bound with the output's normalized nonnegative pooling, which has \(\ell^1\) mass one. Thus the same context derivative bound holds without needing a bound on the derivative from \(S\) to \(A\) in Frobenius norm. The mean-query control uses the \(e\)-weighted average query in this mode and stays uniform across companion features.

The resulting attention can concentrate on a single source when that source carries all geometric energy. If positional features are disabled, zero row padding leaves the function values on all existing rows invariant and the extra rows zero. Indeed the padding changes neither local geometry nor any source or pooling moment. The ambient log-determinant gains one \(\log[f_a(l)/l]\) per extra row because its probe coordinate supplies another angular direction. This exact invariance concerns zero rows, and neither the padding result nor the concentrated-source example implies general sparse routing.

## Reproducible audit

Run `python -m experiments.contextual_moving_fibre_spline_checks`. The independent ambient AD evaluator covers eight FP64 cases, computes both inverse compositions and both full Jacobian determinants, and compares input and parameter derivatives with directional finite differences. It includes a zero probe, an exact spline boundary with simultaneously active and tail coefficients, and aligned inactive nuisance inputs. The audit checks the factored attention against an explicitly formed dense kernel and reverses the query rows while their mean, keys, values and feature weights are held fixed. This distinguishes query-sensitive pooling from the mean-query control. It also checks the zero-readout identity with the original moving-fibre spline, near-zero probe limits, and precision in FP64, FP32, FP16 and BF16 at finite magnitudes. The source-energy subaudit runs another ambient AD comparison and tests exact zero-padding commutation through 4,096 rows. Results are saved in [contextual_moving_fibre_spline_checks.json](../../experiments/results/contextual_moving_fibre_spline_checks.json). The proof is conventional and has no proof-assistant certification. As for the parent moving-fibre construction, finite-precision rounding can erase a bounded correction on a huge ambient component.
