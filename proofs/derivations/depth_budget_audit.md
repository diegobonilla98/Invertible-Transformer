# Independent audit of depth-budgeted pair transport

The uniform real-arithmetic bound holds for the [budgeted flow](../../src/architectures/budgeted_fit.py). The verified factorization also gives a sharper exact form for the pair-rotation singular values. The proof below treats Euclidean Jacobian operator norms, with the Frobenius metric for array-valued states.

## Positive normalized attention

Consider one head of width \(w\) over \(P\ge1\) pairs. Let \(q_i,k_j\in[1/2,3/2]^w\) be the shifted, half-scaled tanh query and key, and \(v_j\in[-1,1]^w\) the tanh value. The preactivations are \(p_q,p_k,p_v\). The output is \(o_i=\sum_j \alpha_{ij}v_j\), where

\[
\alpha_{ij}=\frac{q_i^\top k_j}{\sum_{j'}q_i^\top k_{j'}}.
\]

For each fixed query the positive dot products are between \(\tfrac12\sum_tq_{it}\) and \(\tfrac32\sum_tq_{it}\). Hence \(\alpha_{ij}\le 3/P\). Row sums are one and column sums are at most three. The weight action taking source row arrays to query row arrays has Euclidean norm at most \(\sqrt3\), by weighted Jensen followed by the column-sum bound.

Differentiating a normalized weight shows that the output variation through scores has the form

\[
\sum_j \alpha_{ij}(v_j-o_i)D\log(q_i^\top k_j).
\]

The norm of a dot-product log derivative in either projected query or key is at most \(6/\sqrt w\), and the half-scaled tanh bounds this derivative with respect to the corresponding preactivation by \(3/\sqrt w\). The centered value vector has norm at most \(2\sqrt w\). Thus the query part, key part and value part have operator bounds \(6,\ 6\sqrt3,\ \sqrt3\), respectively. Combining the three estimates on the direct sum of the preactivation arrays gives \(\sqrt{147}\). Separate heads form a direct sum for this step, so the bound is independent of head count. The shared input projection and output readout give a context Lipschitz bound

\[
L_c\le\sqrt{147}\,\|W_{\mathrm{qkv}}\|_F\|W_{\mathrm{out}}\|_F.
\]

Biases and fixed positional features add no input derivative. The output tanh has derivative norm at most one. For one pair, query and key derivatives of the normalized attention actually vanish. With zero pairs the implemented rotation returns identity before any attention calculation.

A smaller sufficient constant for the same kernel is \(C_{\rm att}=\sqrt{3+4c_0^2}\approx2.4882\), with \(c_0=\tfrac53(4-2\sqrt3)\). To prove it, let \(t(q)=\tfrac12-2(q-1)^2\) be the derivative of a query coordinate with respect to its preactivation. The maximum of \(t(q)/q=4-2q-3/(2q)\) is \(4-2\sqrt3\). For any \(w\) numbers in \([m,M]\), the ratio of \(\ell_2\) norm to \(\ell_1\) norm is at most \((M+m)/(2\sqrt{mMw})\). Indeed, \(x^2\le(M+m)x-mM\) on this interval, and maximizing the resulting ratio over the mean gives the bound. Applying it to the coordinate products \(q_{it}k_{jt}\in[1/4,9/4]\) divides the new log derivative bound by \(\sqrt w\) and gives coefficient \(c_0\). Moreover,

\[
\sum_j\alpha_{ij}\|v_j-o_i\|^2
=\sum_j\alpha_{ij}\|v_j\|^2-\|o_i\|^2\le w.
\]

Weighted Cauchy–Schwarz now gives the query, key and value bounds \(c_0,\ \sqrt3c_0,\ \sqrt3\). This estimate need not be optimal. It provides another proved parameter normalization for the same kernel.

## The exact shear in the pair derivative

For a pair/head block \(W\) put \(R=\|W\|_F\) and \(\eta=(1+R^2)^{-1/2}\). The descriptor \(a\) is the vector of squared feature-column norms of \(\eta W\). The derivative of the damped Cartesian vector \(\eta W\) has norm at most \(\eta\). The input-to-descriptor norm is thus at most \(2R/(1+R^2)\le1\), by the block-diagonal derivative of the squared-column norms in the normalized coordinates. This holds at zero. Also,

\[
R\eta\le1,\qquad
R\|D\eta\|=\frac{R^2}{(1+R^2)^{3/2}}\le r_0,\qquad r_0=\frac{2}{3\sqrt3}.
\]

The latter maximum occurs at \(R^2=2\). For \(\theta_i=\beta_i+\delta\eta_i c_i(a)\) with \(|c_i|\le1\), blockwise use of these two estimates gives

\[
\|\operatorname{diag}(R)D\theta\|\le\delta(r_0+L_c).
\]

The scale \(\delta\) depends on the fixed weights and budget, not the input state. Write \(P_\theta\) for the frozen block rotation at the evaluation point and \(T(W)\) for the angle-tangent operator, with angle increment \(\xi_i\) sending block \(i\) to \(\xi_i JW_i\). Then

\[
DF=P_\theta(I+S),\qquad S=T(W)D\theta,\qquad S^2=0.
\]

The last identity follows from \(D\theta\,T(W)=0\), since all statistics and damping factors are invariant under the frozen rotations. The tangent columns are disjoint, of norms \(R_i\), so \(\|S\|\le\delta(r_0+L_c)\). This exact argument also applies to an invariant-conditioned orthogonal action whenever the full derivative factors as the orthogonal action times identity plus a square-zero correction. It uses no nonsingular feature Gram.

For any square-zero \(S\) of norm \(s\), split the space into \((\ker S)^\perp\oplus\ker S\). The only possible nonzero block of \(S\) maps the former into the latter. An SVD of this block decomposes \(I+S\) into identity factors and two-dimensional shears. A shear of strength \(t\) has extreme singular values \((\sqrt{4+t^2}+t)/2\) and its reciprocal. Consequently

\[
\|DF\|=\|(DF)^{-1}\|
=\exp\!\left(\operatorname{arsinh}\frac{\|S\|}{2}\right)
\]

at each evaluation point, with the inverse derivative evaluated at its image. The full determinant is one. For layer log budget \(b\), choosing \(\delta=2b/C\) is sufficient when \(C\ge r_0+L_c\), since \(\operatorname{arsinh}(b)\le b\). In real arithmetic \(2\sinh(b)/C\) is also sufficient. The implemented Frobenius normalization is

\[
C=r_0+C_{\rm att}\sqrt{1+\|W_{\mathrm{qkv}}\|_F^2}
                      \sqrt{1+\|W_{\mathrm{out}}\|_F^2}.
\]

The originally proposed \(\sqrt{147}\) is also valid in place of \(C_{\rm att}\), with a smaller allowed context response.

## Spline and stack bounds

The integrated quadratic spline uses uniformly spaced input knots, linearly interpolated derivative deviations, and zero deviations at the endpoints. Its internal deviation array is a positive constant times a tanh response minus its arithmetic mean. This gives zero total integrated deviation, so both fixed interval endpoints and the identity tails are attained. The derivative cap holds across every bin, including joins, because it is a linear interpolation of capped slopes. On a given bin with positive endpoint slopes \(\ell,r\), normalized input \(u\) and output displacement \(\eta\) satisfy \(\eta=\ell u+(r-\ell)u^2/2\). The inverse root is \(u=2\eta/[\ell+\sqrt{\ell^2+2(r-\ell)\eta}]\). The discriminant equals the square of the positive forward derivative at the solution. This is equivalent to the implemented interpolation of squared endpoint slopes in the normalized output fraction. [Quadratic spline derivation](grouped_quadratic_fibre.md)

For an arbitrary rational-quadratic spline, capping knot derivatives and secant slopes does not necessarily cap its interior derivatives by the same range. For example, take secant \(s=1-t\), both endpoint derivatives \(1+t\), and evaluate at the midpoint. The interior derivative is \(2s^2/(s+1+t)=s^2<1-t\). Reversing the endpoint and secant values gives \((1+t)^2>1+t\). The integrated slope table avoids this issue.

If slopes range in \([1-\tanh(a/2),1+\tanh(a/2)]\), both forward and inverse norm bounds are \(e^a\), and the one-layer slope condition bound is exactly the endpoint ratio \(e^a\). The current implementation instead requests deviation \(1-e^{-a}\), which gives slopes in \([e^{-a},2-e^{-a}]\). It also gives both norms at most \(e^a\), and its slope condition bound is \(2e^a-1\). With \(m\ge2\) internal entries, the centered responses satisfy \(|p_i-\bar p|\le 2(1-1/m)\), so a fixed bin count actually uses at most \(1-1/m\) of the stated deviation. Three or more bins permit a nonconstant centered profile.

The affine part has scale entries \(e^{\alpha\tanh u_j}\), \(\alpha\ge0\), giving both norm bounds \(e^\alpha\). Its orthogonal feature rotation and translations introduce no additional derivative factor. Fixed token permutations also preserve Euclidean norm. With per-layer allocations \(\alpha_\ell,a_\ell,b_\ell\) and \(\sum_\ell(\alpha_\ell+a_\ell+b_\ell)\le T\), chain rule gives both complete derivative norms at most \(e^T\), and condition number at most \(e^{2T}\). Equivalently the whole flow is globally \(e^T\)-bi-Lipschitz. The current stack uses equal allocation. The exact logdet comes from the affine scales and spline derivatives, since each paired action has determinant one.

A fixed \(T\) restricts deformation as well as preventing depth growth. For example, trying to approximate \(\lambda I\), \(\lambda>e^T\), on two points of distance \(2r\) incurs error at least \(r(\lambda-e^T)\) at one of the points. Orthogonal token exchange and translations remain compatible with a small budget. The proof concerns real arithmetic. It does not bound roundoff accumulation over increasing depth, finite-precision angle evaluation, or the solve used to synthesize an orthogonal feature matrix.

The compact approximation theorem for unbudgeted seed compositions does not imply a fixed-budget expressivity theorem here. For example, a Lie-bracket simulation using repeated commutator steps has \(O(\sqrt h)\) individual flow times to make an \(O(h)\) net displacement. Accounting for their individual distortion budgets can diverge as \(h\) shrinks. [Unbudgeted expressivity proof](transport_expressivity.md)

## Independent CPU checks

FP64 normalized-attention derivatives on twelve random small cases with one to seven pairs had maximum tested norm \(0.999906\), below the sharper \(2.4882\) bound. For actual budgeted pair layers at lengths two, five, and eight, using the current attention constant, the numerical square-zero correction gave \(\|S^2\|\le3.98\times10^{-18}\). The largest singular value agreed with \(\exp(\operatorname{arsinh}(\|S\|/2))\) within \(3\times10^{-16}\), and extreme singular values were reciprocal at the same precision scale.

Complete FP64 budgeted flows with one to six tokens, depths two to seven, and total budgets \(0.8,1.3,2.4\) passed both reconstruction directions, the complete forward and inverse logdet checks, and inverse Jacobian products. Maximum check error with the current constant was \(3.62\times10^{-15}\). Measured forward and inverse norms were below the assigned budgets in every tested case. The separate rational-quadratic midpoint witness returned slopes \(0.36\) and \(1.96\) from endpoint and secant slopes in \([0.6,1.4]\). These CPU probes check the formulas and expose the spline shortcut failure, with the global conclusions following from the proof.
