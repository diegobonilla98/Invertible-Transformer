# Learned-weight certificates for anchored paired rotations

This note gives sufficient upper bounds on the angle-gradient correction in [anchored weighted paired rotation](anchored_budgeted_fit.md). They leave the forward map, inverse and logdet formulas unchanged once the learned-only angle scale has been chosen. The certificate is conditional on fixed parameters and uniform in paired sequence length and Cartesian state. Its motivation is cancellation: a source mass, key or query has zero effect when all values are equal, and changing a query has zero effect when all keys are equal. The baseline in [weighted paired rotation](weighted_paired_rotation.md) gives a positive worst-case allowance for those terms even at such parameter configurations.

## Geometry and learned-only quantities

For pair \(i\) and transported head \(g\), put \(r_{ig}=\|W_{ig}\|_F\), \(e_{ig}=r_{ig}^2/(1+r_{ig}^2)\), and \(u_{ig}=r_{ig}/(1+r_{ig}^2)\). The recipient amplitude is \(u_i=\max_g u_{ig}\). Let \(e_i=\sum_g e_{ig}\), \(E=\sum_i e_i\), \(M=E+\sigma\) with virtual anchor mass \(\sigma>0\), and \(U=\sum_i u_i^2\). The feature-column descriptor in each transported head is nonnegative and sums to \(e_{ig}\). Hence each pair descriptor \(a_i\) lies in a product of \(H\) simplices with total mass at most one per block, and \(\|a_i\|_2\le\sqrt H\). The separate chart derivative bound \(2r_{ig}/(1+r_{ig}^2)\) implies \(\|Da_i\|\le2u_i\), by the direct sum over transported heads. In addition,

\[
U\le E,\qquad
\sum_{ig} e_{ig}^2\le E-U,\qquad
e_i u_i^2\le B_H:=\max_{0\le z\le1}(H-1+z)z(1-z).
\]

The second inequality follows by replacing the maximum in \(u_i^2=\max_g e_{ig}(1-e_{ig})\) by the sum. For the third, choose a head attaining the maximum and upper-bound all other masses by one. The scalar maximum is attained at \(z=(2-H+\sqrt{H^2-H+1})/3\), including \(B_1=4/27\). These identities are specific to the weighted rotation's damping \(1/(1+r^2)\).

In attention head \(h\) of width \(w\), write \(W_{Q,h},W_{K,h},W_{V,h}\) for the learned projection matrices restricted to descriptor columns, and write \(\widehat W_{K,h},\widehat W_{V,h}\) for the optional position columns. In the position-free form the latter are zero. The deterministic pair position has norm \(\sqrt2\); the virtual source uses zero descriptors and positions. Define

\[
A_h^V=\sqrt H\|W_{V,h}\|_2+\sqrt2\|\widehat W_{V,h}\|_2,\qquad
A_h^K=\tfrac12\big(\sqrt H\|W_{K,h}\|_2+\sqrt2\|\widehat W_{K,h}\|_2\big),\qquad
\Gamma_h=\min(\sqrt w,A_h^V).
\]

The real value \(v_{jh}\) differs from the virtual \(v_{0h}\) by at most \(A_h^V\), by the Lipschitz bound of tanh. The real key differs from \(k_{0h}\) by at most \(A_h^K\), by the half-scaled tanh. Thus the centered value variance about its attended mean satisfies

\[
\sum_{j\ge0} A_{ijh}\|v_{jh}-o_{ih}\|^2
\le
\min\left(w,\ \sum_{j\ge0}A_{ijh}\|v_{jh}-v_{0h}\|^2\right)
\le \Gamma_h^2 .
\]

An arbitrary learned upper bound on the anchored differences can replace the norm estimate. For example, each descriptor block projects into the convex hull of zero and its projection columns. The sum of norms of the largest column per block is an alternate upper bound on \(\sup_i\|W a_i\|\). For the variance bound one can also choose any learned center for this projected product of simplices, including a nonzero center, and apply tanh to that center plus the bias. Centering in this bound leaves the implemented mean unchanged.

The same coordinatewise preactivation intervals used below for keys also apply to values. If a value coordinate has attainable interval inside \([l_t,h_t]\), its tanh Lipschitz constant there is \(\operatorname{sech}^2\operatorname{dist}(0,[l_t,h_t])\). Use these constants as a diagonal multiplier on the corresponding rows of both value projection matrices to tighten both the learned variance radius and the direct value derivative bound. One can also cap the variance by \(\frac14\sum_t(\tanh h_t-\tanh l_t)^2\), from the scalar range bound on variance. These are learned projections and interval bounds, with no state-dependent choice of angle certificate.

For fixed query \(q\), let \(R_h\le3\) upper-bound the ratio of the largest to smallest possible \(q^\top k\) in that head, including the virtual key. Then \(A_{ijh}\le R_h e_j/M\) for real sources \(j\). The universal choice \(R_h=3\) is always valid. A learned-only alternative is the maximum coordinatewise ratio of upper to lower key bounds. Before applying the monotone half-scaled tanh, bound a coordinate's descriptor linear form by summing the minimum, or maximum, of zero and its weights in each simplex block, then adding or subtracting \(\sqrt2\) times the norm of its positional row and adding its bias. This also covers the zero virtual input. The ratio of key extrema is strictly positive and at most three; positivity of query coordinates gives the desired bound on dot-product ratios.

## Context certificate

Set \(c=\tfrac53(4-2\sqrt3)\) as in [the positive kernel derivative proof](budgeted_fit.md). Raw query and key log-score gradients have norms at most \(c/\sqrt w\). In the query term, the same query variation multiplies every summand, and the sum of the weighted centered values is zero. We can therefore subtract the virtual key's log-gradient from every real and virtual log-gradient. This sharpened query coefficient is

\[
c_{Q,h}=\min\left(c,\frac{10}{3\sqrt w}A_h^K\right),
\]

with \(c_{Q,h}=0\) when \(w=1\). Indeed, for fixed positive \(q\) and nonzero reference key \(k_0\),

\[
\frac{k}{q^\top k}-\frac{k_0}{q^\top k_0}
=\frac{\big(I-k_0q^\top/(q^\top k_0)\big)(k-k_0)}{q^\top k}.
\]

The oblique projector has norm at most \(\|q\|\|k_0\|/(q^\top k_0)\le5/3\) for \(w\ge2\). The first bound follows by decomposing into the plane of \(q,k_0\) and its orthogonal complement. For the second, apply the norm-to-mean bound on \([1/3,3]\) to the component ratios \(q_t/k_{0t}\) with normalized weights \(k_{0t}^2\). Since \(q^\top k\ge w/4\) and the raw query derivative contributes \(1/2\), the displayed difference has raw log-gradient bound \(10\|k-k_0\|/(3w)\). One may use the original uncentered coefficient \(c\) whenever it gives the tighter covariance estimate. With scalar keys, \(q\) cancels from the normalized weights exactly.

The following per-head bounds apply to \((u_i\,Do_{ih})_i\), separately for the four differentiation terms. Each bound is a coefficient multiplying the full Cartesian input perturbation norm. Define \(\tau_h=2\sqrt{R_hB_H}\). Then

\[
\begin{aligned}
L_{Q,h}&=\frac{\Gamma_h c_{Q,h}}{2\sqrt w}\|W_{Q,h}\|_2,\\
L_{K,h}&=\tau_h\,\frac{\Gamma_h c}{\sqrt w}\|W_{K,h}\|_2,\\
L_{V,h}&=\tau_h\,\|W_{V,h}\|_2,\\
L_{m,h}&=\min\left(2\sqrt{R_h}\Gamma_h,\
R_h\sqrt H\|W_{V,h}\|_2+2\sqrt{2R_h}\|\widehat W_{V,h}\|_2\right).
\end{aligned}
\]

Here the first three differentiate with masses held fixed. Weighted Cauchy–Schwarz bounds the query term by \(\Gamma_h(c_{Q,h}/\sqrt w)\) times its raw local change. Multiplication by the recipient amplitude and by \(\|Da_i\|\le2u_i\) gives the factor \(2u_i^2\le1/2\). For keys and values, use weighted averaging on source rows and the same descriptor derivative at the source. Its weighted column norm is bounded by

\[
\sum_i u_i^2 A_{ijh}(2u_j)^2
\le 4 R_h \frac{U}{M}\,e_j u_j^2
\le 4R_hB_H .
\]

The virtual key and value have no state variation. For keys use the centered value variance and raw log-gradient bound; for values use weighted Jensen directly. Neither derivative through a state-controlled projection nor its operator norm needs to charge the position columns, because those inputs are fixed. Their influence on the variance and key range is still accounted for above.

For the mass term, \(|D e_j[\Delta W]|\le2\sqrt{e_j}\|\Delta W_j\|\). The virtual mass is constant and derivatives at real zero masses vanish. Applying the centered value variance with the mass log-derivatives on the positive masses gives, for each receiver,

\[
\big\|D_m o_{ih}[\Delta W]\big\|^2
\le \frac{4R_h}{M}\operatorname{Var}_{A_i}(v_h)\,\|\Delta W\|^2.
\]

Multiplying by the squared recipient amplitudes and summing yields the first mass coefficient. For the second use Minkowski in the value variance about the anchor, separating descriptor and positional parts. The descriptor variance square root is at most \(\|W_{V,h}\|_2\sqrt{R_h H(E-U)/M}\), because

\[
\sum_j e_j\|a_j\|^2
\le H\sum_{jg} e_{jg}^2\le H(E-U).
\]

The positional part is at most \(\sqrt2\|\widehat W_{V,h}\|_2\), since the real total attention weight is at most one. After multiplying by \(2\sqrt{R_h U/M}\), use \(U(E-U)/M^2\le1/4\). This proves the second mass coefficient, whose position-free value is \(R_h\sqrt H\|W_{V,h}\|_2\). In particular all these mass bounds tend to zero when the value projection tends to zero, regardless of the query and key projections.

Let \(W_o,b_o\) be the output projection, with its input assembled by attention head and output coordinates indexed by transported head. Define the contextual bound before its tanh by

\[
L=\|W_o\|_2
\left(\sum_h (L_{Q,h}+L_{K,h}+L_{V,h}+L_{m,h})^2\right)^{1/2}.
\]

This controls the operator with each output angle row already multiplied by its own \(u_{ig}\), since \(u_{ig}\le u_i\) was used on each constituent. A more readout-specific bound follows by choosing any fixed positive per-head scales \(\lambda_h\): replace \(\|W_o\|_2\) by \(\|W_o\operatorname{diag}(\lambda_h I_w)\|_2\) and divide each per-head sum inside the square root by \(\lambda_h\). The formula above is the case \(\lambda_h=1\). Frobenius or Schatten upper bounds can replace any required spectral norm. The simpler change of replacing just the old mass term by \(2\sqrt3\,\|W_o\|_2(\sum_h\Gamma_h^2)^{1/2}\) is also certified.

## Coupling gain and damping bounds

The attended value vector lies within distance \(G_0=(\sum_h\min(2\sqrt w,A_h^V)^2)^{1/2}\) of its anchor \(v_0\) after concatenation. This is a displacement bound, whereas \(\Gamma_h\) above caps a centered variance. Hence a learned-only bound on the gain is

\[
t_*=\max_g \tanh\big(|(W_ov_0+b_o)_g|+\|W_{o,g:}\|_2 G_0\big)\le1.
\]

The weighted local derivative of the recipient damping has norm at most \(1/2\). Since the output gain is \(c_{ig}=\tanh z_{ig}\), the two terms in the complete weighted angle derivative, apart from a common scale \(\delta\), have the form \(\operatorname{diag}(1-c_{ig}^2)A+\operatorname{diag}(c_{ig})B\), where \(\|A\|\le L\) and \(\|B\|\le1/2\). Besides the sum bound, a rowwise weighted Cauchy–Schwarz estimate gives

\[
C=
\min\left(
L+\frac{t_*}{2},\
\sqrt{L^2+\frac{1}{4(2-t_*^2)}}
\right).
\]

Indeed, for each row \((1-c^2)^2+(2-t_*^2)c^2\le1\), so use weights \(1\) and \(1/(2-t_*^2)\) on the squared row variations and then sum. In particular with no anchor-based estimate of \(t_*\), the bound \(\sqrt{L^2+1/4}\) is available instead of \(L+1/2\).

Choosing angle scale \(\delta=2b/\max(\varepsilon,C)\), with any fixed \(\varepsilon>0\), ensures \(\|S\|\le2b\) in the exact square-zero shear of the [whole-stack budget](budgeted_fit.md). One may also cap \(\delta\) to avoid large finite numerical angles when the learned certificate approaches zero. All these quantities are functions of parameters and architecture shape only. Thus there is no derivative of the certificate with respect to the transported input, no dependence on data rank, and the same scale is recomputed in both directions. One may take the minimum with the existing certified denominator. If a continuous smooth upper surrogate is needed for parameter optimization, it must stay above a proved bound, since a lower smoothing of the pointwise minimum need not preserve the certificate.

## Checks and non-transfer cases

If all value weights vanish and positions are disabled, the weighted mean is exactly \(v_0\) regardless of query and key weights. Every context-driven state derivative then vanishes. The only possible weighted correction comes from a nonzero anchored output gain acting through radius damping. This verifies why a mass allowance growing with the output weight norm alone can be loose.

Conversely, ignoring positional value weights in the variance radius would invalidate the certificate in a positional model. Take a single scalar attention head of width one, two pairs, constant queries and keys, and real values \(v_1=\tanh p\), \(v_2=-\tanh p\) from the sine-position column, with \(p\ne0\) and virtual value zero. If the two real masses coincide and are positive, their mean value is zero but the derivative of the mean with respect to the first real mass is \(\tanh p/M\), which is nonzero. The local damping gain term can be zero at this state when the output bias is zero. The entire contextual derivative therefore comes from mass variation despite zero descriptor weights in the value projection. This witness also explains the distinction between controlled zero-padding of the position-free construction and general positional models.

Centering also cannot discard a common projection column within a transported head unless it accounts for that head's varying descriptor sum. If all value projection columns in a single descriptor block equal \(w\), the feature-dependent preactivation is \(w e_{ig}\), which varies with the radius. The centered-column term alone would give zero. This differs from subtracting a constant virtual value or a reference query log-gradient in a zero-sum covariance.

An independent CPU FP64 check used seed 20261203, \(D=8,H=2,w=4\), virtual mass \(0.25\), and 15 test states per fixture across pair counts \(1,3,7\) and scales \(0.05,0.3,1,3,15\). With both exact spectral-norm certificates, the position-free case at value projection standard deviation \(0.03\) gave existing denominator \(13.19834\), new denominator \(0.70570\), and largest actual tested weighted angle derivative \(0.08946\). The corresponding values at standard deviation \(0.15\) were \(14.89339,4.11326,0.30718\). Eight checked fixtures from both positional settings all obeyed the new bound. The separate positional-only mass witness gave a weighted angle derivative norm \(0.30464\). These measurements concern the certificate and observed local derivatives, not a trained model's likelihood or the discovery of a better budget allocation.
