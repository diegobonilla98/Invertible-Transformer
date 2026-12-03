# Stable signed-carrier directions in a triangular Gram chart

Let \(n\) be the number of ordered complete pairs. Write \(E_n\) for embedding into the first \(n\) coordinates of a Sylvester Walsh space of order \(M=2^{\lceil\log_2 n\rceil}\), and \(H=E_n^\top H_M E_n\) for its symmetric compression, with \(H_M^2=I\). Let \(J=\mathbf1\mathbf1^\top/n\), \(P=I-J\), and \(\psi(s)=2\tanh(s/2)\). The scalar head channel is

\[
C(q,k,v)=Jv+P\big[\psi(HPv)+\rho\,q\odot\psi(H(k\odot Pv))\big],
\qquad |q_i|,|k_i|,|v_i|\le1,\quad 0\le\rho<1.
\]

Apply the formula channelwise with learned, bounded query, key and value projections of the recoverable pair signatures. A learned readout maps the resulting channels to the spline tables. The pooled path takes the exact value mean. A hybrid can replace \(Jv\) by the existing positive normalized attention without changing the mean of that existing path. The factor control instead uses \(JV+2PQK^\top PV/(nw)\) with head width \(w\). All controls are exact transport operators when used in the triangular chart. The mean condition concerns the context before the readout and nonlinear coordinate transform.

## Inverse, volume and cost

Each band's ordered pair has the factorization \(X=L(a,b,c)U\) of the [triangular chart](triangular_banded_pair.md). Each scalar guard factor equals one on the associated spline interval. Coordinates outside that interval stay fixed. Modified coordinates stay inside their intervals, so the complete product guard \(\gamma\) is invariant even when another coordinate is in the taper. The map \(X\mapsto L(a',b',c')U\) therefore leaves the recoverable signature \(\gamma(a,b,c)(U,1)\) unchanged. Both directions use the same head inputs, fixed positional Walsh ordering, and learned weights. Every modified coordinate has the same positive scalar slope bound as the triangular chart. The exact ambient determinant is the product of those slopes times the ratio of disintegration volume factors \(e^{d(a+b)}\operatorname{sech}(c)^{d-1}\), with \(d\) the band width. The argument permits signed, singular or non-stochastic carrier matrices. The learned transform changes both rows of active pairs and can change volume. Re-pairing across levels changes which signatures are conserved.

The Walsh pass uses \(O(nmw\log(n+1))\) arithmetic for \(m\) heads of width \(w\), with a constant number of passes. In exact arithmetic a stage of a butterfly is computed in parallel, with logarithmic dependency depth. The projections, table readouts, and scalar transforms require linear time in \(n\) when widths, bands and bin counts are fixed. The same operations appear in the inverse, with direct scalar quadratic inversion. The implementation uses a dense short-matrix evaluator below a fixed length cutoff and a zero-padded butterfly at longer lengths. The orientation of the carrier is tied to pair order, and generic pair permutations do not commute with the head.

The signed conditioner admits feature and length uniform bounds in a scalar channel. For fixed \(q,k\), the response on \(\mathbf1^\perp\) has norm at most \(1+\rho\), since \(\|P\|,\|H\|,\|\psi'\|_\infty\le1\). The constant channel is fixed and is orthogonal to that response. The query derivative has norm at most \(2\rho\). The key derivative has norm at most \(2\rho\) since \(|(Pv)_i|\le2\). These same bounds hold across independent channels in Euclidean norm. Guarding the modulated response before query multiplication is necessary for this argument. Final-only saturation permits a large query derivative at coordinates where the base response vanishes. The guard and fixed-dimensional triangle chart derivatives are bounded where active. Outside the fixed compact active region the scalar reconstruction is the identity. With bounded readout and slope budget held fixed, the whole layer and its analytic inverse have length-uniform derivative bounds away from the piecewise interfaces, which extend by the continuously matched chart laws. See the [companion capacity derivation](routing_capacity_stable_cuts.md) for a separate phase construction and an adversarial query derivative.

## Many strong fixed-descriptor directions

At fixed \(q,k\), let \(D_0\) and \(D_1\) be the diagonal \(\psi'\) factors on \(HPv\) and \(H(k\odot Pv)\). Then
\[
D_vC=J+P B P,\qquad B=D_0 H+\rho\,\operatorname{diag}(q)D_1H\operatorname{diag}(k).
\]
The difference from \(B\) has rank at most two. In \(J-BJ-JBP\), the first and third terms have range in \(\operatorname{im}J\), and the second has rank at most one.

For \(M\ge4\), take a donor quarter \([0,M/4)\) and receiver quarter \([M/4,M/2)\). They fit in the unpadded prefix and the cross-block \(H_{RD}\) is \(H_{M/4}/2\). For any subset of \(r\) receiver rows on which \(D_0\ge\eta>\rho\), the selected diagonal times \(H_{RD}\) has \(r\) singular values at least \(\eta/2\). The other term has operator norm at most \(\rho/2\). Singular-value perturbation and the rank-two centering correction give at least \(r-2\) singular values of the full cross block at least \((\eta-\rho)/2\). The estimate concerns this quarter cut. If \(\|Pv\|_2\le\kappa\sqrt n\) then the number of discarded rows for a bound \(|(HPv)_i|\le s\) is at most \(\kappa^2 n/s^2\) by \(\|H\|\le1\). For example \(\kappa=1/4\), \(s=1\), \(\rho=1/2\) give a linear count and a fixed positive threshold.

## An ambient Gram-chart witness

Use one band of width at least three, five bins, one head of width one, and zero positional coefficients. At every pair take \(a=b=c=0\) and triangular frame
\[
U(\phi_i)=\begin{pmatrix}(\cos\phi_i)e_1+(\sin\phi_i)e_2\\e_3\end{pmatrix}.
\]
Its Gram coordinates and guard stay fixed. Choose one value feature with \(v_i=\tanh(\beta\sin\phi_i)\) for a feasible fixed \(\beta>0\). At the state \(\phi_i=0\), \(v=0\) and \(dv=\beta\,d\phi\). Allow nonzero constant query and key biases. Because \(Pv=0\), derivatives through queries and keys vanish at this state even if the projections have nonzero input slopes. With the constant query and key values on this state, the fixed-descriptor derivative has the preceding stable cross-cut lower bound with \(D_0=D_1=I\).

Set all table biases to zero and connect this head with a nonzero readout gain to just the first interior logit for \(a\). The normalized five-bin spline has grid spacing \(2/5\). On the interval \([-1,0]\) the first interior slope basis has integrated weight \(2/5\) and the four interior bases together integrate to \(4/5\). Centering the knot logits therefore leaves a coefficient \(2/5-(4/5)/4=1/5\) on this first interior logit. The scalar output \(a'\) at zero has derivative \(\mathrm{inner}_a\,\mathrm{max\_deviation}/10\) with respect to that logit. The receiver's first row radial direction and the donor's angular perturbation are both unit in the chosen coordinates at \(a=0\). Their restricted Cartesian derivative is a nonzero fixed multiple of \(D_vC_{RD}\). Orthogonal domain restriction and range projection cannot increase singular values, so the complete raw donor-to-receiver cross block also has at least \(M/4-2\) directions with a positive length-independent strength. Continuity gives a neighborhood for each finite \(n\). Its size may depend on \(n\), and the witness uses specifically chosen weights and inputs.

Walsh butterflies and fixed transform token mixing are established techniques. The mathematical distinction in this study is their use to give recoverable chart transport a scalable stable ambient cross cut, together with a separate bounded query-dependent branch. Balanced factor attention and mean preservation have related precedents in softmax-free and doubly stochastic attention. [Butterfly factorizations](https://proceedings.mlr.press/v97/dao19a.html) · [FNet](https://aclanthology.org/2022.naacl-main.319/) · [SimA](https://arxiv.org/abs/2206.08898) · [Sinkformers](https://proceedings.mlr.press/v151/sander22a.html)
