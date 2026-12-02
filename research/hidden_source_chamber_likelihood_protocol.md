# Unpaired chamber fitting with an unknown source direction

The known ambient Gaussian base, public slot scales and eight-token block layout are those of the [anisotropic chamber benchmark](anisotropic_chamber_density_protocol.md). All source tokens are unchanged. The fitter receives four public energy contrasts per input, one for each source feature coordinate, and the receiving triple layout. The true routing axis, source direction, contextual rates, pair labels and target maps are hidden during fitting.

For \(B\) blocks, the source contrast vector is

\[
z_k = B^{-1/2}\sum_{g=0}^{B-1}\bigl(X_{8g+6,k}^2-X_{8g+7,k}^2\bigr).
\]

Let \(d\in\mathbb R^4\) be an unknown unit source direction. The actual source score is \(s_d(z)=\tanh(0.48 z^\top d)\). For receiver type \(r\), rotate its selected residual pair by \(\alpha_r h(p)s_d(z)\), with distinct rates \(\alpha_+>0\) and \(\alpha_-<0\). The rates are fit with free signs. The transformation and its inverse use the same source contrasts, receiver projections, and hard matching. The previous collar proof yields a globally \(C^1\) inverse and a unit Jacobian determinant. Source feature coordinates are observed. How their signed contrasts combine is learned. The exact invariances include simultaneous reversal \((d,\alpha_+,\alpha_-)\mapsto(-d,-\alpha_+,-\alpha_-)\) and independent sign reversal of the routing axis \(a\).

## Population identification and moment initialization

Let \(M_{rk}=\mathbb E[z_k Y_iY_j^\top]\) for an edge \(i<j\) in receiver type \(r\), with public unequal scales \(\sigma_i<\sigma_j\). The conditional Gaussian covariance calculation gives

\[
M_{rk}=c_{rk}(I-aa^\top),\qquad
c_{rk}=\tfrac12(\sigma_j^2-\sigma_i^2)
\mathbb E\left[\mathbf{1}_{\{(i,j)\text{ selected}\}}z_k\sin\bigl(2\alpha_r h\tanh(0.48 z^\top d)\bigr)\right].
\]

The terms involving fixed projections vanish by independence and the centring of \(z_k\). The other contrasts are independent of \(z_k\), which is symmetric. Fix their values, the receiver projections, and \(|z_k|=v>0\), and write \(u=\sum_{l\ne k}z_l d_l\). The conditional source factor is

\[
\frac{v}{2}\bigl(f(u+vd_k)-f(u-vd_k)\bigr),\qquad
f(t)=\sin(2\alpha_r h\tanh(0.48t)).
\]

On nonzero collars, \(f\) is strictly monotone with derivative sign \(\operatorname{sgn}\alpha_r\), since all teacher angles have magnitude below \(\pi/4\). It follows that \(c_{rk}\) has sign \(\operatorname{sgn}(d_k\alpha_r)\) and is nonzero for nonzero \(d_k\). Thus \(\sum_{r,k}M_{rk}^2\) identifies the routing line via its unique null direction without knowing the response signs. The row of matrix traces for either receiver type supplies an empirical initialization for \(d\) via the dominant right singular vector of the two-row trace matrix. Its direction is generally approximate because the nonlinear score and non-Gaussian source contrasts change the magnitude of the channel moments.

Once the routing line is identified, condition on the receiver projections and the observed source contrast vector. The rotated conditional covariance identifies the angle because the corresponding sine \(\sin(2\theta)\) is injective on the allowed angle interval. In receiver chambers with positive collars, dividing out the collar identifies the functions \(g_r(z)=\alpha_r\tanh(0.48z^\top d)\). The contrasts have full support and \(g_r\) is smooth, so equality almost everywhere identifies the function and its derivative at zero. That derivative is \(0.48\alpha_r d\), determining the unit line and the two rates up to common reversal. The shared-angle KL lower bound in the original protocol is valid in this setting because its common angular response can already depend arbitrarily on the sources. The collar-scaled bound continues to apply on the double unit-collar event. These are identification and divergence statements in the declared ellipse family.

## Fitting and held-out comparisons

Draw three independent dense route and source directions with every absolute coordinate at least 0.17. Draw independent receiver rates in \([0.35,0.386]\) and \([-0.321,-0.25]\). Each seed uses 16,384 unpaired length-16 training inputs and 12,288 fresh inputs at each tested length. Transfer to length 64 uses the same fitted parameters. The moment models first share the route and source-direction estimates, then refine the source direction separately for each model by exact likelihood. One control fits a single contextual rate shared by both receiver types. The full model uses two rates. Both use the same scalar search procedure and L-BFGS limits, with actual evaluation counts recorded per fit. As a separate optimizer test, a full model learns both directions and both rates jointly from random unit directions with 520 mini-batch Adam updates. This optimizer uses a different compute budget. Fitters see only unpaired inputs and the public transform family, including the contrast law and its fixed scale.

Relative to exact teacher likelihood, the average length-16 and length-64 gaps were 0.07315 and 0.31182 nats per sample for the full model initialized by moments, 0.71510 and 3.11981 for the matching shared-rate control, and 0.00989 and 0.04880 for joint random-initialization gradient fitting. At length 64, pair recall was 94.69% in both moment arms and 98.44% in the joint-gradient arm. The exact teacher's likelihood gain over the unchanged base was 3.162 nats per sample at length 64, of which the joint-gradient fit recovered 98.46%. Holding the inferred routing axis fixed, fitting opposite rates accounts for the large improvement over the pooled variant in this conditional family.

Both full fits recovered both contextual signs under the common reversal in all three seeds. Source line errors were \(0.24^\circ\)–\(0.52^\circ\) after moments and refinement, and \(1.83^\circ\)–\(2.90^\circ\) after joint gradient fitting. The corresponding route line errors were \(3.02^\circ\)–\(4.59^\circ\) and \(0.72^\circ\)–\(1.54^\circ\). The independent sufficient-statistics likelihood agrees with the teacher's explicit inverse within \(1.71\cdot10^{-13}\) across both lengths and all seeds. The likelihood test also verifies exact equality under the simultaneous source/rate reversal. This experiment fits a specified low-dimensional family, with separate public source and receiver roles. Learning the score mechanism and the roles from unrestricted sequence data remains open.

Run with `python -m experiments.stage_e_hidden_source_chamber_likelihood`. [Runner](../experiments/stage_e_hidden_source_chamber_likelihood.py) · [Raw results](../experiments/results/stage_e_hidden_source_chamber_likelihood.json)
