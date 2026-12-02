# Guarded additive-radius pair transport

A pair's direction can continue to control other pairs at arbitrarily large radii while both global Cartesian derivative norms remain bounded. This construction supplies a counterexample to the oversized-donor invisibility of the guarded [pair-polar stack](pair_polar_transport.md). The receiver action is a bounded radial displacement. This gives a testable alternative for tail context and has a substantially smaller local action space than the three-coordinate pair-polar layer.

## Definition and exact inverse

Fix a matching on the token indices. Flatten each matched pair to \(x_i\in\mathbb R^m\) with \(m=2D\). Put \(r_i=\|x_i\|\) and \(u_i=x_i/r_i\) for \(r_i>0\). Unmatched tokens are unchanged. Fix \(0<r_0<a\), a transition width \(w>0\), and a gain cap \(0<\beta<w/2\). Use

\[
\gamma(r)=s^2(3-2s),\qquad s=\operatorname{clamp}_{[0,1]}\frac{r-r_0}{a-r_0}.
\]

Define the signature \(S_i=(\gamma(r_i)u_i,\gamma(r_i))\) for \(r_i>0\) and \(S_i=0\) at zero. Let the controller return one scalar \(v_i(S)\in[-\beta,\beta]\) per pair, in parallel, from all signatures and optional deterministic positions. Require a \(C^1\) controller in the signatures. For

\[
\phi(z)=
\begin{cases}
0 & z\le0,\\
2z^2 & 0\le z\le1/2,\\
1-2(1-z)^2 & 1/2\le z\le1,\\
1 & z\ge1 ,
\end{cases}
\]

set \(R_i=r_i+v_i(S)\phi((r_i-a)/w)\) and \(y_i=R_i u_i\) when \(r_i>0\). At zero take \(y_i=0\). With the amplitude held fixed, the scalar radius map is increasing, with slope in \([1-\mu,1+\mu]\) where \(\mu=2\beta/w<1\). It fixes \([0,a]\), maps \((a,\infty)\) onto itself, and equals a translation at \(r\ge a+w\). Consequently it preserves each signature. For \(r\le a\) the whole pair is fixed. For \(r>a\) the guard is one and direction is preserved because the output radius is positive. All controller gains can therefore be recomputed from the output, including gains from pairs whose own radii lie in the guard transition.

For an observed radius \(R\) and the recovered gain \(v\), the inverse is \(r=R\) if \(R\le a\) and \(r=R-v\) if \(R\ge a+w+v\). In the interior let \(\alpha=v/w\) and \(b=a+(w+v)/2\). If \(R\le b\), let \(d=(R-a)/w\) and solve \(d=t+2\alpha t^2\) for \(t=(r-a)/w\). If \(R>b\), let \(d=(a+w+v-R)/w\) and solve the same equation for \(t=1-(r-a)/w\). In both branches the solution is

\[
t=\frac{2d}{1+\sqrt{1+8\alpha d}}.
\]

The denominator remains positive, including \(v=0\). The radical is the scalar forward slope at the selected point. For robust evaluation near the small-slope limit, it is the square root of the linear interpolation between \(1\) and \((1+2\alpha)^2\) at progress \(d/[(1+\alpha)/2]\). Equivalently, once \(z=(r-a)/w\) is known, the inverse Cartesian correction is \(-v\phi(z)u\) added to \(y\). This avoids a separate subtraction of two close large radii. All joins have matched first derivatives. On an open neighborhood of zero the signature and local correction are identically zero, so the global map and inverse are \(C^1\) without differentiating a singular direction. The two compositions follow from the scalar inverse and exact signature recovery. [Implementation](../../src/candidates/guarded_additive_radius.py)

## Full nonlinear log-determinant

For a regular pair, fix the angular coordinates in the product-polar chart. With \(z_i=(r_i-a)/w\), the full radial differential is

\[
dR_i=\left(1+\frac{v_i}{w}\phi'(z_i)\right)dr_i+\phi(z_i)Dv_i[dS].
\]

The radial derivative of \(S_j\) vanishes when \(r_j>a\). The contextual differential term in a recipient row vanishes when \(r_i\le a\). Ordering the fixed radii before the moving radii makes the radial differential triangular, with diagonal \(1+(v_i/w)\phi'(z_i)\). The full angular outputs are identity coordinates, so angular derivatives of the control enter an off-diagonal block. Cartesian volume adds the ratio of polar factors \(R_i^{m-1}/r_i^{m-1}\), giving

\[
\log|\det DF|=\sum_{i:r_i>0}\left[
(m-1)\log(R_i/r_i)
+\log\left(1+\frac{v_i}{w}\phi'(z_i)\right)\right].
\]

Zero-radius and unmatched pairs contribute zero. This also follows from their identity neighborhoods and constant signature. At the joins \(\phi,\phi'\) are continuous. In the inverse the formula is negated using recovered input radii, with the same learned parameters. The implementation uses \(\log1p\) of each radius correction divided by its observed radius. A test with one donor radius in \((r_0,a)\) observes a nonzero radial-to-remote-radial derivative in precisely the off-diagonal block above. [CPU evidence](../../experiments/results/guarded_additive_radius_checks.json)

## Global Euclidean conditioning

Use the Frobenius norm across all pairs. The radial and angular components of \(DS_i\) are orthogonal. Their operator norm is \(\max(\sqrt2|\gamma'(r_i)|,\gamma(r_i)/r_i)\) on regular pairs. Since \(\gamma(r)\le[\sup|\gamma'|](r-r_0)\) for \(r\ge r_0\) and is zero below \(r_0\), the whole signature map has derivative norm at most

\[
L_S=\sqrt2\sup|\gamma'|=\frac{3}{\sqrt2(a-r_0)}.
\]

This is also the bound for any number of pairs by a direct sum. Let \(L_v\) bound the Euclidean derivative norm of the controller from the whole signature array to the gain vector. For a frozen gain, the Cartesian derivative eigenvalues are the radial scalar slope and the tangential radius ratio. Both lie in \([1-\mu,1+\mu]\), since the ratio is an average of scalar slopes between zero and \(r\). The frozen Cartesian derivative minus identity has norm at most \(\mu\). Varying the gains contributes an operator with norm at most \(L_vL_S\), because the map from gain variations to output changes is blockwise multiplication by \(\phi(z_i)u_i\). For the inverse, the frozen eigenvalues are the reciprocals, and the gain derivative of the recovered radius has magnitude \(\phi(z_i)/(1+(v_i/w)\phi'(z_i))\). It follows that

\[
\sup_X\|DF(X)-I\|\le\mu+L_vL_S,\qquad
\sup_Y\|DF^{-1}(Y)-I\|\le\frac{\mu+L_vL_S}{1-\mu}.
\]

The same bounds on the correction extend through the identity neighborhoods. Integrating derivatives along straight Cartesian segments proves global Lipschitz bounds, each given by one plus the corresponding displayed bound. The two bounds multiply to bound each Jacobian condition number. If \(v=\beta\,\widetilde v\) with \(\|D\widetilde v\|\le L_C\) independent of \(\beta\), setting

\[
\beta\le \frac{e^b-1}{2e^b/w+L_C L_S}
\]

is enough to give a bilateral log-Lipschitz budget \(b\). The derivative correction vanishes with gain scale. The bound is uniform over all pair radii and sequence lengths for controllers with a length-independent \(L_C\).

The implementation uses bounded factored attention with positive queries and keys in \([1/2,3/2]\), values in \([-1,1]\), a shared Q/K/V linear projection and a scalar tanh readout. Write \(W_p,W_o\) for the normalized effective matrices. The row probabilities are at most \(3/P\) for \(P\) pairs. The usual weighted variance argument bounds the derivative in concatenated raw query, key and value variables by \(\sqrt{3+4c_0^2}\), where \(c_0=\tfrac53(4-2\sqrt3)\). Thus \(L_C\le\sqrt{3+4c_0^2}\|W_p\|_2\|W_o\|_2\) uniformly in length. With \(H\) heads of width \(d_h\), the effective Frobenius bounds are \(\|W_p\|_F\le\sqrt{3Hd_h}\), \(\|W_o\|_F\le1\). These suffice for a parameter-uniform formula. Both directions use an \(O(PD)\) pair chart and a single factored attention calculation, whose sequence-length arithmetic and storage are linear at fixed model widths. [Kernel derivative proof](budgeted_fit.md#theorem-d2-an-explicit-bound-for-paired-kernel-attention)

## Tail effect and impossibility of growing remote displacement

Take two pairs with both radii beyond \(a+w+\beta\), and use one scalar attention head with constant queries and keys. The receiver direction is \((e_2,e_1)/\sqrt2\). The two donor directions are \((e_1,e_2)/\sqrt2\) and \((-e_1,e_2)/\sqrt2\). Use a value projection of the first component of the flattened pair, with effective coefficient \(\eta>0\), and a readout coefficient \(\xi>0\). The receiver's own value is zero and the donor values are \(\pm\tanh(\eta/\sqrt2)\), so the output receiver radius gap is exactly

\[
2\beta\tanh\left(\frac{\xi}{2}\tanh(\eta/\sqrt2)\right)>0.
\]

It is independent of both input radii. Both donor tokens can have arbitrarily large norms. The pair-polar comparison sees zero donor state signature once its guard box excludes either token, and therefore gives zero gap for the same receiver and either donor. For fixed receiver radius, the additive chart's Cartesian derivative with respect to a distant donor coordinate still decays as \(1/r_{\rm donor}\). The finite gap compares a fixed angular change, whose Cartesian cost grows with donor radius. Beyond the plateau, donor magnitudes alone are unobservable in one layer.

For any globally \(L\)-Lipschitz map of the full token tensor, two inputs differing only at the donor by Euclidean distance at most \(d_*\) have projected receiver outputs at distance at most \(Ld_*\), regardless of the shared receiver radius \(r\). Thus a response growing at least as \(c r\) for \(c>0\) under bounded donor changes is incompatible with a finite global Lipschitz constant. A simple invertible witness without this bound is \((x_{\rm recv},d)\mapsto(e^{k\tanh d}x_{\rm recv},d)\) for \(k\ne0\) and scalar donor \(d\). It has a closed-form inverse and receiver logdet \(kD\tanh d\), yet varying the donor from \(0\) to \(1\) changes the receiver by \(|e^{k\tanh 1}-1|r\). The additive chart permits a nonzero \(O(1)\) absolute response, whose relative effect vanishes as \(r\) increases.

## Expressivity, prior art and numerical evidence

Every pair output remains on its original ray and the contextual Jacobian block from another pair has rank at most one. A stack of these primitives alone preserves the direction of every nonzero token and keeps zero tokens at zero even as matching changes, because each step rescales both paired tokens by the same positive factor. An absolute displacement is at most \(\beta\) per paired block per layer. These restrictions matter for a density model trained on general anisotropic data.

Rezende and Mohamed's original radial flow already gives a constant asymptotic radial displacement, since the supplement derives \(R=r+\beta r/(\alpha+r)\) for fixed parameters. Gerdes and Cheng explicitly derive direction-dependent scalar radial transformations and the same polar volume factor in their published work. The construction here uses these existing radial principles. The scoped result is a simultaneous multi-pair controller with a recoverable near-origin guard, a length-uniform derivative bound, and an exact witness that oversized donor directions can remain visible. The guard couples otherwise identity radii to moving radii, which is why the full radial derivative requires its own triangularity argument. [Rezende and Mohamed, supplement §A.2](https://proceedings.mlr.press/v37/rezende15-supp.pdf#page=1) · [Gerdes and Cheng, §4.2 and Appendix A.3](https://arxiv.org/html/2601.10774)

CPU FP64 fixtures checked both composition directions on independent inputs, the full Jacobian determinants in each direction, their product, and input and parameter derivatives against finite differences. The forward, inverse and independent inverse full logdet errors were all below \(6\times10^{-16}\) on the seven targeted fixtures. Finite-difference discrepancies were below \(4\times10^{-11}\). The transition fixture with gain \(-0.4998\) and width one gave the expected ill-conditioning near the permitted slope edge, reaching condition number 2500. The remaining sequence-length sweep reached 64 tokens and stayed below 1.021 on those initial weights and fixtures.

The tail experiment produced the predicted receiver radius gap 0.0617755 for receiver radius 4 and donor radii through \(10^{12}\). The observed pair-polar gap was zero for donor radii of 64 or larger. With both radii \(10^{12}\), the measured gap was 0.0618028 and the donor derivative was \(2.05714\times10^{-14}\), illustrating both FP64 output resolution and inverse-radius decay. For a donor radius of 0.75 the guard-related remote radial partial was 0.129033 in the forward direction and its negative in the inverse, while the donor's own output equaled its input. A mixed \(10^{-230}\) and \(10^{200}\) magnitude fixture passed roundtrip and logdet checks. A bounded nonzero displacement can be smaller than the unit in the last place at large radii, so numerical reconstruction there does not establish that the real-valued displacement is resolved. No density training was performed.

Run \(\texttt{python -m experiments.guarded_additive_radius_checks}\) from the repository. [Check harness](../../experiments/guarded_additive_radius_checks.py) · [Raw JSON](../../experiments/results/guarded_additive_radius_checks.json)
