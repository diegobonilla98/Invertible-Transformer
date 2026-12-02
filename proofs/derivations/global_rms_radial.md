# Contextual sample and token RMS splines

[Implementation](../../src/candidates/global_rms_radial.py) · [CPU audit](../../experiments/global_rms_radial_checks.py) · [Results](../../experiments/results/global_rms_radial_checks.json)

## Maps and explicit inverse

Fix \(X\in\mathbb R^{N\times D}\), spline bounds \(0<a<b<\infty\), bin count \(B\ge3\), and slope budget \(0<\delta<1\). Each layer uses either one group containing all \(ND\) scalar coordinates or \(N\) groups containing the \(D\) coordinates of each token. For a group \(i\) of size \(m_i\), write \(r_i=\|x_i\|/\sqrt{m_i}\) and \(u_i=x_i/\|x_i\|\) away from zero. The layer sends its group to

\[
 y_i=\frac{s(r_i;\ell_i)}{r_i}x_i,
\]

with identity at zero. The table \(\ell_i\) is the same in both directions. Its inputs depend on the chosen group layout.

- **Sample scope.** The token descriptors are the rows of \(\tanh(X/r)\), with \(r\) the sample RMS. Concatenate optional fixed positional modes, apply signed multi-head attention with a local query term, average the result over tokens, and read out one sample table. The code zeros descriptors outside the moving annulus because the sample is already fixed there.
- **Token scope.** The descriptor at token \(i\) is \(\tanh(g(r_i)x_i/r_i)\), with its zero extension. For \(0<\alpha<a\), set \(g(r)=3t^2-2t^3\), \(t=\operatorname{clip}((r-\alpha)/(a-\alpha),0,1)\). Signed multi-head attention plus the local query gives one table at each token. The low-radius collar \(\alpha<r_i<a\) can condition other tokens even though that donor is itself unchanged.
- **Unconditional control.** Setting `readout_scale=0` uses the learned base table alone and removes the conditioner parameters.

The spline with table \(\ell\) is constructed by integrating piecewise linear slopes. Put the inner slope deviations at the \(B-1\) equally spaced interior knots, with

\[
d=\frac{\delta}{2}\left(\tanh \ell-\operatorname{mean}(\tanh \ell)\mathbf 1\right).
\]

The two endpoint deviations are zero. On every interval interpolate \(1+d_j\) linearly to \(1+d_{j+1}\). The deviations integrate to zero over the annulus because the inner deviations sum to zero. The resulting spline is \(C^1\), equals identity outside \([a,b]\), satisfies \(1-\delta\le s_r\le1+\delta\), and maps \((a,b)\) onto itself. The ratio \(s(r;\ell)/r\) has the same bounds by integrating the slope from zero. For the inverse, recover the bin using the monotone output knots. If \(p,q>0\) are its endpoint slopes and \(T\) is the output displacement from the left knot divided by the input bin width, the fraction in the bin is

\[
t=\frac{2T}{p+\sqrt{p^2+2(q-p)T}}.
\]

This covers constant slopes by the same formula. The implementation uses the equivalent radicand interpolation \(\operatorname{lerp}(p^2,q^2,2T/(p+q))\).

The moving radius stays inside the annulus and keeps its direction. In sample scope this preserves the full normalized Cartesian direction. In token scope a moving token has \(g=1\) throughout its radial path. An inactive token is fixed, so its gated descriptor is also unchanged. Thus every conditioning table is recomputed directly from the output, and all scalar solves proceed in parallel. This proves global bijectivity. The spline and its table derivative match the exterior identity at the endpoints. Token descriptors are \(C^1\) everywhere since they vanish on a neighborhood of the origin and use a gate with endpoint derivatives zero. Sample descriptors may jump at the annulus boundaries in code, but the table-dependent perturbation and its first derivatives vanish there, so the complete real-arithmetic map and its inverse are \(C^1\).

## Complete Cartesian log determinant

An orthonormal radial and tangential basis for a nonzero group uses \(u_i\) as the radial direction. In this basis, tangential output perturbations are diagonal with scales \(s_i/r_i\), each repeated \(m_i-1\) times. All derivatives through the attention tables affect radial output only. In sample scope the radial derivative is exactly \(s_r\) because the sample direction is fixed in a radial differential. The full Jacobian in the single-group basis is

\[
J=\begin{pmatrix}s_r & r^{-1}(\nabla_u s)^\top \\ 0 & (s/r)I_{ND-1}\end{pmatrix}.
\]

In token scope the full radial block can have off-diagonal entries. For every active donor \(j\), the spline keeps that donor within the plateau \(g=1\); hence the derivative of every table with respect to \(r_j\) vanishes. For every inactive recipient \(i\), its radial output is identity regardless of its table. After ordering inactive indices first, the radial block has identity on the inactive diagonal block, positive scalar spline slopes on the active diagonal block, and a possibly nonzero active-output/inactive-input block. Thus the Cartesian log determinants are

\[
\begin{aligned}
\log\det J_\mathrm{sample}&=\log s_r+(ND-1)\log(s/r),\\
\log\det J_\mathrm{token}&=\sum_{i=1}^{N}\left[\log (s_i)_r+(D-1)\log(s_i/r_i)\right].
\end{aligned}
\]

Zero groups contribute zero by direct local identity. Boundary limits follow by continuity. The inverse uses the same identities with inverse spline slopes and inverse radial ratios. The off-diagonal radial blocks show why an identity assumption on all radial cross derivatives would be incorrect in token scope.

## Sequence-length-independent derivative bounds

Use the Euclidean or flattened Frobenius norm. Let \(W_p\) and \(W_o\) denote the effective projection and readout matrices after the implementation's weight tanh and constant scalings. Their operator norms are at most \(\sqrt{3Hw}\) and \(\eta\sqrt{B-1}\), respectively, by their Frobenius norms, where \(H\) is the head count and \(\eta\) is `readout_scale`. For a single attention head of width \(w\), use correlation \(0\le \rho<1\) and soft-normalization constant \(\epsilon>0\). For each query \(i\), set

\[
a_{ij}=\frac{1+\rho\widehat q_i\cdot\widehat k_j}{N b_i},
\qquad
b_i=1+\rho\widehat q_i\cdot N^{-1}\sum_j\widehat k_j,
\qquad c_i=\sum_j a_{ij}v_j .
\]

Here the normalized query and key have norm at most one, \(b_i\ge1-\rho\), and bounded value components imply \(\|v_j-c_i\|\le2\sqrt w\). Differentiating gives a term \(\sum_j a_{ij}\,dv_j\) and a term

\[
\frac{\rho}{N b_i}\sum_j\big(d\widehat q_i\cdot\widehat k_j+\widehat q_i\cdot d\widehat k_j\big)(v_j-c_i).
\]

The first term has sequence norm at most \((1+\rho)\|dV\|_F/(1-\rho)\), since \(a_{ij}\le(1+\rho)/(N(1-\rho))\). The second has norm at most \(2\rho\sqrt w(\|d\widehat Q\|_F+\|d\widehat K\|_F)/(1-\rho)\), by summing the query-local bound and using \(\sqrt N\,\operatorname{mean}_j\|d\widehat k_j\|\le\|d\widehat K\|_F\). The soft-normalization map has derivative norm at most \(1/\epsilon\), so a valid operator bound for the dependence of \(C\) on all projected \((Q,K,V)\) is

\[
C_{\rm att}=\frac{1+\rho}{1-\rho}+\frac{4\rho\sqrt w}{(1-\rho)\epsilon}.
\]

The same bound holds for the concatenated independent heads by Minkowski's inequality in their direct sum. The local query adds at most one to that bound. The token table derivative from the descriptors is bounded by \(L=\|W_o\|(1+C_{\rm att})\|W_p\|\). In sample scope averaging over tokens adds a factor \(N^{-1/2}\). Fixed positional features do not add input derivatives.

The sample descriptor derivative inside the annulus has norm at most \(1/a\), since \(D_x(x/r)=r^{-1}(I-uu^\top)\). The derivative for the full token descriptor map is bounded by \(G=\max\{1/\alpha,3/(2(a-\alpha))\}\), since \(g(r)x/r\) has radial derivative \(g'(r)\) and tangential scale \(g(r)/r\). The outer tanh in each mode is contractive.

At a fixed radius, the root-free spline has \(\|\partial_\ell s\|\le (b-a)\delta/2\). Indeed, differentiation through the inner slope coefficients factors through orthogonal projection away from their mean, followed by linear interpolation and integration of length at most \(b-a\). The fixed-table Cartesian derivative has operator norm at most \(1+\delta\). The extra output derivative through a spline table is bounded by \(\sqrt{m_i}(b-a)\delta/2\) per group. In sample scope the \(\sqrt{ND}\) factor cancels the table's \(N^{-1/2}\), and token scope only has \(\sqrt D\) per group. Both yield

\[
\|DF\|\le1+\delta+\Gamma,\qquad
\|D(F^{-1})\|\le\frac{1+\Gamma}{1-\delta},\qquad
\Gamma=\frac{(b-a)\delta\sqrt D}{2}L\begin{cases}a^{-1},&\text{sample},\\G,&\text{token} .\end{cases}
\]

For the inverse, use \(\partial_\ell s^{-1}=-(\partial_\ell s)/s_r\) and the same descriptor derivative at the output. These global bounds are independent of \(N\) at fixed \(D\), heads, width, bins, guard and weights. They are conservative and may compound with depth. They do not bound log likelihood increments independently of volume dimension.

## Complexity, expressivity and precedent

Signed attention factors its token pair matrix into the mean key, mean value and key–value moment. With \(H\) heads, fixed width \(w\), and optional four positional channels, conditioner work is \(O(N(D+4)Hw+NHw^2)\) before the table readout. The readout plus spline costs \(O(HwB+B)\) in sample scope and \(O(NHwB+NB)\) in token scope. Inverse bin searches add \(O(\log B)\) work per group and run independently. Memory is linear in \(N\) with fixed feature and table widths. Neither direction forms a dense token attention matrix. The linear-attention factorization is established. [Katharopoulos et al., ICML 2020](https://proceedings.mlr.press/v119/katharopoulos20a.html)

The radial layer can respond globally to a direction change at a distant token while preserving every recipient's ray. In both modes any off-diagonal Cartesian token Jacobian block has rank at most one because the changed token is a scalar multiple of its own input. Without positions the maps are permutation equivariant. Positional modes allow order-dependent tables. Sample-only compositions preserve the marginal law of the global normalized direction, and token-only compositions preserve the joint law of all normalized token directions. Both restrictions persist arbitrarily deep in the fixed group layout. By data processing the forward KL to a pure radial composition is lower bounded by the KL between the corresponding direction marginals. Feature or phase transports can change those marginals when interleaved.

Ordinary global radial flows and their determinant appear in Rezende–Mohamed. Gerdes and Cheng already treat angle-conditioned global radial flows and derive their Cartesian log determinant. The contributions audited here are the sequence conditioner, the bounded-derivative calculation, and the guarded simultaneous token construction. A comprehensive novelty claim for multi-group models would require further review. [Rezende and Mohamed, ICML 2015, Eq. 14](https://proceedings.mlr.press/v37/rezende15.pdf) · [Gerdes and Cheng, Sec. 4.4 and App. A.2.3](https://arxiv.org/html/2601.10774v1)

## CPU verification

The independent audit compares against dense kernel evaluation and numerical inversion of a separately integrated scalar spline. On the small FP64 cases the largest reference state error was \(2.0\cdot10^{-15}\), the largest discrepancy against the full Cartesian autograd log determinant was \(1.23\cdot10^{-15}\), and the largest inverse Jacobian composition error was \(4.45\cdot10^{-16}\). Forward and inverse directional derivative comparisons cover input and parameter perturbations. The token cutoff collar generated a nonzero measured donor radial derivative of \(0.116\) into another token while leaving the donor state unchanged. At sequence length 128, the largest tested FP32 reconstruction error was \(4.77\cdot10^{-7}\) and the largest BF16 reconstruction error was \(0.03125\). Two-thread illustrative CPU timings and condition-number probes are in the raw record. [Runner](../../experiments/global_rms_radial_checks.py) · [Raw JSON](../../experiments/results/global_rms_radial_checks.json)
