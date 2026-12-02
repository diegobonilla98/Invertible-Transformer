# Radius-adaptive overlapping phase lifts

## The exact transformation

Let \(G\) be a graph without self loops and with no isolated vertices. Create two complex planes for every edge \(i\to j\) with integer character columns \(e_i+e_j\) and \(e_i-e_j\) in \(K\). The columns may be relaid out by a fixed signed permutation of planes. Write \(z_p=r_p u_p\). Let \(W=\operatorname{diag}(w_p)\) with \(w_p=(\tau^2+r_p^2)^{-1}\), where \(\tau>0\). Put \(C=K W K^\top\) and \(B=W K^\top C^{-1}\). Positivity and full row rank give a symmetric positive definite \(C\) and \(KB=I\). This lift is the unique minimizer of \(x^\top W^{-1}x\) subject to \(Kx=\Delta\), by its Lagrange multiplier equations.

Define the diagonals

\[
d_i=\sum_{e\ni i}(w_{e,+}+w_{e,-}),\qquad
\ell_i=2\sum_{e\ni i}\frac{w_{e,+}w_{e,-}}{w_{e,+}+w_{e,-}},\qquad
H_i=\frac{\ell_i}{\ell_i+\mu}\sqrt{\frac{\ell_i}{d_i}},\qquad \mu>0.
\]

Each plane contributes a softened Cartesian variable \(p_p=z_p/\sqrt{\tau^2+r_p^2}\). Let \(P_i\) multiply precisely the variables in character \(i\), using conjugates where \(K_{ip}=-1\). Use a smooth center \(c_i(r)\) with \(|c_i|\le1\) and absolute cap \(0<\rho<1\). Centers depend on squared radii only. The implemented controller uses compact energies \(r^2/(1+r^2)\) in bounded shared projections and signed factor attention. Set

\[
v_i=\rho H_i\overline{c_i(r)}P_i,\qquad
\Delta_i=-2\arg(1+v_i),\qquad
\lambda=C^{-1}\Delta,\qquad x=W K^\top\lambda,\qquad F(z)_p=z_p e^{i x_p}.
\]

The phase branch is smooth because \(1+v_i\) is in the open right half-plane. For positive radii, \(P_i=q_i\prod_{K_{ip}\ne0}r_p\sqrt{w_p}\) with \(q_i=\prod_pu_p^{K_{ip}}\). Thus \(v_i=\overline{A_i}q_i\) for \(A_i=\rho H_i c_i\prod_{K_{ip}\ne0}r_p\sqrt{w_p}\). Since \(KB=I\), every quotient phase follows \(q'_i=(q_i+A_i)/(1+\overline{A_i}q_i)\), simultaneously. The same radii, centers and weighted lift are available at the output. Replacing \(c\) by \(-c\) negates each angle shift on the corresponding new quotient, giving an explicit inverse. All Cartesian formulas are smooth even when some radii are zero. Continuity extends both composition identities to all inputs from the dense positive-radius set. No root solve in the state variables or cache is required.

At fixed radii the angular derivative is \(I+B\operatorname{diag}(\partial_{\arg q_i}\Delta_i)K\). Sylvester's determinant identity reduces its determinant to the product of the scalar circle Jacobians. The radial block is identity, hence radius derivatives through \(B\) and the centers form a lower block shear. The Cartesian polar weighting cancels at equal radii. By continuity the resulting formula applies also across zero planes.

\[
\log|\det DF|\;=\;\sum_i\left[\log(1-|v_i|^2)-\log|1+v_i|^2\right].
\]

## Why unguarded adaptive weighting fails

With the unsoftened \(W=R^{-2}\) for \(R=\operatorname{diag}(r)\), put \(L=KR^{-1}\) so \(C=LL^\top\). For a diagonal of angular shift derivatives \(D\), the physical tangential Jacobian correction in rotating orthonormal frames is \(L^\top C^{-1}D L\). Since \(C^{-1/2}L\) has orthonormal rows, its norm equals \(\|C^{-1/2} D C^{1/2}\|\). Individually each weighted head allocation is least norm. Simultaneously the angular derivative can still be large.

On an even cycle put \(r_{e,+}=\varepsilon\), \(r_{e,-}=1\) at every edge. The constant and alternating vectors have covariance eigenvalues \(4\varepsilon^{-2}\) and \(4\), respectively. An alternating diagonal \(D_{ii}=\delta(-1)^i\) sends the first eigenvector to the second. Its resulting correction norm is exactly \(\delta/\varepsilon\), where equality also follows from bounding \(\|D\|\) times the square root of the covariance condition number. Choose any fixed positive center magnitude and sufficiently small \(\delta>0\). Then both derivatives \(\pm\delta\) are achievable by the Möbius angle derivative on individual circles, and the full-rank integer map is onto the quotient torus. This rules out a uniform bound for the naive independent bounded amplitudes. It leaves the guarded and other structured amplitude classes open.

## A bound for the guarded map and its inverse

Write \(L_0=\operatorname{diag}(\ell_i)\). Each edge term in the quadratic form on the heads is \(w_+(a+b)^2+w_-(a-b)^2\), which is at least \(2\min(w_+,w_-)(a^2+b^2)\). Therefore \(C\succeq L_0\). Also the diagonal exceeds the sum of magnitudes of its off-diagonal entries by at least \(\ell_i\) at each row, including possible parallel edges. A maximum-absolute-coordinate argument for \(C\lambda=\Delta\) yields

\[
\|\lambda\|_{\infty}\le\max_i\frac{|\Delta_i|}{\ell_i}
\le \frac{2\rho}{(1-\rho)\mu},\qquad
\|x\|_{\infty}\le\frac{4\rho}{(1-\rho)\mu\tau^2}.
\]

Indeed \(|\arg(1+v)|\le |v|/(1-\rho)\) and \(H_i/\ell_i\le1/\mu\). The weighted lift obeys \(\|W^{1/2}K^\top C^{-1} L_0^{1/2}\|\le1\) by \(C\succeq L_0\). Also \(\|RW^{1/2}\|\le1\).

The first derivative correction from \(B\,D\Delta\) is therefore bounded by \(\|L_0^{-1/2}D\Delta\|\). For each supported plane, \(\|D_pP_i\|\le\sqrt{w_p}\). The same per-plane bound times two holds for the gradients of \(\log d_i\) and \(\log\ell_i\), by writing them as weighted averages of the differentiated log terms. For \(\ell\) each edge harmonic term is \((2\tau^2+r_+^2+r_-^2)^{-1}\). Thus \(\|D_p\log H_i\|\le4\sqrt{w_p}\). Since \(H_i/\sqrt{\ell_i}\le1/\sqrt{d_i}\), each weighted row of the product and guard derivative has local support norm at most one and four respectively. Every plane is in exactly two distinct head supports, so the joint bounds are \(\sqrt{2}\) and \(4\sqrt{2}\) by summing squared support norms. The center derivative contributes at most \(L_c/(2\sqrt\mu)\) when its joint Cartesian operator norm is \(L_c\), using \(H_i/\sqrt{\ell_i}\le\sqrt{\ell_i}/(\ell_i+\mu)\).

It remains to differentiate the adaptive allocation itself. Holding \(\Delta\) fixed and differentiating \(W K^\top C^{-1}\Delta\) gives

\[
(D B)\Delta=(I-B K)\operatorname{diag}(D\log w) x .
\]

The operator \(W^{-1/2}(I-BK)W^{1/2}\) is an orthogonal projection. Because \(\|D_p\log w_p\|\le2\sqrt{w_p}\), bounding the rotation derivative in physical coordinates gives \(\|R ((D B)\Delta)\|\le2\|x\|_\infty\) per unit input tangent. Finally the direct effect of rotating the planes has norm one. Combining the terms for both choices of sign on the center yields

\[
\|D F^{\pm1}\|\le 1+\frac{2\rho}{1-\rho}\left[5\sqrt{2}+\frac{L_c}{2\sqrt\mu}+\frac{4}{\mu\tau^2}\right].
\]

This establishes a global, layout- and length-independent bi-Lipschitz bound at fixed \(\rho,\tau,\mu,L_c\). The center derivative is size-independent for the implemented cycle with fixed controller width and parameter caps. Each plane is used in two bounded radial descriptors, and normalized signed factor attention has bounded rowwise query derivatives and \(O(H^{-1})\) key and value blocks with \(H\) heads. This is a conservative single-layer bound and can grow under depth. [Controller bounds](extensive_character_conditioning.md#arbitrary-plane-counts-and-a-full-support-character)

Suppose the graph has maximum degree bounded by \(d_{\max}\) and the IID radii satisfy \(\Pr(a\le r\le b)=p>0\) for some \(0<a<b<\infty\). With a fixed nonzero constant center, each head's entire support lies in this annulus with probability at least \(p^{2d_{\max}}\). On this event, \(w,\ell/d,\ell/(\ell+\mu)\) and every soft magnitude have strictly positive lower bounds independent of length. The head's conditional phase KL against Haar is \(-\log(1-|A_i|^2)\). The quotient factors are independent conditional on the radii under transformed Haar, so the KL contributions add. There are at most \(d_{\max}\) planes per head on average, which gives a strictly positive expected quotient KL per plane. This bound concerns the guarded quotient signal. A trained advantage for the adaptive allocation remains open.

## A direct cycle solve using positive parameters

On a cycle write the operator energy as a sum of positive masses and two positive channels per edge. Start by moving twice the harmonic coefficient \(h=w_+w_-/(w_++w_-)\) into the mass of each endpoint and leaving edge channels \(a_+=w_+^2/(w_++w_-)\) and \(a_-=w_-^2/(w_++w_-)\). This preserves the matrix since the edge diagonal and signed off-diagonal are unchanged. The resulting masses equal \(\ell_i>0\). Store the logarithms of these positive quantities plus the right hand side divided by its mass. This representation preserves a small diagonal margin without subtracting nearly equal floating point numbers.

Eliminate mutually nonadjacent odd vertices in parallel. For an eliminated vertex with current mass \(m\), left channels \(a_+,a_-\), right channels \(b_+,b_-\), and diagonal \(d=m+a_++a_-+b_++b_-\), the new edge channels are

\[
 p'_+ = \frac{a_+b_-+a_-b_+}{d},\qquad p'_- = \frac{a_+b_++a_-b_-}{d}.
\]

The transfer to the left endpoint's mass is \(((a_++a_-)m+4a_+a_-)/d\), and the right endpoint has the same formula with \(b\). Their difference generates the exact Schur off-diagonal \(-(a_+-a_-)(b_+-b_-)/d\), and the mass formula accounts for the complete Schur diagonal. If the eliminated normalized right hand side is \(t\), the ordinary transfer into the left right hand side is \(-[(a_++a_-)m/d]\tanh(\tfrac12\log(a_+/a_-))t\). Thus the updated right hand side divided by the updated mass is a signed sum of bounded ratios with absolute weights summing to at most one. Back substitution likewise uses coefficients whose absolute sum is at most one. When the remaining cycle has two vertices, aggregate the two parallel edges before eliminating the last pair. On odd lengths an edge survives directly between the first and last even sites. Every level costs linear work in its current length. A complete forward or inverse requires \(O(H)\) arithmetic and \(O(H)\) auxiliary storage with \(O(\log H)\) parallel depth for this geometry. The separate width-\(w\) controller costs \(O(Hw^2)\). The log-determinant uses only the local offsets and does not need the cycle solve if requested separately.

The implementation evaluates \(\Delta_i/\ell_i\) without first materializing a tiny \(\Delta_i\). With \(t=\Im v/(1+\Re v)\), factor the quotient as \(-2(\arctan t/t)(\Im v/\ell)/(1+\Re v)\). The ratio approaches one at zero. A degree-four series below \(|t|=2^{-10}\) keeps exponent-range gradients finite with truncation error below FP64 rounding at one. This concerns evaluation of the formula at finite precision. No uniform relative-error guarantee for arbitrary signed right hand sides follows from the construction.

Cyclic odd-even reduction is classical. Representing the diagonal margin before elimination follows the GTH line of accurate solvers. The positive-channel representation can also be interpreted on a signed double cover: for \(C=D+P-N\) with nonnegative off-diagonal channel matrices \(P,N\), the symmetric matrix with diagonal blocks \(D-N\) and off-diagonal blocks \(-P\) is a positive-margin diagonally dominant \(M\)-matrix. Its antisymmetric restriction is \(C\). Eliminating both copies of a vertex explains the positive channel formulas, including the contribution from connections between two copies of the same surviving vertex. These precedents constrain novelty. The result here combines a radius-adaptive quotient lift, a state-wide conditioner and a direct solve whose stable positive data are available from the input. [Hockney's cyclic reduction](https://doi.org/10.1145/321250.321259) · [Parallel block reduction](https://doi.org/10.1137/0713042) · [Alfa, Xue and Ye on positive-margin elimination](https://doi.org/10.1090/S0025-5718-01-01325-4) · [Accurate tridiagonal solves](https://doi.org/10.1007/s10543-014-0481-5)

## Scope of the stronger contextual dependence

The adaptive lift can spread an angular perturbation beyond the support of every touched character. For example, take an even cycle with constant plus and minus radii different across the two banks. The matrix then has a nonzero constant off-diagonal. Alternating signs on vertices convert positive off-diagonals to negative if needed. The comparison matrix then admits a geometric series with nonnegative terms and a positive path between every vertex pair, so its inverse entries are nonzero. Choose phases making just one relevant head derivative nonzero. Surjectivity allows this because a Möbius shift has a point with zero derivative on every circle. A tangential change to one plane reaches every edge in at least one of the two channels. Magnitudes can still decay in graph distance. In the equal-bank-radius case the solve is diagonal and this path mechanism disappears.

The adaptive lift and a fixed lift with the same amplitudes induce the same quotient map and the same log-determinant. Their composition in opposite directions changes phase by \((B_{\rm adapt}-B_{\rm fixed})\Delta\), a fibre translation that leaves quotients and radii fixed and has determinant one. Hence inputs conditionally Haar in the unresolved phase fibres yield identical one-layer densities under matched amplitudes. Each layer carries Haar measure on an input fibre to Haar measure on its output fibre. Induction extends the equality to fixed-layout stacks with a common quotient and amplitudes matched layer by layer. A learned density advantage must involve changing layouts or primitives that interact with the differing phase allocations, or changed amplitudes. A supervised reversible transformation target distinguishes the allocations. Eager CUDA timings quantify the current solve cost. Large-depth stability and learned density benefits remain open. [Transfer and GPU timing](../../research/adaptive_cycle_stage_b_results.md)

### A matched fixed-lift lower bound and a changed-layout witness

With a fixed orthogonal lift, every integer vector \(g\in\ker K\) defines an invariant \(\chi_g=\prod_pu_p^{g_p}\), preserved across arbitrary depth using the same layout. For adjacent edges \(e_{i-1},e_i\), choose \(g_{e_i,+}=g_{e_i,-}=1\), \(g_{e_{i-1},+}=-1\) and \(g_{e_{i-1},-}=1\), with zeros elsewhere. Then \(Kg=0\) by canceling the two copies of \(2e_i\). With all radii equal except one of the four in \(g\), \(KWg\ne0\) and \(g^\top B=(KWg)^\top C^{-1}\ne0\). Nonzero amplitudes allow an open interval of shifts around zero at each head. Surjectivity of the quotient map lets these shifts be chosen simultaneously to change \(\chi_g\) with the adaptive lift.

If the adaptive target \(y\) changes this invariant by angle \(\eta=g^\top B\Delta\), and \(\widetilde y\) is the output of any such fixed model at the same positive radii, then

\[
\|y-\widetilde y\|_2\ge\frac{2|\sin(\eta/2)|}{\big(\sum_p g_p^2/r_p^2\big)^{1/2}}.
\]

The product difference telescopes, \(|u^k-v^k|\le |k||u-v|\) on the circle, and Cauchy–Schwarz gives the bound. The fixed model may implement the exact head factors and still incur this representation error. The audit includes a fixed-lift oracle with exactly matched conditional quotients and log-determinant.

Treat the two stacks as data-to-base encoders with a common radius-only base density positive at the observed radii. For the two-head cycle take initial phases \((\pi/4,0,\pi/4,0)\) with unequal positive radii in planes 0 and 2. Both first-layer quotients equal \(i\). A constant positive center makes the equal first-layer shifts \(\delta\) strictly negative. Fixed lifting adds \(\delta/2\) to each of planes 0 and 2, while adaptive lifting adds \(\delta w_0/(w_0+w_2)\) and \(\delta w_2/(w_0+w_2)\) respectively. Planes 1 and 3 keep zero phase with either lift. A second layer that swaps planes 1 and 2 has a row \((1,1,-1,1)\) in the original coordinates and another row unchanged. The new row evaluates the phase difference between 0 and 2, which vanishes for the fixed lift and is nonzero for the adaptive lift. Its second-layer log-determinant is strictly different with the same positive amplitude, because the denominator squared depends strictly on the cosine of that phase. The first-layer determinants and output radii agree. Therefore the two encoder likelihoods at this common observed input differ by the change-of-variables formula. The example compares matched parameters, with a separation from arbitrary fixed multilayout models remaining open.

### A first-order separation even with changing fixed layouts

Fix positive radii and use Haar probability measure on the phases. Consider any finite stack of orthogonal fixed lifts with possibly different integer row frames, with mutually orthogonal character rows in each layer and optional fixed signed permutations. Let their radius-only amplitudes vary differentiably with a scalar \(t\), with all amplitudes zero at \(t=0\). For a row \(k\) of squared norm \(s\), the angle shift derivative at zero is \(-2\Im(\overline{\dot A(0)}e^{ik\cdot\theta})\). The fixed-lift contribution is its product with \(k/s\), which is the gradient of \((2/s)\Re(\overline{\dot A(0)}e^{ik\cdot\theta})\). Since the layers individually evaluate to the identity at zero, their first variations simply add. Conjugation by a fixed signed permutation preserves the gradient form. All nonconstant Fourier coefficients of the stack's first variation are therefore parallel to their respective frequency vector.

For an adaptive teacher with fixed-radius lift \(B\) and amplitudes \(t A_h\), the phase Fourier mode at \(k_h\) instead has direction \(B_{:h}\). The active rows are mutually orthogonal and distinct up to sign. Relative to the identity, the squared Cartesian norm of an angular first variation is \(\|R\dot\theta\|^2\). Parseval's identity therefore lower-bounds the squared mean discrepancy between the teacher and any first variation of the fixed class by

\[
2\sum_h |A_h|^2\left\|(I-\Pi_{Rk_h})R B_{:h}\right\|_2^2,
\]

where \(\Pi_{Rk_h}\) is Euclidean projection onto the span of \(Rk_h\). The factor two is the circle average of \([-2\Im(\overline A_h q_h)]^2/|A_h|^2\). For the weighted lift generically some active column is not collinear with its character row. Otherwise the right-inverse identity would force all those columns to equal the orthogonal lift columns. The adjacent-edge witness above gives radii where the two lifts differ.

The zero-amplitude hypothesis for each layer is essential. On the four-plane torus use \(k=(1,1,1,-1)^\top\), a row of the two-head cycle, and \(\ell=(-1,1,1,-1)^\top\), its single-plane sign relayout. In each layer leave the other row at zero amplitude. Let \(\varphi\) use the row \(k\) with a fixed small real amplitude \(a>0\) and let \(G_t\) use \(\ell\) with amplitude \(t\). Both are orthogonal fixed lifts. The stack \(F_t=\varphi^{-1}\circ G_t\circ\varphi\) has \(F_0=\mathrm{Id}\) with the two outer amplitudes \(a\) and \(-a\) nonzero. All maps fix the phase origin. At that point,

\[
M=D\varphi(0)=I+(\gamma-1)P_k,\qquad
P_k=kk^\top/4,\qquad
\gamma=\frac{1-a}{1+a}.
\]

Indeed the Möbius angle derivative on \(k\cdot\theta\) at zero is \(\gamma\), and the lift leaves the orthogonal complement unchanged to first order. For \(V_G=\partial_t G_t|_{t=0}\) one has \(V_G(0)=0\) and \(DV_G(0)=-\ell\ell^\top/2\). The derivative of the conjugated variation \(V_F=\partial_t F_t|_{t=0}\) therefore satisfies

\[
DV_F(0)=M^{-1}DV_G(0)M=-\tfrac12(M^{-1}\ell)(M\ell)^\top .
\]

Write \(\ell=k/2+\ell_\perp\) with \(\ell_\perp\perp k\) nonzero. Then \(M^{-1}\ell=k/(2\gamma)+\ell_\perp\) and \(M\ell=\gamma k/2+\ell_\perp\). Since \(0<\gamma<1\), these vectors are noncollinear, so \(DV_F(0)\) is nonsymmetric and \(V_F\) cannot be a gradient.

The perturbative lower bound applies to finite-depth stacks whose individual layers start at zero amplitude and whose amplitude paths are differentiable. The finite-amplitude lower bound above applies to fixed same-layout stacks. The analogous finite-amplitude statement with layout changes remains open. [Supervised transfer results](../../research/adaptive_cycle_stage_b_results.md)

[Prototype](../../src/candidates/adaptive_overlap_cycle_phase.py) · [Independent CPU checks](../../experiments/adaptive_overlap_cycle_checks.py) · [Raw audit](../../experiments/results/adaptive_overlap_cycle_checks.json)
