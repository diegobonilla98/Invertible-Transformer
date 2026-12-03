# Exact radial and shape transport in a three- or four-row frame

The [implementation](../../src/candidates/multirow_chart.py) transports all six or ten lower-triangular coordinates of a fixed group of three or four tokens. A compact guard is placed on relative shape. Well-conditioned groups remain visible at arbitrarily large common scales. This is a fixed-group result with one learned contextual readout per direction.

## Coordinates and ambient volume

Let \(X\in\mathbb R^{m\times D}\) have full row rank, with \(m\in\{3,4\}\) and \(D\ge m\). Positive-pivot row Gram–Schmidt gives \(X=L U\) with \(L\) lower triangular, \(L_{ii}>0\), and \(UU^{\mathsf T}=I_m\). The representation is unique. If \(X\) is reconstructed with a different lower-triangular positive-diagonal \(L'\) and the same \(U\), its recomputed frame is \(U\). Write

\[
a_i=\log L_{ii},\qquad b_{ij}=\operatorname{asinh}(L_{ij}/L_{ii}),\quad 1\le j<i\le m .
\]

These are unconstrained real coordinates for all positive-pivot \(L\). The successive polar decomposition of row \(i\) into its \(i-1\) projections and its residual in \(\mathbb R^{D-i+1}\) gives volume factor \(L_{ii}^{D-i}\). The frame measure is taken in this same sequence of unit spheres, including a two-point sphere when \(i=D\). The Jacobian of row \(i\) from \(a_i,b_{i1},\dots,b_{i,i-1}\) to the row of \(L\) is triangular after taking the diagonal entry first. Its determinant is \(e^{ia_i}\prod_{j<i}\cosh b_{ij}\). Thus the Cartesian volume density with respect to these coordinates and the frame measure is proportional to

\[
 e^{D\sum_i a_i}\prod_{i>j}\cosh b_{ij}.
\]

Separate the overall radius \(r=\|X\|_{\rm F}\) and the relative shape \(\xi=((\alpha_i)_{i<m},(b_{ij})_{i>j})\), where \(\alpha_i=a_i-a_m\) and \(\alpha_m=0\). Let \(L_*(\xi)\) have diagonal entries \(e^{\alpha_i}\) and off-diagonal entries \(e^{\alpha_i}\sinh b_{ij}\). Then \(X=r W(\xi)U\) with \(W=L_*/\|L_*\|_{\rm F}\). To change volume from \(a_m\) to \(r\), use \(a_m=\log r-\log\|L_*\|_{\rm F}\) and \(\partial a_m/\partial r=1/r\) at fixed shape. The complete chart density is \(r^{mD-1}\omega(\xi)\), with

\[
\omega(\xi)=e^{D\sum_{i<m}\alpha_i}\|L_*(\xi)\|_{\rm F}^{-mD}\prod_{i>j}\cosh b_{ij}.
\]

The shape has \(m(m+1)/2-1\) independent coordinates. The radius completes the full Gram dimension. The inverse-hyperbolic coordinates are scaled triangular coefficients. They do not require marginal correlations to vary independently inside a positive-definite region.

## Recoverable controls and exact inverse

Partition tokens into fixed \(m\)-row groups, with any leftovers unchanged. Choose \(0<A<B<\infty\), \(0<r_0<a\), a width \(w>0\), and two scalar amplitude limits \(d_s<A/2\), \(d_r<\min(a,w)/2\). Use a \(C^1\) shape guard \(\chi\) that equals one on \([-A,A]\) and zero outside \([-B,B]\), and a \(C^1\) radial guard \(\chi_r\) that is zero on \([0,r_0]\) and one on \([a,\infty)\). Put

\[
\gamma=\chi_r(r)\prod_j\chi(\xi_j),\qquad S=(\gamma U,\gamma).
\]

Let \(c_0,c_j\in[-1,1]\) be a shared differentiable controller's outputs assembled from all group signatures and any fixed positions. Use the compact \(C^1\) bump \(B_0(z)\) on \([-1,1]\) with middle piece \(1-2z^2\) for \(|z|\le1/2\), outer piece \(2(1-|z|)^2\) on the support, and zero outside it. Let \(P_0(z)=0\) for \(z\le0\), \(2z^2\) for \(0\le z\le1/2\), \(1-2(1-z)^2\) for \(1/2\le z\le1\), and one above that. Both have derivative magnitude at most two. Simultaneously update

\[
r'=r+ \gamma d_r c_0 P_0((r-a)/w),\qquad
\xi_j'=\xi_j+\frac{\gamma d_s c_j}{\sqrt{1+r^2}} B_0(\xi_j/A),\qquad U'=U.
\]

At frozen \(\gamma,c\), both types of scalar transport are increasing with slopes at least \(1-2d_r/w\) and \(1-2d_s/A\), respectively. The radial transport fixes every radius at most \(a\), maps \((a,\infty)\) onto itself, and becomes a translation at large radius. Each shape transport is identity outside \([-A,A]\) and maps that interval onto itself. Thus \(\gamma\), \(U\), every signature and every contextual parameter are recovered from the output. The inverse extracts the same signatures, solves the radial quadratic or tail translation, then recovers each shape independently using the recovered input radius. In a monotone quadratic bin \(y=y_0+b t+c t^2\), the local inverse is \(t=2(y-y_0)/(b+\sqrt{b^2+4c(y-y_0)})\). Neither direction needs cached state, iterative inversion or sequencing over different groups.

On the compact normalized shape box every singular value of \(W(\xi)\) is bounded away from zero. The radius guard excludes an open neighborhood of zero. Rank-deficient inputs have guard zero and an open neighborhood with identically zero local action and zero signature. Such groups have no hidden derivative path into other groups. Outside the box the chart uses the identity action and zero signature. At each guard join the vanishing value and derivative of its zero extension give the \(C^1\) ambient map and inverse. The supplied initialization fixes \(\gamma=0\) branches explicitly. It uses a conservative normalized Gram–Schmidt pivot floor below every pivot on the support, so that threshold adds no mathematical active boundary.

## Full nonlinear determinant

On regular charts regard \(U\), radial coordinates outside their motion intervals, and each shape coordinate outside \((-A,A)\) as unchanged coordinates. In each active radial coordinate \(\chi_r'\) vanishes. In each active shape coordinate \(\chi'\) vanishes. Consequently every active coordinate has zero partial derivative of all signatures and coefficients. Derivatives of the guards and contextual controls enter the active rows only from unchanged columns. Ordered after the unchanged coordinates, the remaining active block is triangular in the radial and shape roles. Its only explicit off-diagonal entries are the dependence of shape damping on the input group radius. The diagonal is given by the scalar slopes evaluated at the recovered forward input. Thus, for one group, put

\[
p_r=1+\gamma d_r c_0 P_0'((r-a)/w)/w,\qquad
p_j=1+\frac{\gamma d_s c_j B_0'(\xi_j/A)}{A\sqrt{1+r^2}}.
\]

The full log-absolute-determinant sums over groups the contributions

\[
(mD-1)\log(r'/r)+\log\omega(\xi')-\log\omega(\xi)+\log p_r+\sum_j\log p_j.
\]

Singular, unmatched and wholly skipped groups contribute zero by their local identity and constant signatures. Boundary formulas agree by continuity. The inverse uses the same expression with the opposite sign after recovering the input. A generic radial translation or shape actuator changes Cartesian volume despite the explicit frame invariance.

## Stable tail action and two obstructions

Assume the contextual controller has a uniform derivative bound in group count. This holds for the bounded positive factored attention implementation at fixed feature and head sizes, by its bounded score, value and projection constants. On the regular support, derivatives of the normalized frame and shape with respect to \(X\) are bounded by \(C/r\). This follows by composing normalization \(X\mapsto X/\|X\|_{\rm F}\) with the smooth Gram–Schmidt and shape functions on the compact well-conditioned normalized set. The radial derivative norm is one. The signature derivative is bounded independently of the radius and number of groups because \(r\ge r_0\) whenever the action or signature is active, and radial guard derivatives occur in a fixed bounded shell.

In the forward direction the radial displacement and its derivative are uniformly bounded. In the inverse direction the implicit derivative of the recovered radial displacement divides only by the scalar slope margin \(1-2d_r/w\). Its exact formula solves that same scalar equation. The shape displacement and its input derivatives are sums of terms multiplied by \((1+r^2)^{-1/2}\) or its derivative with respect to the recovered forward radius. The latter is \(-r(1+r^2)^{-3/2}\). Inverse derivatives additionally divide by the shape slope margin. In either direction the output radius is within \(d_r\) of the forward radius, so multiplying those shape terms by the output radius preserves a uniform bound. This argument uses diagonal per-group factors before any global controller norm. It does not bound the factors separately by the largest radius in the batch.

More explicitly, with \(\delta_r=r'-r\) and \(\delta_\xi=\xi'-\xi\), the Cartesian correction is

\[
\delta_r W(\xi)U + r'\,[W(\xi+\delta_\xi)-W(\xi)]U.
\]

The derivatives of \(W\) and its second derivatives are bounded on the compact shape box, and \(r'\|W(\xi+\delta_\xi)-W(\xi)\|\) is bounded by the previous amplitude estimate. Apply the mean value theorem to \(W\) and \(DW\) in the second term. Products with \(D\xi\) and \(DU\) use the \(C/r\) bound. All remaining terms involve the uniformly bounded radial displacement derivatives or the row-local factors \(r' D\delta_\xi\) established above. The same argument applies with inverse displacements and reversed radii. These give length- and radius-uniform ambient derivative bounds in both directions. The bounds depend on the shape collar, radial slope margins, feature geometry and controller derivative. Global Lipschitz bounds follow by integration along straight segments.

There are two distinct obstructions if the guards are removed:

1. At a receiver \(X_r=r(I_m,0)/\sqrt m\) take just an off-diagonal shape actuator \(b_{21}\), whose local direction has norm \(1/\sqrt m\) at \(\xi=0\). Let its controller be zero at reference and have derivative \(\kappa>0\) in a unit remote donor-frame direction. If receiver damping is omitted, the cross derivative has magnitude \(d_s\kappa r/\sqrt m\). With the other actuators identically zero the full reference Jacobian is a rank-one shear and its condition number is \(\exp(2\operatorname{asinh}(d_s\kappa r/(2\sqrt m)))\). This grows despite orthogonal normalized frames and unit scalar slopes at reference. The damped response is bounded.
2. With \(D\ge m+1\), take donor rows \(x_i=e_i\) for \(i<m\) and \(x_m=e_1+\tau e_m\). At the input, the last frame row equals \(e_m\), but perturbing \(x_m\) in direction \(e_{m+1}\) changes the last frame row at rate \(1/\tau\). An untapered controller with nonzero derivative in that entry yields an unbounded receiver derivative on a fixed-radius family as \(\tau\downarrow0\). The compact relative shape guard suppresses it at this degeneracy. A group with a single dominant row can likewise leave the shape box. The positive tail claim concerns full-rank normalized shapes remaining in the active set.

Conversely, uniformly scaling a regular donor with \(\gamma=1\) leaves its full signature unchanged. Two such well-conditioned tail rays with differing frames can retain a fixed, nonzero message gap to a fixed receiver, regardless of the scale. This effect is about finite angular changes. The derivative to a fixed Cartesian donor displacement still decays with donor scale.

A fixed positive ridge cannot simply replace the guard while preserving the complete recovered frame. In fact, if \(L_\tau L_\tau^{\mathsf T}=XX^{\mathsf T}+\tau^2I\) has positive-diagonal Cholesky factor \(L_\tau\), the softened frame \(U_\tau=L_\tau^{-1}X\) is injective in \(X\). To recover \(L_\tau^{-1}\), take the positive-diagonal Cholesky factor of \((I-U_\tau U_\tau^{\mathsf T})/\tau^2\). The identity

\[
I-U_\tau U_\tau^{\mathsf T}=\tau^2 L_\tau^{-1}L_\tau^{-\mathsf T}
\]

proves this reconstruction and then \(X=L_\tau U_\tau\). Preserving the entire softened QR frame therefore forces identity for any fixed \(\tau>0\). This differs from preserving a restricted descriptor of that frame.

## Independent capacity and relation to existing frames

At receiver and donor groups with shape zero and radii on the radial plateau, assume \(D\ge m+1\). At \(U=(I_m,0)\), the frame tangent contains all skew variations in the first \(m\) columns and all variations in the \(m+1\)-st column. Selecting one lower-triangular entry per skew direction and that full extra column gives \(m(m+1)/2\) locally independent donor scalars. A bounded controller may send each directly to a different receiver actuator with nonzero amplitude, vanishing at the baseline. The Cartesian reconstruction at fixed receiving frame is an immersion in \(r,\xi\) because these are coordinates for the positive-pivot lower factor. Thus the donor-to-receiver cross block attains rank six or ten, and cannot exceed that count in this fixed-frame construction. At \(D=m\) a single donor frame has smaller tangent dimension, so this witness uses \(D\ge m+1\). Multiple donors or additional transmitted invariants require separate analysis of their joint rank.

For four rows split into two same-feature pairs, two pair frames can support at most six receiver directions in a single fixed-geometry layer. The four-row chart can couple all ten Gram directions including cross-pair entries. Existing banded pair layers can obtain more directions by splitting features, but their independent shape coordinates do not control the full four-row same-feature Gram. The QR frame has a different direct row ordering from the symmetric pair-polar frame. Earlier output rows have access to only the corresponding prefix of the fixed frame. For example, with a fixed earlier input row and only later donor-row variation, its within-group derivative is confined to the first row's ray. Changing grouping, row order or feature chart across layers leaves this single-layer restriction behind. A stack that uses only these left-row transformations preserves the global feature row span.

Both directions use a batched row recurrence of fixed depth \(m\), \(O(m^2D)\) work per group, and one shared attention readout. With fixed widths and factored contextual attention, sequence length work is linear. QR volume factors, positive-definite Cholesky flows, partial-correlation parameterizations, and guarded additive radii are established. The contribution at this stage is the joint recoverability and exact determinant for full same-feature multirow Gram motion with relative shape guarding and tail visibility. Literature priority and competitive model likelihood remain open. [QR volume precedent](https://www.sciencedirect.com/science/article/pii/S0167715210003342) · [Conditional matrix flow](https://proceedings.neurips.cc/paper_files/paper/2023/file/4eef8829319316d0b552328715c836c3-Paper-Conference.pdf) · [Correlation parametrizations](https://www.sciencedirect.com/science/article/pii/S0047259X09000876) · [Pair-polar flow](pair_polar_transport.md) · [Prior scalar tail chart](guarded_additive_radius.md)

The [CPU audit](../../experiments/multirow_chart_checks.py) verifies both inverse compositions, independent inverse log-determinants, complete Jacobian products, parameter derivatives, both group sizes, shifted groups, rank loss, guard transitions, and active donor tails through \(10^{200}\). At four rows and eight features, the default guard is active above \(10^{-6}\) in 97.5% of independent isotropic Gaussian groups and 8.4% of Gaussian groups with a shared component giving pairwise row correlation 0.9. The panels are standardized to the same group radius. The mean guard on the correlated panel is approximately 0.01. In the seeded eight-layer test the maximum relative FP32 error reached \(4.39\times10^{-5}\) at input amplitude 1,000. BF16 reached \(1.31\times10^{-2}\) across the two unit-amplitude cases. These probes establish an activation and arithmetic limitation for the tested settings. [Raw output](../../experiments/results/multirow_chart_checks.json)
