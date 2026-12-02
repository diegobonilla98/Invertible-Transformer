# Guarded pair-polar transport with three volume-changing coordinates

## Theorem

Let \(D\ge2\) and fix a matching of the token positions into pairs, leaving unmatched positions fixed. At each pair, arrange its two token rows in \(X_i\in\mathbb R^{2\times D}\). There is a globally \(C^1\) contextual diffeomorphism that changes the two row norms and their correlation independently in a moving pair frame. Its inverse computes all contextual coefficients in one readout, then solves three scalar quadratics per pair in parallel. Its full nonlinear logdet is explicit. At fixed feature and attention widths, local arithmetic is linear in sequence length and needs only two-by-two matrix formulas. The construction permits full-rank value exchange between the two rows of one pair. No Cartesian token or feature block is required to remain unchanged.

### Pair coordinates and recoverable guards

For a full-row-rank pair set \(G_i=X_i X_i^\top\) and \(U_i=G_i^{-1/2}X_i\), so \(U_iU_i^\top=I_2\). Write

\[
t_i=(a_i,b_i,c_i),\qquad
G(t_i)=\begin{pmatrix}
e^{2a_i}&e^{a_i+b_i}\tanh c_i\\
e^{a_i+b_i}\tanh c_i&e^{2b_i}
\end{pmatrix}.
\]

Thus \(a,b\) are log row norms and \(c\) is the inverse hyperbolic tangent of their correlation. The map \(t\mapsto G\) parametrizes all positive definite two-by-two matrices. No eigenvector calculation is needed. By the characteristic identity,

\[
G^{1/2}=\frac{G+\sqrt{\det G}\,I_2}{\sqrt{\operatorname{tr}G+2\sqrt{\det G}}}.
\]

Choose inner intervals \([-A_j,A_j]\) and larger outer intervals \([-B_j,B_j]\), with \(0<A_j<B_j\) for \(j=1,2,3\). Let \(\chi_j\) be a \(C^1\) function into \([0,1]\), identically one on the inner interval and identically zero outside the outer interval. Put \(\gamma_i=\prod_j\chi_j(t_{ij})\). Supply \(S_i=(\gamma_i U_i,\gamma_i)\) to a bounded \(C^1\) noncausal controller over pairs. Define \(S_i=0\) at rank-deficient pairs. The outer box is compact in \(t\), so \(G(t)\) and its inverse are uniformly bounded there. Its image in pair matrices lies at positive Frobenius distance from the rank-deficient locus because the smallest row singular value has a positive lower bound. On a neighborhood of that locus the guard is zero, the contextual signature is constant, and the pair is the identity even when other pairs are active. Untapered individual guard entries generally lack this property and are unsuitable as rank-deficient signatures. There is also no eigenvalue collision singularity. The positive square-root formula is smooth at repeated positive Gram eigenvalues, and the correlation coordinate is smooth through zero.

The controller yields three bounded scalars \(v_{ij}(S)\) for every pair. Use pointwise scalar maps

\[
t'_{ij}=t_{ij}+\gamma_i v_{ij}(S)\psi_j(t_{ij}),
\]

where \(\psi_j\) is a compact \(C^1\) piecewise-quadratic bump on \([-A_j,A_j]\). One choice is \(1-2q^2\) for \(q\le1/2\), \(2(1-q)^2\) for \(1/2<q\le1\), and zero for \(q>1\), with \(q=|t_{ij}|/A_j\). It has \(\|\psi_j'\|_\infty=2/A_j\). Impose \(|v_{ij}|\le v_j<A_j/2\). For a frozen gain this is an increasing bijection with derivative at least \(1-2v_j/A_j>0\), and it carries its inner interval onto itself. Thus \(\chi_j(t'_{ij})=\chi_j(t_{ij})\) for every coordinate, including on the guard transition. Set

\[
Y_i=G(t'_i)^{1/2}U_i.
\]

It follows exactly that \(Y_iY_i^\top=G(t'_i)\) and that the row-polar frame of \(Y_i\) is \(U_i\). The inverse therefore computes \(U_i,t'_i,\gamma_i,S_i\) from the output, evaluates the same controller, and recovers all three inputs with the increasing scalar quadratic inverse in their selected bins. In a bin with polynomial \(y_k+m_k h+d_kh^2\), that inverse is \(h=2(y-y_k)/(m_k+\sqrt{m_k^2+4d_k(y-y_k)})\). All parts of the inverse use the original learned parameters. The rank-deficient identity branch is the same in both directions. The positive scalar margins, compact support, and identically zero correction near rank loss make both Cartesian maps globally \(C^1\).

The abstract step that recovers all guards and reconstructs both composition directions is checked in Lean. The check assumes the scalar support and inverse laws. [Lean code and verification scope](../formal/README.md)

### Full nonlinear determinant

Write the Gram–Schmidt coordinates of the rows as \(x_1=l u\) and \(x_2=t u+qv\) with \(l,q>0\) and orthonormal \(u,v\). The ambient volume element in these coordinates is proportional to \(l^{D-1}q^{D-2}\,dl\,dt\,dq\,d\nu(u,v)\), by polar coordinates in \(\mathbb R^D\) and then in \(u^\perp\). The map \((l,t,q)\mapsto(G_{11},G_{12},G_{22})=(l^2,lt,t^2+q^2)\) has determinant \(4l^2q\). This gives a factor \((\det G)^{(D-3)/2}\) against Lebesgue measure on the three Gram entries and uniform frame measure. The row-polar frame differs from the Gram–Schmidt frame by an orthogonal two-by-two matrix fixed at each \(G\). It preserves the uniform frame measure. Indeed the resulting frame measure remains invariant under the transitive right action of \(O(D)\), which commutes with the row rotation. This argument also covers \(D=2\), when the second sphere in the polar calculation has two points.

The Gram chart has entry determinant \(4e^{3(a+b)}\operatorname{sech}^2c\) and \(\det G=e^{2(a+b)}\operatorname{sech}^2c\). Thus the chart volume density is proportional to

\[
\omega(a,b,c)=e^{D(a+b)}\operatorname{sech}^{D-1}c.
\]

At a regular pair, fix the frame and mark as active each scalar coordinate inside its inner interval. With \(q_{ij}=\gamma_i v_{ij}(S)\), the complete differential in this chart is

\[
dt'_{ij}=(1+q_{ij}\psi_j'(t_{ij}))dt_{ij}
+\psi_j(t_{ij})\bigl(v_{ij}(S)d\gamma_i+\gamma_i Dv_{ij}(S)[dS]\bigr),\quad
dS_i=(U_i d\gamma_i+\gamma_i dU_i, d\gamma_i),
\]

where \(d\gamma_i=\sum_j\chi_j'(t_{ij})\prod_{k\ne j}\chi_k(t_{ik})\,dt_{ij}\). In particular this accounts for each of the two log norms and the correlation, including when a transition of any of them changes every pair's context. All active inputs have zero guard differential. Inactive coordinates and frames have identity outputs, while derivatives through them enter only below the corresponding identity blocks. The active-to-active derivative is diagonal with entries \(1+q_{ij}\psi'_j(t_{ij})\). At support endpoints both \(\psi_j\) and \(\psi'_j\) vanish, and the guard derivative vanishes at its plateau boundaries. This makes different active-coordinate selections give the same determinant there. Knots and rank loss are covered by continuity. Consequently

\[
\log|\det DF(X)|=\sum_{\text{regular }i}\left[
D\bigl((a'_i+b'_i)-(a_i+b_i)\bigr)
+(D-1)\log\frac{\operatorname{sech}c'_i}{\operatorname{sech}c_i}
+\sum_{j=1}^3\log\bigl(1+\gamma_i v_{ij}(S)\psi_j'(t_{ij})\bigr)
\right].
\]

The inverse negates this formula using the recovered coordinates. Pairs with zero guard can skip matrix and chart work in the action and contribute zero logdet, while still affecting the attention through any explicitly supplied deterministic position attributes. A controller whose Euclidean operator norm of the derivative is uniformly bounded in pair count gives forward and inverse norm bounds uniform in sequence length. To see this, on the bounded regular support both chart derivatives and inverse-chart derivatives have uniform per-pair bounds. Their direct-sum operators have the same bounds independently of pair count. Composition with the uniformly Lipschitz controller, fixed scalar slope margins and the identity outside support gives bounded full derivatives in both directions. Bounded normalized positive factored attention has this controller bound under fixed widths and bounded projections.

### Work and storage

With \(P=\lfloor N/2\rfloor\), the pair tensor has shape \(P\times2\times D\). For a nonskipped pair, forming its three Gram entries needs \(3D\) multiplications and \(3(D-1)\) additions. Applying its explicit inverse square root to form \(U\) takes \(4D\) multiplications and \(2D\) additions, and multiplying by the new square root takes the same. Tapering the frame for the contextual signature uses \(2D\) further multiplications. This is \(13D\) multiplications and \(7D-3\) additions per transformed pair, plus a fixed number of scalar and two-by-two operations for the guards, log norms, correlation, square roots, bin selection, three scalar maps and logdet. The inverse performs the same three contractions and replaces the scalar forward evaluations by three quadratic inverses. These are arithmetic counts for a straightforward implementation, with transcendental-function costs and memory traffic separate. Pair gather and scattering cost \(O(ND)\) data movement.

For signature width \(S=2D+1+p\) with \(p\) known positional coordinates, \(H\) heads and head width \(w\), linear Q/K/V projections use \(3P H w S\) multiplications. Each normalized factored head forms a \(w\times w\) key-value moment and a length-\(w\) key sum. Applying these moments to the queries uses another \(O(PHw^2)\) arithmetic. The gain readout to three scalars uses \(3P H w\) multiplications. Working storage is \(O(P(D+Hw)+Hw^2)\) excluding parameters, plus fixed-size coordinate tables per pair. There is no factorization of a matrix with dimension growing in \(D\) or \(N\). Both directions have the same asymptotic arithmetic and use the same pairwise parallel schedule.

### Full-rank local token exchange and a remote restriction

Consider one regular pair with \(X_1=e_1^\top\), \(X_2=e_2^\top\) and inner intervals containing \(t=0\). At this point all guards equal one and \(G=I_2\). Choose \(v_1=\epsilon\gamma\langle U_2,e_1\rangle\) as a linear readout of the tapered frame, \(v_2=0\), and a constant \(v_3=c_*\ne0\) strictly inside the amplitude margin, where \(\epsilon\ne0\) is also within its amplitude margin. The first coefficient is bounded because each row of \(U\) is unit and \(\gamma\le1\). Then \(a'=b'=0\), \(c'=c_*\), and \(G(t')_{12}=\rho=\tanh c_*\ne0\). To analyze the derivative from input row two to output row one, take a perturbation \(h\) of row two.

- If \(h\perp e_1,e_2\), then \(DG[h]=0\) and \(DU_2[h]=h\). No chart coordinate changes to first order. The output row-one derivative is \(G(t')^{1/2}_{12}h\), with a nonzero scalar coefficient.
- If \(h=e_2\), then \(DU[h]=0\) and only the input log norm \(b\) changes at unit speed. The output row-one norm is constant. Its second coefficient in the \((e_1,e_2)\) plane is \(\rho e^b /\sqrt{1+e^{2b}+2e^b\sqrt{1-\rho^2}}\), whose derivative at zero is half its nonzero value. This supplies the remaining tangent direction of row one's norm sphere.
- If \(h=e_1\), differentiating \(G^{-1/2}X\) at \(G=I_2\) gives \(DU_2[h]=e_1/2\). The output row-one log norm then has derivative \(\epsilon/2\), using \(\psi_1(0)=1\). This supplies a nonzero normal component.

The output directions above span \(\mathbb R^D\). The off-token block therefore has rank \(D\) at this witness, including for \(D=2\). Independently choosing three small biases also permits any sufficiently small change of the three Gram coordinates at an interior input. It replaces the existing moving rank-two map's common scale and permits coherent mixing of two entire token rows. For an input perturbation in a different pair, the receiver's frame is fixed and its output can change only through the three Gram coordinates. That off-pair block has rank at most three in a single stage, independent of attention width. Changing the matching across stages supplies additional direct exchange paths.

### Limits and relation to existing candidates

For a pure stack of these layers, take \(R\) to be the maximum outer row-norm bound \(\exp(B_j)\) over both row roles and every layer. For each token \(i\), \(\|X_i\|\ge R\) is invariant throughout the stack. When the event holds, every pair involving \(i\) has zero guard, and the layer returns \(X_i\) exactly. When \(\|X_i\|<R\), its norm coordinate is either unchanged or transported within an inner interval strictly below \(R\). Unmatched tokens are unchanged. Consequently the whole subset of oversized tokens stays fixed. If two inputs agree except at one token which is oversized in both, their other outputs agree. The pair containing that token always has zero guard and identical deterministic positions, and its partner is unchanged. The other pairs then have identical contextual inputs and outputs, which propagates through all layers.

The proof gives a distributional obstruction even when the prescribed matching changes at every layer. For any event defined by the exact oversized mask, its probability is identical under the base distribution and any transport from the pure stack. For example, take \(D=4\), \(N=12\) and \(B_a=B_b=1.5\) in all layers. With independent tokens and isotropic Gaussian coordinate scale \(s\), the probability of at least one oversized token is \(1-(1-p_s)^{12}\), where \(p_s=e^{-q_s}(1+q_s)\) and \(q_s=e^3/(2s^2)\). The absolute difference between these probabilities at \(s=1\) and \(s=2\) is a total-variation lower bound for fitting the latter with the former base and any such stack. Shared scalar and affine feature charts can break the mask invariant since they can move token norms across \(R\). [Depth and extreme-input replay](../../experiments/results/pair_polar_tail_checks.json)

Each pair preserves its row span and rank. Every pure stack of such pair transport preserves the global feature row span, even across different matchings. The fixed guard box makes all pairs sufficiently close to rank loss identity and limits the active scale range. Tight boxes can suppress learning when neighboring image patches are nearly collinear or have disparate energies. Broad boxes admit ill-conditioned local charts. An observed guard-occupancy report and controlled Jacobian sweep would be needed before image training, alongside sensitivity to a change of matching. An invertible feature-scale and bias chart can change the input distribution's occupancy of the guard range. The design combines known scalar transports with a two-row polar quotient and a recoverable compact guard. This note establishes the formulas, local exchange witness and remote rank restriction without claiming literature priority or empirical advantage. [Common moving-span scale](gram_span.md) · [Existing one-direction grouped spline](grouped_moving_fibre_spline.md) · [Volume-preserving paired rotations](paired_token_rotation.md)

A separate CPU prototype tested nine FP64 fixtures covering repeated Gram eigenvalues, both guard boundaries, guard transition, exact and near rank loss, an unmatched token, \(D=2\), and input magnitudes \(10^{200}\) and \(10^{-230}\) outside the active box. Maximal two-sided relative reconstruction error was \(4.74\cdot10^{-16}\). Complete forward and inverse logdet discrepancies were at most \(2.00\cdot10^{-15}\); the inverse Jacobian product error was at most \(6.38\cdot10^{-16}\). In a two-pair fixture the active-to-remote Jacobian block had rank three. Changing each one of the remote Gram chart coordinates separately with its frame fixed gave receiver derivative norm 0.0348 to 0.0357 and agreement with central differences within \(1.43\cdot10^{-11}\). The local token derivative witness gave rank 2, 4 and 12 at the respective feature widths, with minimum cross-token singular value 0.0543 for these parameter settings. This is a fixed-parameter audit on selected examples. [Executable prototype and audit](../../experiments/pair_polar_transport_checks.py) · [Raw audit](../../experiments/results/pair_polar_transport_checks.json)
