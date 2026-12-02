# Adaptive Gram transport using a moving token subspace

The rank-one map scales the token vector read out by a learned feature direction. The same scale acts on every feature's component in that moving token direction. The feature Gram changes by a rank-one update that may rotate its eigenspaces. The changed statistic admits a quadratic inverse that stays smooth when the projected vector vanishes.

## G1. Forward map and moving Gram

Let \(X\in\mathbb R^{N\times D}\), let \(v\in\mathbb R^D\) with \(\|v\|\le1\), and fix \(|\gamma|\le b<1\). Write

\[
C=X^\top X,\quad z=Xv,\quad s=\|z\|^2,\quad T=\|X\|_F^2,\quad A=1+T,\quad r=1+\gamma s/A .
\]

For \(z\ne0\), let \(\Pi_z=zz^\top/s\). The forward operation and its extension to \(z=0\) are

\[
F(X)=[I+(\sqrt r-1)\Pi_z]X
=X+\frac{\gamma}{A(1+\sqrt r)}\,z(z^\top X).
\]

The last expression is smooth on all of \(\mathbb R^{N\times D}\). It shows that the token scores are signed products \(z_i z_j\). Both the scores and the covector contracted against them depend on \(X\). The sign of \(\gamma\) determines expansion or contraction along the moving direction. In particular

\[
Yv=\sqrt r\,z,\qquad
C_Y=C+\frac{\gamma}{A}(Cv)(Cv)^\top,\qquad
C_Yv=r Cv .
\]

On the positive definite cone the last update is a scalar-damped Riccati step. The precision form follows from the rank-one inverse identity,

\[
C_Y^{-1}=C^{-1}-\frac{\gamma}{A+\gamma s}vv^\top.
\]

The Gram update is meaningful on singular input without needing that precision representation. One can write \(F(X)=X B(C)\) with \(B(C)=I+\gamma v v^\top C/[A(1+\sqrt r)]\), so this is also a lift of the changing statistic in [R1 and R2](recoverable_actions.md).

## G2. Exact inversion on every rank

When \(z\ne0\), decompose the squared energy into the moving direction and its orthogonal complement. Let \(P=\|\Pi_z X\|_F^2\), \(Q=\|(I-\Pi_z)X\|_F^2\), and \(a=1+Q\). The quantities \(\Pi_z,Q,s/P\) remain fixed. On each such ray, the active energy follows

\[
P'=rP=P\left(1+\frac{\gamma(s/P)P}{a+P}\right),\qquad
\frac{dP'}{dP}=1+\gamma(s/P)\frac{P(2a+P)}{(a+P)^2}>0 .
\]

Here \(0<s/P\le1\), and the ratio multiplying \(\gamma\) is at most one. This scalar map sends the positive ray onto itself. The unprojected complement remains the same. When the input has zero projected column the map is the identity.

Recovery does not require the projector. Compute \(z'=Yv\), \(s'=\|z'\|^2\), \(A'=1+\|Y\|_F^2\), and

\[
e'=s'/A',\qquad
h'=\frac{s'A'-\|Y^\top z'\|^2}{(A')^2},\qquad
L=\sqrt{1+4\gamma h'} .
\]

Since \(\|Y^\top z'\|^2=s'P'\), the latter difference equals \(s'a\). Put \(d=r-1\). Since \(rA=A'+da\) and \(s'=rs\), the scalar identity is \(d(1+da/A')=\gamma e'\). Its relevant root is

\[
d=\frac{2\gamma e'}{1+L}.
\]

For a forward image, \(1+2da/A'>0\) by the strict monotonicity of the forward ray map. This picks the continuous root at \(d=0\). Conversely, every output ray belongs to the scalar image, so the formula is defined for all \(Y\) and is the inverse there. The bound \(h'\le P'a/(a+P')^2\le1/4\) gives \(L\ge\sqrt{1-b}\), and \(1+d\ge1-b\) because the recovered value has this forward bound. Thus

\[
F^{-1}(Y)
=Y-\frac{2\gamma}{A'(1+L)\sqrt{1+d}(1+\sqrt{1+d})}\,z'(z'^\top Y)
\]

is smooth even when \(z'=0\). The same scalar recovers the Gram itself:

\[
C=C_Y-\frac{2\gamma}{r A'(1+L)}(C_Yv)(C_Yv)^\top .
\]

## G3. Complete derivative and volume

Set \(\lambda=\gamma/[A(1+\sqrt r)]\). For any perturbation \(H\), the ambient derivative is

\[
DF_X[H]=H+(d\lambda[H])zz^\top X
+\lambda\bigl((Hv)z^\top X+z(Hv)^\top X+zz^\top H\bigr),
\]

where \(dA[H]=2\langle X,H\rangle_F\), \(ds[H]=2\langle z,Hv\rangle\), \(dr[H]=\gamma(ds[H]/A-s\,dA[H]/A^2)\), and \(d\lambda=-\lambda(dA/A+dr/[2\sqrt r(1+\sqrt r)])\). This formula includes the derivative of the moving token direction.

For the determinant, choose a fixed orthogonal feature basis with first vector \(v/\|v\|\) when \(v\ne0\). In those coordinates the first token column is \(l u\) with \(l>0\) and \(u=z/\|z\|\). Decompose every other column as \(u b_j+W_{\perp,j}\) in an orthonormal frame of \(u^\perp\) on a local patch of the sphere. The Euclidean volume factor in the new coordinates is \(l^{N-1}\) times sphere measure and Lebesgue measure on \(l,b,W_\perp\). This follows by the polar change of variables on the first column and an orthogonal change of variables on each remaining column holding \(u\) fixed. When \(N=1\), the direction is a discrete sign and the polar factor is one. When \(D=1\), there are no other columns.

The map fixes \(u,W_\perp\) and scales the \(D\) active variables \(a_{\mathrm{act}}=(l,b)\) by \(\rho=\sqrt r\). This block derivative is \(\rho I+a_{\mathrm{act}}\nabla_{a_{\mathrm{act}}}\rho^\top\). The weighted radial derivative satisfies \(a_{\mathrm{act}}\cdot\nabla s=2s\) and \(a_{\mathrm{act}}\cdot\nabla P=2P\), giving

\[
\det DF(X)
=r^{(N+D-1)/2}\left(1+\frac{\gamma[sA-\|X^\top z\|^2]}{r A^2}\right)>0 .
\]

Indeed the parenthetical factor is the positive radial derivative divided by \(r\). The prefactor includes the polar volume ratio \(l'^{N-1}/l^{N-1}\). If \(z=0\) then \(DF=I\) by the ambient formula, so the stated determinant holds there too. To compute it from the independently sampled output, use \((1+d)A=A'+da=A'(1+L)/2\). The parenthetical factor becomes \(1+4\gamma h'/(1+L)^2\), and the inverse logdet is the negative of that recovered forward logdet. No second application of the Gram transform is needed.

## G4. Conditioning and computation

Write \(U=X/\sqrt{1+\|X\|_F^2}\), \(h=Uv\), and \(e=\|h\|^2\). The forward map is \(X\mapsto A_F(U)X\), with

\[
A_F(U)=I+\frac{\gamma}{1+\sqrt{1+\gamma e}}hh^\top .
\]

The inverse has the same normalized form with its coefficient \(\lambda_I(U)=-2\gamma/[(1+L)\sqrt{1+d}(1+\sqrt{1+d})]\). In those coordinates \(h'=e-\|U^\top h\|^2\). The coefficient functions and their derivatives with respect to the displayed scalar statistics are bounded by constants depending only on \(b\), since \(e\in[0,1]\), \(h'\in[0,1/4]\), and both discriminant and recovered scale have uniform margins. The derivative norms of \(e\) and \(e-\|U^\top h\|^2\) in the Frobenius norm are at most \(2\) and \(6\) respectively when \(\|U\|_F\le1,\|v\|\le1\). The normalized input map obeys \(\|DU(X)\|\le(1+\|X\|_F^2)^{-1/2}\). In the derivative of \(A_F(U)X\) or \(A_I(U)Y\), the factor multiplying the chart derivative is thus bounded since \(\|X\|_F/\sqrt{1+\|X\|_F^2}\le1\). The held-fixed operator norms are at most \(\sqrt{1+b}\) and \(1/\sqrt{1-b}\), respectively. This proves global bi-Lipschitz continuity in the Frobenius norm with constants uniform in \(N,D,X,v\) for fixed \(b\). The proof does not give a dimension-independent bound for an arbitrary learned context function's own derivative, nor a depth-independent bound for a stack.

Two mode contractions and one outer product cost \(O(ND)\) per probe in both directions. The implementation never constructs the square token matrix, the Gram matrix, or a decomposition. It rescales by the maximum absolute entry before squaring to avoid overflow in the statistics. This positive numerical scale algebraically cancels, so its detached implementation does not omit a derivative of the mathematical map. Floating-point output still requires the true output to be representable. Low-precision input uses FP32 internally.

A variant can set \(\gamma=g(u)\) for \(u=z/\|z\|\) and a bounded \(C^1\) function on the sphere. The direction is unchanged, so the same inverse and determinant are valid. The direction derivative changes only the lower-left blocks in the local coordinates used for the volume proof. With a bound on \(\|Dg\|\), the Cartesian correction is \(O(\|z\|^2)\) locally and its angular derivative is \(O(\|z\|)\). It extends with identity differential at \(z=0\), globally \(C^1\). An arbitrary angular function need not give a \(C^2\) extension. The derivative bound includes \(\|Dg\|\), and the cost includes its computation. This extension can use distinct position-dependent query and key representations but still culminates in one scalar and one moving update direction.

## G5. Expressivity and scope

The map preserves token column span and feature row span because it can be written as multiplication by an invertible matrix on either side. Constant-gain models are equivariant under \(O(N)\) and thus also under token permutations. Without group-breaking layers no stack can change either span. The Gram change need not share \(C\)'s eigenspaces. For instance, for two unequal positive diagonal entries of \(C\), picking \(v\) with both coordinates nonzero gives an off-diagonal update for \(\gamma\ne0\). This distinguishes it from a scalar singular-value transform in feature space.

Fix a feature range \(R\) of dimension \(k\) and a Gram positive definite restricted to \(R\). Infinitesimal variation of the gain at zero generates changes \((Cv)(Cv)^\top/(1+\operatorname{tr} C)\) for each \(v\in R\) of norm at most one. Choose a basis of \(R\) and normalized sums of basis pairs. Their outer products span the symmetric matrices on \(R\), and congruence by \(C|_R\) is an invertible linear operation. Compose one layer per spanning direction. At zero gains the derivative in those gains is surjective, so the inverse function theorem supplies a neighborhood within the reachable orbit. The same holds at every Gram in the fixed-range positive definite cone. Orbits of the group generated by these operations and their explicit inverses are all open. Since this cone is connected, there is one orbit. Thus arbitrary Grams within a fixed attainable rank and feature range are reachable by some finite composition, without a depth or approximation-rate guarantee. The result does not imply universality in the token space.

The moving scores are a low-rank alternative to arbitrary pair-addressing attention. For distinct tokens \(i,j\), the derivative of the output row \(Y_i\) with respect to \(X_j\) contains \(\lambda z_i z_j I_D\) plus at most two outer products from the gain and the readout \(v\). This follows directly by differentiating \(Y_i=X_i+\lambda z_i(X^\top z)^\top\). It explains how the layer can be globally contextual while its pairwise score matrix has rank one.

## Prior work and checks

Directional radial flows already apply explicit scalar transports conditioned on retained angles. The present map has a moving projected fibre in matrix space, scales both the projected feature and its correlated companions, and contributes an additional polar volume factor in the full Cartesian space. The \(D=1\) restriction reduces to an ordinary bounded radial warp. Classical low-rank inversion and Woodbury flow layers give close precedents for the efficient algebra. Here the low-rank matrix depends on the state and the inverse additionally recovers its changed gain through the quotient. Targeted searches did not establish priority for the resulting combined map. [Gerdes et al., Analytic Bijections](https://proceedings.mlr.press/v306/gerdes26a.html) · [Lu and Huang, Woodbury Transformations](https://proceedings.neurips.cc/paper_files/paper/2020/hash/3fb04953d95a94367bb133f862402bce-Abstract.html)

The [implementation](../../src/candidates/gram_adaptive.py) and [CPU audit](../../experiments/gram_adaptive_checks.py) cover both directions on independent inputs, explicit full FP64 Jacobians, all tested rank strata, and finite-difference derivatives in parameters and data. The maximum forward logdet discrepancy against the explicit Jacobian was \(1.55\cdot10^{-15}\). The largest condition number among the fixed audit cases was about 1.34. The reported dtype tests include stresses up to \(10^{150}\) in FP64 and \(10^{20}\) in FP32, with reduced-precision tests at scales from 0.01 to 100. [Raw checks](../../experiments/results/gram_adaptive_checks.json)
