# Exact value transport on a recoverable family of fibres

## What recoverability requires

Let \(\pi:X\to S\) and \(\rho:Y\to T\) be onto their indicated images, with \(X_s=\pi^{-1}(s)\), \(Y_t=\rho^{-1}(t)\). Suppose that \(\eta:S\to T\) is bijective and that a prescribed map \(f_s:X_s\to Y_{\eta(s)}\) is bijective for every \(s\). Then \(F(x)=f_{\pi(x)}(x)\) has

\[
F^{-1}(y)=f_{\eta^{-1}(\rho(y))}^{-1}(y).
\]

Substitution gives both compositions, even on singular fibres. Conversely, if each fibre map is onto its specified fibre and injective there, two base points with the same image give two preimages of every point in that target fibre. A missing target base point leaves a whole fibre uncovered. This proves necessity under the onto-fibre hypothesis. Computable inversion additionally requires executable inverses for the base and the fibre maps. No composition law for the family is used.

On oriented or unoriented Riemannian manifolds with regular submersions of equal base dimension, split each tangent space orthogonally into its vertical kernel and its normal complement. Take \(J_\pi=\sqrt{\det(D\pi D\pi^*)}\), and likewise for \(\rho\). Differentiating \(\rho F=\eta\pi\) gives a block triangular derivative with vertical block \(D^Vf_s\). In orthonormal normal frames its transverse block has absolute determinant \(|\det D\eta|J_\pi(x)/J_\rho(Fx)\). Hence the ambient volume factor is

\[
 |\det DF(x)|=|\det D^V f_s(x)|\,|\det D\eta(s)|\,J_\pi(x)/J_\rho(Fx).
\]

This is the local change of variables underlying disintegration by the coarea formula. Local compatible foliation charts suffice for this differential statement. Inversion across charts still requires globally identifiable fibres. At a critical point the ratio can be \(0/0\); continuity or a separate proof is needed. A simple check is \(\pi(u,v)=e^u v,\ F(u,v)=(u+c,\alpha e^{-c}v)\) with \(\alpha>0\). The normal-volume ratio generally differs from one even though the ambient determinant is the constant \(\alpha e^{-c}\). [Nicolaescu, *The coarea formula*](https://www3.nd.edu/~lnicolae/Coarea.pdf)

The archive has a complementary proof valid on singular strata. For a smooth parameter family \(T_c\), assume \(\pi T_c=R_c\pi\) on the domain, with invertible frozen derivatives \(P=D_xT_c\) and \(Q=D_sR_c\), and set \(c=a(s)\). Let \(V=D\pi\), \(U=P^{-1}\partial_s T_{a(s)}(x)\), varying only the parameter in the partial derivative. Then \(DF=P(I+UV)\). Differentiation first in the parameter and then in the frozen input gives \(D\eta=Q+D\pi(Fx)PU=Q(I+VU)\). Sylvester's determinant identity proves the archive's signed identity \(\det DF=\det P\det D\eta/\det Q\). This only uses a compatible *family*, so absence of a group law does not invalidate it. If the set of attainable statistics has empty interior, these derivatives refer to the smooth ambient extensions in the hypothesis. Local fibre inverses alone do not automatically supply such extensions. [Archived theorem and hypotheses](../../proofs/derivations/recoverable_actions.md)

Moving a statistic enlarges the attainable pushforwards of its marginal: an invariant statistic cannot change its own law. On a product chart, any skew product \(F(s,v)=(\eta(s),f_s(v))\) factors as an invariant-base fibre update followed by \((s,v)\mapsto(\eta(s),v)\). Thus base motion alone gives no new payload directions in that chart in one step. Compositions that change the analysis chart let earlier payloads determine later routes. A general foliation need not admit the product lift used in this argument.

## A rational transform that carries the actual donor vector

A token contributes two scalar address coordinates and \(2p\) real payload coordinates. Work in a unit-Jacobian chart \(s=a+\tanh(Wv+b)\). Compute one query position and one key position per token from \(s\) by two learned affine readouts. Move the statistic independently by

\[
 s'_1=s_1+h\tanh s_2,\qquad
 s'_2=s_2\exp(g\tanh s'_1)+j\tanh s'_1.
\]

This has a parallel two-step inverse and logdet \(\sum_i g\tanh s'_{1i}\). It can move both statistic coordinates. Raw addresses are recovered at the end of each direction by subtracting the chart readout of the output payload. The layer has an explicit computational split in chart coordinates and uses all its coordinates in the output.

Let \(K_{ij}=(1+|q_i-k_j|)\exp(-|q_i-k_j|)\) and \(C=D_q^{-1/2}KD_k^{-1/2}\), where the degrees are row and column sums plus \(10^{-3}\). These strictly positive regularized degrees also allow disconnected numerical tails. For any vectors \(u,v\), apply weighted Cauchy–Schwarz to \(\sum K_{ij}u_iv_j/\sqrt{D_{qi}D_{kj}}\) to obtain \(\|C\|_2\le1\). Form the real skew matrix \(S=\left[\begin{smallmatrix}0&C\\-C^\top&0\end{smallmatrix}\right]\) on the two payload registers, each with \(N\) rows and \(p\) channels. Set

\[
 M=(I-bS)^{-1}(I+aS),\quad v'=Mv,\qquad
 \ell_v=p\{\log\det(I+aS)-\log\det(I-bS)\}.
\]

Each singular mode of \(C\) gives a real two-plane of \(S\) with eigenvalues \(\pm i\sigma\). Every denominator is invertible for every real gain. Swapping \((a,b)\) for \((-b,-a)\) gives the inverse. The singular magnitude of \(M\) on that plane is \(\sqrt{(1+a^2\sigma^2)/(1+b^2\sigma^2)}\). If \(a=b\) the map is an orthogonal Cayley transform. Independent gains provide address-dependent volume. The complete nonlinear determinant in raw Cartesian coordinates is the sum of \(\ell_v\) and the moving-statistic logdet, including at ties and coincident raw inputs. The Matérn-3/2 function is \(C^2\) across zero distance. The finite-dimensional maps are global \(C^2\) diffeomorphisms; no infinite smoothness is asserted.

At frozen addresses the left register reads every right-bank value through

\[
 M_{LR}=(a+b)(I+b^2 CC^\top)^{-1}C .
\]

Its singular values are \(|a+b|\sigma/(1+b^2\sigma^2)\). This distinguishes direct signed payload transport from changing a local transformation parameter when another token moves. If key coordinates are widely separated and queries are their arbitrary permutation, \(C\to P/(1+10^{-3})\). Taking \(a=b=1.001\) approaches a simultaneous signed exchange of every payload coordinate. If all addresses coincide, the cross-bank read instead has rank one per feature. Actual independent address selection and the spectrum on the test distribution determine which regime is relevant.

## Why the direct solve can be inexpensive, and which cuts stay weak

Sort the union of query and key locations. On any split in address order, for a left point \(u\le c\) and right point \(w\ge c\) the scalar kernel factors exactly into two terms,

\[
 k(w-u)=e^{-(c-u)}[1+c-u,\ 1]\cdot e^{-(w-c)}[1,\ w-c].
\]

Two types of edges, query-to-key and key-to-query, give \(S_{LR}=UV^\top\) with four columns, after degree scaling. Within each tree leaf the code forms only a small dense block. The same factors multiply the vector of ones to recover the degrees before scaling. Take \(D=I-bS,\ D_L,D_R\) its diagonal principal blocks. If \(P=bD_L^{-1}U,\ Q=bD_R^{-1}V,\ H_L=U^\top P,\ H_R=V^\top Q\), first solve each child for its own right-hand side and these bases. The interface coordinates satisfy

\[
 (I+H_LH_R)t_L=U^\top z_L+H_LV^\top z_R,\quad
 t_R=V^\top z_R-H_Rt_L .
\]

The result is \((z_L+Pt_R,z_R-Qt_L)\). The determinant is \(\det D_L\det D_R\det(I+H_LH_R)\). This follows by eliminating the two interface unknowns, or by the block determinant identity. Principal blocks are identity minus a real skew matrix, hence nonsingular, as is the full block. Padding adds decoupled identity dimensions. The implemented binary tree batches all nodes at one level and carries ancestor basis columns into each child. With constant leaf width and interface rank, the work is \(O(Np\log N+N\log^2 N)\) including sorting for fixed precision in a comparison model (sorting takes \(O(N\log N)\) comparisons). Persistent factor storage is \(O(N\log N)\); backward and temporaries also depend on depth and payload width. The solver has logarithmically many dependent tree levels plus sorting and within-level reductions. No convergence tolerance, cached forward activations at inference, or token-by-token inverse is required. [Implementation](../../src/candidates/addressed_matern.py)

This structure imposes an exact restriction. For \(b\ne0\), \(M=-(a/b)I+(1+a/b)D^{-1}\). The off-diagonal block of \(D^{-1}\) equals \(-D_L^{-1}D_{LR}\) times an invertible Schur inverse. Thus the sorted cross-cut rank of \(M\) equals that of \(S\) when \(a+b\ne0\), at most four, or \(4p\) after feature replication. At \(b=0\) the same follows directly. The bound concerns frozen addresses. All \(N\) matched donor modes may cross a *bank* cut because their locations interleave in sorted order. The apparently conflicting full-rank and low-rank results measure different cuts.

## Overlapping heads

For each head take a normalized kernel \(C_h\) at its own learned positions and two feature directions \(u_h,w_h\). Replace the cross-bank block by \(B=\sum_h C_h\otimes u_hw_h^\top\) and its opposite by \(-B^\top\). The same rational proof applies on the full \(2Np\)-space without any orthogonality or commutativity among heads. The determinant now refers to that full generator with no outside factor \(p\). Fixed-address singular values of \(B\) determine transport and volume. The reference implementation uses a dense solve. Independent learned address orders generally lack a shared rank-four tree; the fast single-order cost cannot be transferred to this general case. A shared order and low-rank feature directions would bound each ordered interface rank by four times the number of heads.

## Stability and the price of a global guard

Uniformly bounded fibre singular values do not uniformly condition the full layer. For \(F(s,v)=(\eta(s),M(s)v)\), take fixed \(s_0,s_1\) and \(v=tw\). A finite global Lipschitz constant forces \(t\|(M(s_0)-M(s_1))w\|\) to remain bounded independently of \(t\), hence \(M(s_0)=M(s_1)\). The same argument applies to a nonconstant leading linear action plus sublinear remainders along rays. For the unguarded address update itself, setting \(s'_1=0\) gives \(\partial s'_2/\partial s_1=g s_2+j\), also unbounded for \(g\ne0\). Both mechanisms act in the measured digit model.

The separate guarded implementation uses an orthogonal Cayley step with gain \(\alpha(E)=t/\sqrt{1+E/R^2}\), \(E=\|v\|^2\). It then scales by \(c=\sqrt{1+\delta/(1+E)}\), \(|\delta|\le0.8\). The output energy \(\tilde E=E+\delta E/(1+E)\) is strictly increasing, and its inverse is the nonnegative root of a quadratic. Recover energy first, undo the scale and negate the Cayley gain. The Jacobian in polar variables is triangular, since all angular derivatives through energy are off diagonal. The Euclidean logdet equals \((m-2)\log c+\log(1+\delta/(1+E)^2)\) for \(m=2Np\), extended by continuity at the origin. At zero its value is \(m\log c\).

For fixed bounded gains the orthogonal payload action has bounded address sensitivity independent of \(N\): \(|k'|\le k\) bounds degree and affinity log derivatives, \(\|dC\|_2\le 2(\|dq\|_\infty+\|dk\|_\infty)\), and \(|\alpha|\sqrt E\le |t|R\). Its radial derivative is bounded by the same differentiation of the Cayley solve, with bounded \(E|\partial_E\alpha|\). The radial map and its inverse have bounded derivative for the stated gain range. A complete globally bounded layer also needs a globally bi-Lipschitz base update, such as two additive tanh shears, and bounded chart derivatives.

There is a quantitative obstruction. The Cayley angle at energy \(E\) gives \(\|(O-I)v\|\le2|\alpha|\sqrt E\) as \(\|S\|\le1\). Radial displacement is bounded by \(|\delta|/[2(1+\sqrt{1-|\delta|})]\). Thus total displacement is bounded independently of \(N,p\) for fixed \(R,t\). An extensive signed swap on typical independent unit-variance payloads moves order \(\sqrt{Np}\). This particular global guard loses per-coordinate transfer as dimension grows. Local guards, alternative routing algebras and alternative stability norms require their own analysis. The unguarded and guarded maps represent different trade-offs.

## Precedents and scope

Orthogonal self-attention, Cayley parameterizations of neural operators, and invertible masked attention already have primary precedents. The skew seed is the identity-value case of the orthogonal-attention construction. [Zhang and Martens](https://arxiv.org/abs/2602.05996) · [Trockman and Kolter](https://arxiv.org/abs/2104.07167) · [Sukthanker et al.](https://arxiv.org/abs/2106.03959)

The Matérn rank-two representation is established in Gaussian-process computation. Hierarchical direct solvers and bidirectional quasiseparable sequence mixers also precede this work. The present derivation adapts these structures to independently addressed query and key registers, a signed skew generator and an ambient flow determinant. It establishes a construction within this repository. Historical priority for the combination is open. [Delisle et al., Appendix A.1](https://doi.org/10.1051/0004-6361/202141949) · [Hierarchical factorizations](https://arxiv.org/abs/1405.0223) · [Hwang et al., Hydra](https://arxiv.org/abs/2407.09941)
