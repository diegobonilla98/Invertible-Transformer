# Mean-mode conjugation of spherical-fibre attention

The construction and the claims here concern [MixedTorus](../../src/architectures/hybrid.py). They add an explicit dense token interaction to the angular primitive developed in [the spherical-fibre derivation](torus.md).

## M1. Complete algebra, determinant, and conditioning

For tokens in \(\mathbb R^D\), write \(P=\mathbf 1\mathbf 1^\top/N\) and \(\Lambda=\operatorname{diag}(\lambda_1,\ldots,\lambda_D)\), with \(\lambda_f>0\). Define the invertible operator

\[
L_\Lambda X=(I-P)X+PX\Lambda.
\]

It preserves the mean-zero modes and scales each mean feature. Its inverse is \(L_{\Lambda^{-1}}\), and its determinant on \(\mathbb R^{N\times D}\) is \(\prod_f\lambda_f\). The implemented layer is \(G=L_\Lambda^{-1} T L_\Lambda\), where \(T\) is the elliptic spherical-fibre attention with associative or softmax weights. It learns \(\lambda_f=\exp(\tanh a_f)\) separately for each feature. The inverse is exactly \(L_\Lambda^{-1}T^{-1}L_\Lambda\). Chain-rule application gives \(\log\det DG(X)=\log\det DT(L_\Lambda X)\), because the two linear factors cancel. The added computation is \(O(ND)\) work and memory in either direction. A fixed sequence-position scheme remains fixed through inversion, while the mean operator itself commutes with every permutation of the token indices.

\[
\|DG(X)\|,\ \|DG^{-1}(X)\|\leq
\kappa(L_\Lambda) \max(\operatorname{Lip}(T),\operatorname{Lip}(T^{-1})),
\quad
\kappa(L_\Lambda)\leq
\frac{\max(1,\max_f\lambda_f)}{\min(1,\min_f\lambda_f)}<e^2 .
\]

The ambient upper and lower singular-value bounds are therefore uniform over inputs and sequence lengths for fixed learned weights. These bounds are per-layer and compose multiplicatively.

## M2. A full-rank off-diagonal Jacobian block

Take \(N=D=2\) and choose the isotropic member \(\Lambda=2I\), achievable with \(a_f=\operatorname{artanh}(\log 2)\). The mean token matrix and its inverse are

\[
L=\begin{pmatrix}3/2&1/2\\1/2&3/2\end{pmatrix},
\qquad L^{-1}=\begin{pmatrix}3/4&-1/4\\-1/4&3/4\end{pmatrix}.
\]

With constant raw attention output the angular map applies the same tokenwise map \(f\) to both mixed tokens \(z_1,z_2\). Its cross-token block in \(G\) is

\[
D_{x_2} G_1=\tfrac{3}{8}\big[Df(z_1)-Df(z_2)\big].
\]

For the implemented elliptic map choose the output projection weights to be zero and output bias \(u=(t,0)\). This induces \(c=O(t)\) and rotation angle \(\theta(z)=\pi t e(1-e)+O(t^3)\). The two Möbius charts cancel at first order, so for the planar rotation generator \(J\),

\[
f_t(z)=z+t\pi e(1-e)Jz+O(t^2)
\]

sufficiently near \(z_1=(0,1)\) with the remainder controlled also in first derivative as a function of \(z\). At \(z_1\), \(e=1/2\) and \(D[e(1-e)]=0\), hence \(Df_t(z_1)-I=t(\pi/4)J+O(t^2)\). At \(z_2=0\) the derivative is \(I\) for every \(t\), because the Möbius corrections and the rotation departure from the identity vanish to second order in \(z\). Thus

\[
\det(D_{x_2}G_1)=\tfrac{9}{64}t^2(\pi/4)^2+O(t^3)>0
\]

for all sufficiently small nonzero \(t\). This establishes full cross-token rank and transfer of any nonzero infinitesimal phase perturbation at this input, even though the original \(T\) sees only mixed-state block radii across tokens. By continuity full rank survives sufficiently small content-dependent perturbations of the attention weights.

An exact rational witness for the *hyperbolic* spherical map at the same mixed inputs uses \(c=(1,0)\). Direct differentiation gives

\[
Df(0,1)-I=\frac1{25}\begin{pmatrix}-16&20\\-12&-10\end{pmatrix},
\qquad \det(D_{x_2}G_1)=\frac{9}{100}.
\]

The rational calculation gives a separate check of the mechanism; the implemented MixedTorus uses the elliptic map and the preceding asymptotic proof.

## M3. Surviving invariants at fixed and changing mean scales

Each individual \(G\) preserves the mixed radii \(\|(L_\Lambda X)_{ig}\|\) and retains the angular product structure in the mixed chart. Stacking the same \(\Lambda\) preserves these radii exactly, regardless of contextual parameters or whether the angular maps are elliptic. If a target \(Y_*\) has a different mixed radius at an input \(X\), this gives the pointwise lower bound

\[
\|G(X)-Y_*\|_F\ \geq\
\frac{|\|(L_\Lambda Y_*)_{ig}\|-\|(L_\Lambda X)_{ig}\||}{\|L_\Lambda\|}
\]

for the single layer or any stack sharing \(\Lambda\).

For \(N=2\), write the two original tokens as \(m+\Delta,m-\Delta\). Their mixed counterparts are \(m\Lambda+\Delta,m\Lambda-\Delta\), so for each feature group \(g\)

\[
\|(L_\Lambda X)_{1g}\|^2-\|(L_\Lambda X)_{2g}\|^2
=\sum_{f\in g}\lambda_f(x_{1f}^2-x_{2f}^2).
\]

The right side is a weighted difference of original squared features, preserved by a layer with that choice of \(\Lambda\). In particular all isotropic mean scalings share the unweighted per-group difference, even when the isotropic scale changes between layers. With different nonproportional anisotropic scales this calculation alone supplies no common weighted difference.

For \(N\geq3\), consider the family of angular actions admitting independent infinitesimal planar rotations at all token slots, together with a mean-conjugated copy at any fixed isotropic \(\lambda>0\), \(\lambda\ne1\). In a two-feature group, their only common weighted-energy invariant \(\sum_i w_i\|x_i\|^2\) has all \(w_i=0\). Indeed, in the mixed coordinates the form is represented by \(L^{-1}\operatorname{diag}(w)L^{-1}\). Invariance under arbitrary independent planar rotations for all inputs forces the scalar token matrix to be diagonal. Writing \(L^{-1}=I+\gamma P\), \(\gamma=\lambda^{-1}-1\), its off-diagonal entries are \(\gamma(w_i+w_j)/N+\gamma^2\sum_k w_k/N^2\). Equating them all to zero forces \(w_i=w_j\) for \(N\geq3\), then \(\gamma(2+\gamma)w_i=0\). Since \(\gamma>-1\) and \(\gamma\ne0\), all these weights vanish. This statement concerns weighted-energy functions; more general invariants require other arguments.

## M4. Local exact point reachability for the two-feature family

Take \(D=2\), \(N\geq3\), and write \(x_i=(q_i,p_i)\). Set \(\bar x=N^{-1}\sum_i x_i\) and \(d_i=x_i^\top J\bar x\). Assume \(d_i\ne0\) for every \(i\), and \(\mathbf 1\notin\operatorname{span}(q,p)\). These assumptions hold on an open dense set. For example, take all \(p_i\) nonzero and with zero sum, choose \(q\) so its mean is nonzero and \((q,p,\mathbf1)\) are independent, then each \(d_i\) is nonzero. The failed conditions are contained in the zero sets of nonzero polynomials. Choose any two distinct isotropic scales \(\lambda_1,\lambda_2\ne1\) in the admissible interval. The set of outputs reachable from \(X\) by composing a raw positional elliptic layer and a layer conjugated by each of \(L_{\lambda_1},L_{\lambda_2}\) contains a neighborhood of \(X\), allowing independently chosen layer parameters and width \(w\geq N\).

**Infinitesimal controllability.** In a nonzero token, the first-order elliptic action with raw output \((t_i,0)\) is a positive scalar multiple of \(t_i J x_i\). All original and mixed tokens here are nonzero: a zero \(x_i\) or zero \(x_i+(\lambda-1)\bar x\) would force \(d_i=0\). Consequently the raw layer gives all original angular tangent directions. For the conjugated layers apply the projection \(\delta x_i\mapsto x_i^\top\delta x_i\), whose kernel equals these angular directions. Put \(A_{ij}=x_i^\top Jx_j\), \(d=A\mathbf 1/N\), \(\beta=\lambda-1\), and \(\gamma=\lambda^{-1}-1\). The projected infinitesimal field obtained by controlling mixed token \(j\) in direction \(J(x_j+\beta\bar x)\) has entry \((\delta_{ij}+\gamma/N)(A_{ij}+\beta d_i)\). Scaling the controls to remove their nonzero elliptic angle coefficients yields the radial action matrix

\[
M(\lambda)=\beta(C+\lambda^{-1}B),\quad
C=\operatorname{diag}(d)(I-P),\quad B=(d\mathbf 1^\top-A)/N.
\]

The column span of \([M(\lambda_1),M(\lambda_2)]\) equals that of \([C,B]\). The only possible common left-kernel direction is proportional to \(h=(1/d_i)_i\), since \(C\) has rank \(N-1\). But \(h^\top B=0\) would give \(h^\top A=N\mathbf1^\top\), impossible because the row space of \(A\) lies in \(\operatorname{span}(q,p)\). The two conjugated layers therefore supply all radial directions modulo the raw angular ones.

**Availability of independent position controls in the implementation.** At a fixed \(N\), the position coordinates \((\sin p_i,\cos p_i)\) are distinct. A scalar projection can separate all positions, by avoiding finitely many orthogonality directions. Let \(s_i\) list the resulting scalar positions in increasing order. Shared value features can produce an \(N\times N\) invertible matrix by using one constant nonzero component and \(N-1\) features \(\tanh(k(s_i-t_j))\) with thresholds \(t_j\) between successive positions. The limiting step columns and constant column are independent, so a sufficiently large finite \(k\) suffices. For the positive dot-product kernel choose shared query and key components from the same threshold family, followed by \(1+q/2\); the constant column and shifted step columns retain full rank, giving a positive definite unnormalized Gram matrix. For softmax, choose equal queries and keys with distinct vectors \(q_i\). The exponential dot-product matrix is strictly positive definite: its power-series quadratic form is a positive sum of squared tensor moments, and vanishing all these moments implies vanishing coefficients by projecting the distinct \(q_i\) onto one separating direction and using a Vandermonde system. Dividing by row sums preserves invertibility in both cases. Multiplying the resulting attention matrix by the full-rank value matrix gives \(N\) independent token controls through the trainable output projection. Other heads' output coefficients can be set to zero.

At zero output control each layer is the identity. The derivative of the three-layer composition with respect to the independent position-controlled output coefficients is the sum of the above tangent spaces, hence has rank \(2N\). The finite-dimensional submersion theorem gives a reachable neighborhood. This is exact local interpolation at one generic input, with fixed-length, width-growing positional controls. It does not quantify the neighborhood or imply approximation of a transport on many inputs by one set of parameters. \(\square\)

## M5. Simultaneous local interpolation of finitely many inputs

Fix \(m\) input sequences of the same length \(N\geq3\), each satisfying M4. Assume that for each of the three charts in M4, all \(mN\) rows \((E_i^{(s)},p_i)\) across examples \(s\) and slots \(i\) are distinct. At different slots the positions already distinguish the rows. At the same slot across examples, equality of energy means equality of squared lengths of corresponding mixed tokens, a nonzero polynomial equation in the independent inputs because the chart is invertible. Thus the distinctness assumption also holds on an open dense set of input tuples.

The three-layer construction from M4 at width \(w\geq mN\) can reach a neighborhood of the entire given tuple using one parameter set. To see this, choose, in each layer's chart, a scalar projection of the conditioner inputs across both energies and positional coordinates that separates every one of the \(mN\) rows. Choose threshold features as in M4, now with full row rank across all examples jointly. The attention action across the tuple consists of an invertible block-diagonal matrix, with one invertible attention matrix within each example by choosing equal queries and keys as in M4. Its product with the value matrix still has full row rank \(mN\). So each chart gives independent first-order angle controls at every sample and every slot using the one shared output projection. Apply the radial tangent argument from M4 separately at each example to get full rank \(2mN\) of the tuple's output derivative. The submersion theorem gives the conclusion. This is local finite-sample interpolation with width growing at least as \(mN\) for the stated construction. It leaves function-space approximation, support beyond generic tuples, and scalable sample complexity open. \(\square\)

The [MixedTorus micro-checks](../../experiments/results/stage_a_mixed_torus.json) cover full Euclidean Jacobians in both directions, parameter finite differences, invariants, the elliptic off-diagonal rank witness, and the rank of the actual three-layer position-controlled parameter derivative under both kernels at three lengths. A [simultaneous check](../../experiments/results/stage_a_mixed_torus_simultaneous.json) tests the two-example parameter rank separately.

## Closest checked precedent

Pierce's November 2026 Symplectic Normal Coordinates Flow learns forward and inverse normal-coordinate changes around amplitude-conditioned planar rotations and derives conditions for the rotations to be symplectic. This establishes prior use of the broad conjugated amplitude-conditioned rotation recipe in generative modeling. The construction above instead uses a cheap linear mean-mode token conjugation around a contextual spherical Möbius conjugate of a rotation. It tracks nontrivial ambient volume changes and exact pair-specific noncausal attention, with a different expressivity statement. Establishing priority for the full combination remains open. [Pierce, §§3.4 and 4](https://arxiv.org/html/2611.11061v1#S4).
