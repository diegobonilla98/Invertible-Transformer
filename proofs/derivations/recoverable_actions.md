# Recoverable group actions and their full Jacobians

## Theorem R1. A nonlinear statistic can change and remain recoverable

Let \(E\subseteq\mathbb R^m\) and \(B\subseteq\mathbb R^k\) be open. A Lie group \(G\) acts smoothly by diffeomorphisms \(T_g\) on \(E\) and \(R_g\) on \(B\). Let \(\pi:E\to B\) and \(a:B\to G\) be smooth, with \(\pi(T_g(x))=R_g(\pi(x))\). Define

\[
F(x)=T_{a(z)}(x),\quad \eta(z)=R_{a(z)}(z),\quad z=\pi(x).
\]

If \(\eta\) has an explicit inverse on \(\pi(E)\), then so does \(F\):

\[
F^{-1}(y)=T_{a(\eta^{-1}(\pi(y)))^{-1}}(y).
\]

In fact, \(F\) is bijective exactly when \(\eta|_{\pi(E)}\) is, because each fixed group element restricts to a bijection from a fibre \(\pi^{-1}(z)\) onto \(\pi^{-1}(R_g z)\). Smoothness of \(F^{-1}\) follows if \(\eta^{-1}\) is smooth on a neighborhood of the image. No assumption of regular fibres is required.

At \(x\), keep \(z\) fixed when differentiating \(T\) in its input, and keep \(x\) fixed when differentiating through \(a\). Write

\[
P=D_x T_{a(z)}(x),\quad U=P^{-1} D_z [T_{a(z)}(x)],\quad V=D\pi(x),\quad Q=D_zR_{a(z)}(z)\text{ with }a(z)\text{ fixed}.
\]

The full differential is \(DF=P(I+UV)\). Differentiating equivariance gives \(D\pi(F(x))P=QV\), hence \(D\eta=Q(I+VU)\). Sylvester's determinant identity yields

\[
\log|\det DF(x)|=\log|\det P|+\log|\det D\eta(z)|-\log|\det Q|.
\]

Where diffeomorphism is not yet established, the corresponding determinant identity holds without logarithms even if a determinant vanishes. No matrix factorization of \(D\pi\) enters the argument. If \(R_g=\mathrm{id}\), then \(\eta=\mathrm{id}\), \(VU=0\), and the learned conditioner contributes to the full Jacobian but cancels exactly from its determinant. This includes invariant-conditioned actions on singular orbits and in charts that globally include those orbits. It does not imply good conditioning: \(I+UV\) may be a large unipotent shear.

## Corollary R2. Exact Gram-lift determinant on all ranks

Let \(C=X^\top X\), let \(B(C)\) be smooth and invertible on a neighbourhood of the positive semidefinite cone, and let \(F(X)=X B(C)\) and \(H(C)=B(C)^\top C B(C)\). Applying R1 to the right matrix multiplication action (or its inverse as a left action), \(P\) has determinant \((\det B)^N\). Congruence on symmetric \(D\times D\) matrices has determinant \((\det B)^{D+1}\). For diagonal \(B\) this is the product of multipliers \(b_i b_j\), \(i\le j\); triangular factors and orthogonal similarity via a singular value decomposition give the absolute identity in general. The signed identity also follows by polynomial continuation from complex diagonalizable matrices. Consequently

\[
|\det DF|=|\det B|^{N-D-1}|\det DH|.
\]

The formula uses the ambient derivative on all symmetric matrices, including when \(N<D\) and \(C\) cannot have full rank. To invert \(F\) it suffices to invert \(H\) on attainable Grams (positive semidefinite rank at most \(N\)); when \(H\) acts bijectively there, reconstruct \(X=YB(H^{-1}(Y^\top Y))^{-1}\). A global inverse on all symmetric matrices is unnecessary.

## Corollary R3. A volume-changing collective transport

Per head, use one additional computational coordinate \(p=(t,x)\) with \(t=\sqrt{1+\|x\|^2}\). This is a fixed bijective chart onto the positive unit hyperboloid. Its extra coordinate is recomputed from either direction. A fixed parameter \(\beta\in\mathbb R^d\) acts by

\[
\gamma=\sqrt{1+\|\beta\|^2},\quad t'=\gamma t+x^\top\beta,\quad
x'=x+\beta\left(t+\frac{x^\top\beta}{\gamma+1}\right).
\]

These are proper Lorentz boosts with inverse \(-\beta\). Their common action on tokens preserves every \(C_{ij}=t_i t_j-x_i^\top x_j\). Form a head's score matrix from \(C\) and values from \(c_i=N^{-1}\sum_j C_{ij}\), \(v_i=(c_i-1)/(c_i+1)\). One version uses softmax of \(-\tau (C_{ij}-1)/(C_{ij}+1)\). Another uses the normalized positive kernel \(C_{ij}/\sum_j C_{ij}\). In both, \(m_i=\sum_j A_{ij}v_j\) is a query-dependent noncausal attention output before pooling. Apply a learned joint readout of statistics \((\overline v,\overline m,\overline{m^2})\) across all heads to choose each bounded \(\beta\). The product group acts independently across heads, and all Gram-derived statistics are invariant under the entire product. Recover them from the output and reverse all boosts in parallel.

The held-fixed spatial derivative at each token is \(I+\beta w^\top\) with \(w=x/t+\beta/(\gamma+1)\). Its determinant is \(1+w^\top\beta=\gamma+x^\top\beta/t=t'/t>0\). R1 cancels all derivatives through the attention and the complete logdet is \(\sum_{h,i}\log(t'_{hi}/t_{hi})\). This need not vanish, including when each head's direction is an input-dependent function. The layer preserves the hyperboloid volume with density \(\prod_{h,i}1/t_{hi}\) in the spatial coordinates. Its determinant is expressed relative to Lebesgue measure, which it generally changes.

### Linear kernel computation

For nonnegative \(w_j\), put \(u_i=x_i/t_i\), \(T=\sum_j w_j t_j\), \(\mu=T^{-1}\sum_j w_j t_j u_j\), and \(V=\sum_j w_j t_j\|u_j-\mu\|^2\). The weighted Minkowski row sums equal

\[
\sum_j w_j C_{ij}=
\frac12\left(
t_i\sum_j \frac{w_j}{t_j}+\frac{T}{t_i}+t_i(V+T\|u_i-\mu\|^2)
\right).
\]

This follows from \(1-\|u_i\|^2=t_i^{-2}\) and the weighted variance decomposition. When all weights vanish, the row sums are zero and the arbitrary center cancels. Two evaluations with \(w=1/N\) and \(w=v/N\) implement normalized kernel attention in \(O(ND)\) arithmetic and memory in both directions, plus the fixed-size cross-head readout. The form avoids subtracting two large nearly equal Minkowski dot product terms on a common ray. The dense softmax variant materializes the pairwise distances and currently uses \(O(N^2D)\) arithmetic and memory.

### Limitations and an explicit unbounded distortion witness

The parameter depends on pair-specific scores, but the result is pooled to one boost per head. The off-diagonal token dependence factors through the shared \(D\)-dimensional parameter. One layer remains on its original product of diagonal Lorentz orbits. A stack with the same grouping and no other transformations preserves the same pairwise hyperbolic Gram matrices. It cannot change those shape distributions under a prescribed base. A feature transformation interposed in the stack can break this invariant.

A bounded boost size controls a held-fixed action and its inverse, but it does not globally control the contextual derivative. For one two-dimensional head take \(x_1=(R,a)\), \(x_2=(R,-a)\), \(a>0\). Then \(C_{12}=1+2a^2\), independently of \(R\). If the readout uses \(\beta=(b(a),0)\) with \(b'(a)\ne 0\), the first output spatial coordinate is

\[
y_1^{(1)}=\sqrt{1+b(a)^2}R+b(a)\sqrt{1+R^2+a^2}.
\]

Its derivative with respect to \(a\) grows linearly with \(R\) since \(1+b/\sqrt{1+b^2}>0\). The logdet remains bounded independently of \(R\), so some singular values also tend to zero. This falsifies a global Euclidean bi-Lipschitz bound for general nonconstant contextual boosts, even when held-fixed boost size and inverse size are uniformly bounded. Neutral contextual bias and alternation can affect observed depth stability but cannot remove this witness for the admitted family.

## Prior work and scope

The boost formula, hyperbolic invariants and group-volume formula have classical precedents. Hyperbolic attention already uses distances as scores and produces a learned aggregation, and hyperbolic normalizing flows already provide tractable layers via tangent and wrapped coupling. R3 uses the recoverable invariant score to select a jointly applied exact action and works in global Euclidean coordinates. This is a comparison of constructions, with priority for this combination open. [Hyperbolic Attention Networks](https://arxiv.org/abs/1805.10453) · [Latent Variable Modelling with Hyperbolic Normalizing Flows](https://proceedings.mlr.press/v119/bose20a.html) · [Equivariant Manifold NODEs and Differential Invariants](https://www.jmlr.org/papers/v26/24-1888.html)
