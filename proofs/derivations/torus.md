# Query-key attention on products of spherical fibres

The construction operates on all Cartesian coordinates at once. It preserves a nonlinear quotient indexed by per-token block radii and realizes exact parallel attention-conditioned angular diffeomorphisms on the fibres. The sphere action and associative attention algorithm have established precedents. The statements below concern their full Euclidean lift, its conditioning, and its expressivity restrictions.

## Domain and attention

Let \(N\geq1\), \(D\geq2\), and partition each token's \(D\) feature coordinates into \(G\) blocks of size \(d_g\geq2\). The implementation uses pairs and one triple for odd \(D\). Write \(z_{ig}\in\mathbb R^{d_g}\) and

\[
r_{ig}^2=z_{ig}^{\top}z_{ig},\qquad e_{ig}=\frac{r_{ig}^2}{1+r_{ig}^2},\qquad E=(e_{ig})_{i,g}.
\]

For each head, form bounded queries, keys and values by different shared learned affine projections of the rows of \(E\), followed by tanh. Let \(q_i,k_i,v_i\in\mathbb R^w\) denote one head. Its message to token \(i\) is

\[
m_i=\sum_j A_{ij}v_j,\qquad A_{ij}=\frac{\kappa(q_i,k_j)}{\sum_\ell\kappa(q_i,k_\ell)}.
\]

The dense kernel is \(\kappa(q,k)=\exp(q^\top k/\sqrt w)\). For the associative kernel replace \(q,k\) by their affine rescalings \(1+q/2,1+k/2\), and use \(\kappa(q,k)=q^\top k\). Positivity in both cases gives global noncausal weights and a strict denominator. The associative kernel calculates

\[
m_i=\frac{q_i^\top \sum_j k_j v_j^\top}{q_i^\top\sum_j k_j}
\]

exactly in real arithmetic. The head outputs are concatenated and linearly mapped to \(D\) values per token, supplying all block parameters. For block \(ig\), let \(u_{ig}(E)\in\mathbb R^{d_g}\) be the resulting head output projection, and put \(c_{ig}(E)=\rho u_{ig}/\sqrt{1+\|u_{ig}\|^2}\) with \(0<\rho<2\). The proof of inversion allows any smooth map \(u(E)\) that can be re-evaluated in both directions. The shared content-only implementation is equivariant to all token permutations. The fixed-position option concatenates \((\sin p_i,\cos p_i,\sin(2p_i),\cos(2p_i))\) to \(E_i\), with \(p_i=2\pi(i+1/2)/N\) and indices starting at zero. It intentionally breaks token-only permutation equivariance. If positions are viewed as external coordinates, simultaneously permuting data and position coordinates relabels the map; the implemented option binds positions to slots. The inverse regenerates the coordinates from length, and the derivative bound for changing the data is unaffected. [Direct positional micro-checks](../../experiments/results/stage_a_torus_positions.json) cover both kernels, both block actions, and multiple lengths.

## Theorem T1. Smooth bijection, explicit inverse, and determinant

Suppress the subscripts on an individual block. Define

\[
b=\frac{c(E)}{1+r^2},\quad d=b^\top z,\quad s=r^2\|b\|^2,\quad
\Phi_c(z)=\frac{(1-s)z+2(1+d)r^2 b}{1+2d+s}.
\]

The layer maps every block by \(\Phi_{c_{ig}(E)}\) simultaneously. It is an orientation-preserving \(C^\infty\) diffeomorphism of \(\mathbb R^{N\times D}\). The inverse re-evaluates \(E\) and \(c(E)\) on the output and applies \(\Phi_{-c}\) in parallel. Its exact full log-determinant is

\[
\log\det DF(X)=\sum_{ig}(d_g-1)\big[\log(1-s_{ig})-\log(1+2d_{ig}+s_{ig})\big].
\]

For the inverse formula the same calculation at the output uses the negated \(c\) and yields the inverse log-determinant.

**Proof.** For \(r>0\), let \(\omega=z/r\) and \(a=r b=r c/(1+r^2)\). The inequality \(r/(1+r^2)\leq1/2\) gives \(\|a\| \leq \rho/2<1\). On the unit sphere the map is

\[
h_a(\omega)=a+\frac{(1-\|a\|^2)(\omega+a)}{\|\omega+a\|^2}.
\]

This identity follows by combining terms over the shared denominator. A direct norm expansion gives \(\|h_a(\omega)\|=1\). Subtracting \(a\) followed by the inversion \(w\mapsto w/\|w\|^2\) shows \(h_{-a}(h_a(\omega))=\omega\); at the same radius \(b\) and \(a\) are recomputed from exactly the same \(E\). All Cartesian denominators are bounded below by \((1-\rho/2)^2\); the given formulas are smooth at zero, \(\Phi_c(0)=0\), and the algebraic inverse agrees there as well.

The derivative of the inversion \(w\mapsto w/\|w\|^2\) is \(\|w\|^{-2}(I-2\widehat w\widehat w^\top)\). Thus \(h_a\) scales every spherical tangent length by \(\lambda=(1-\|a\|^2)/\|\omega+a\|^2=(1-s)/(1+2d+s)\). On the dense set where every radius is positive, use local product polar coordinates \((r,\omega)\). With the radii listed before the angular coordinates, the full derivative has the structure

\[
D_{\!(r,\omega)}F_{\rm polar}=
\begin{pmatrix}
I & 0\\
B(r,\omega) & \operatorname{diag}\big(D_\omega h_{a_{ig}}\big)
\end{pmatrix}.
\]

In particular \(B\) includes all derivatives through all heads, statistics, and attention weights. They lie in this lower-left block because \(c(E)\) depends on radii alone, and disappear from the determinant. The polar coordinates contribute the same factors \(\prod r_{ig}^{d_g-1}\) before and after the map. The product angular determinant in orthonormal tangent measures gives the stated Euclidean magnitude. The maps \(c\mapsto t c\), \(t\in[0,1]\), provide a smooth path through diffeomorphisms from the identity, so the determinant is positive everywhere. Continuity extends the formula to all zero-block strata. \(\square\)

For \(d_g=2\), identifying \(z,b\) with complex numbers gives \(\Phi_c(z)=(z+b|z|^2)/(1+\overline b z)\). The Cartesian result extends this identity to any block size \(d_g\geq2\). Nonzero contextual \(c\) generally yields nonzero log-determinant. With \(a=\beta\omega\), \(\beta>0\), the point fixes its direction while its angular scale is \((1-\beta)/(1+\beta)\).

## Theorem T2. Conditioning uniform over inputs and sequence lengths

For every finite parameter set, each direction of the layer is globally Lipschitz with a bound independent of \(N\). The bound depends on the attention projections, number of heads, width, features, and \(\rho\). Hence the Jacobian singular values have uniform positive lower and finite upper bounds for the fixed parameter set.

**Proof.** In either kernel, all \(\kappa_{ij}\) lie in \([m,M]\) with \(m>0\) independent of \(N\), and the gradient of \(\log\kappa\) is bounded by a constant \(K\) on the query and key domain. For softmax one can use \(m=e^{-\sqrt w},M=e^{\sqrt w},K=1\) for each argument. For the positive dot-product kernel one can use \(m=w/4,M=9w/4,K=6/\sqrt w\). Put \(L=M/m\). The stochastic matrix \(A\) has every entry at most \(L/N\), so its operator norm is at most \(\sqrt L\) by the row and column sum bounds. Differentiating a message gives

\[
\delta m_i = \sum_j A_{ij}\delta v_j+
\sum_j A_{ij}(v_j-m_i)\,\delta\log\kappa(q_i,k_j).
\]

Since \(\|v_j-m_i\|\leq2\sqrt w\), in Frobenius norms this implies

\[
\|\delta m\|_F\leq\sqrt L\|\delta v\|_F+
2\sqrt w K\big(\|\delta q\|_F+\sqrt L\|\delta k\|_F\big).
\]

The input projections followed by tanh, head aggregation, and the smooth envelope \(u\mapsto \rho u/\sqrt{1+\|u\|^2}\) all have finite derivative bounds independent of \(N\). Therefore the full map from \(E\) to \(c\) is Lipschitz with constant \(L_c\) independent of \(N\). The map \(z\mapsto e\) has derivative norm at most one, so passing from \(X\) to \(c\) costs at most \(L_c\).

To bound the block action, write \(e=r^2/(1+r^2)\), \(w=z/(1+r^2)\), \(P=zz^\top/(1+r^2)\), \(d=c^\top w\), \(s=\|c\|^2 e(1-e)\). Its residual is

\[
\Phi_c(z)-z=\frac{2[(1+d)e c-Pc-\|c\|^2 e w]}{1+2d+s}.
\]

The factors \(e,w,P\) have uniformly bounded values and first derivatives in every block. The denominator has the positive uniform lower bound from T1 and bounded first derivatives in \((z,c)\) for \(\|c\|\leq\rho\). The residual therefore has uniform block partial derivative bounds \(C_z,C_c\) independent of \(N\). The simultaneous action has a full derivative norm at most \(1+C_z+C_c L_c\), and the inverse with \(-c\) has the same bound. The singular-value bound follows. \(\square\)

The damping \(1/(1+r^2)\) in \(b\) is important for this conclusion. A weaker \(1/\sqrt{1+r^2}\) damping can make the displacement derivative from a small remote token grow linearly with an unrelated large local radius when the contextual parameter responds to that remote token.

## Theorem T3. Expressivity and structural restrictions

The effective attention weights can have genuinely distinct input-dependent rows. For example, take \(w=1\), \(N=2\), and choose identical nonconstant projections for \(q,k,v\) from a block energy. For two distinct token energies, the ratio of the two softmax weights in row \(i\) equals \(e^{q_i(k_1-k_2)}\), which differs across query tokens. For the positive dot-product kernel use \(w=2\), with a varying first query/key component and a fixed positive second component. Then the ratio \((q_{i,1} k_{1,1}+1)/(q_{i,1} k_{2,1}+1)\) varies with \(q_{i,1}\) when the two keys differ. In either case varying one token energy can change a distant token's angle and angular volume factor. Head outputs are allowed to use different query, key and value projections, and a single joint Cartesian action uses their concatenation. Head specialization after training remains an empirical question.

There is no mandatory preserved nonzero linear feature projection across the parameter family. The trainable output bias permits an arbitrary sufficiently small, constant \(c\) on one block at a time. At each nonzero block \(z\), differentiating the map with respect to \(c\) at zero gives \(2(eI-P)\). Its image is the orthogonal complement of \(z\). Varying \(z\) shows that there is no nonzero linear functional on the block invariant under all members, and varying the one active block extends this to the entire feature space. The statement concerns a Cartesian projection. The radii are preserved as a nonlinear conditioning partition.

For \(i\ne j\), \(D_{x_j}F_i\) factors through \(D_{x_j}E_j\). Therefore the cross-token block rank is at most \(G\) and every phase-only perturbation of token \(j\) lies in its kernel. The conditional angular map at fixed \(E\) has a product structure over blocks and tokens, also at all depths when the grouping and basis are held fixed. Consequently a product angular law conditional on \(E\) stays product conditional on \(E\). This prohibits arbitrary contextual transport on a fixed fibre, including creation of angular dependence from a spherically symmetric independent base. The conditional copula obstruction also applies if different radii-dependent attention models are used at each depth. For a fixed fibre, repeated maps of a single block stay within the finite-dimensional spherical Möbius group.

Alternating with feature transforms in a new basis can remove this phase-blindness at the stack level. In dimension two, an anisotropic diagonal feature change with distinct positive scales turns a generic phase perturbation with fixed input norm into a change of the next norm. The next attention layer can then depend on that perturbation across tokens. This gives an explicit positive route to phase transfer. It leaves broad transport approximation and practical accuracy as separate open questions.

## Theorem T4. Depth conditioning trade-off and elliptic alternative

For an unmodified block, repeated applications can amplify angular inverse errors exponentially. On a fixed fibre with \(a=\beta u\), \(0<\beta<1\), the directions \(\pm u\) are both fixed points, and the angular scale at \(u\) is \((1-\beta)/(1+\beta)\). After \(L\) repeats the angular derivative there is scaled by the \(L\)-th power of that ratio. Together with a radial derivative component of one in polar tangent coordinates, this gives a lower bound \(((1+\beta)/(1-\beta))^L\) on condition number at that point. Real-arithmetic bijectivity and per-layer singular-value bounds thus do not imply uniform numerical stability with depth.

An alternate parameterization uses a conjugate of a rotation. At each block let

\[
\Psi_E=\Phi_{-c(E)}\circ R_{\theta(E)}\circ \Phi_{c(E)},
\qquad
\theta(E)=\pi\,\tanh(u_{ig,1}(E))\,e_{ig}(1-e_{ig}),
\]

where \(R_\theta\) is the Euclidean rotation in the first two coordinates of that block. The construction is smooth on all Euclidean inputs and globally invertible by changing the sign of \(\theta\); the exact logdet is the sum for the two Möbius actions at their evaluation points. The middle rotation has determinant one in polar tangent blocks even with \(\theta\) depending arbitrarily on \(E\), by the argument of T1. On a fixed circle fibre with \(c\ne0\) and \(\theta\not\equiv0\bmod 2\pi\), the angular derivative cannot be identically one: that would make the conjugate a Euclidean rotation, while the disk automorphisms given by the conjugation and by a nonidentity Euclidean rotation have different interior fixed points. Equivalently, on higher spherical dimensions a direction survives whenever the conjugating centre is itself fixed by the rotation; taking the centre with a nonzero component in the rotating plane keeps the generic volume-changing mechanism. Each direction remains globally Lipschitz, using T2 and the fact that \(\theta\) is damped by \(e(1-e)\): \(r e(1-e)\), local radial derivatives, and pathwise attention derivatives are uniformly bounded. At \(r=0\) the action is the identity.

For \(L\) identical repeats the intervening charts cancel, giving the same expression with \(R_{L\theta(E)}\). On the fixed fibre every angular singular value of the composite remains in \([K^{-1},K]\), with \(K=\big((1+\rho/2)/(1-\rho/2)\big)^2\), independently of \(L\). The general radial-to-angular component may grow linearly with \(L\), by differentiating \(R_{L\theta}\). The same angular claim holds if the chart \(\Phi_c\) is shared across depth while each rotation on each block is different, because the rotations compose to an orthogonal map for fixed \(E\). Changes of feature basis, arbitrary changes of chart, and an arbitrary full architecture depth fall outside this shared-chart guarantee.

### One perspective divide for the elliptic map

For each fixed radius, the projective action can be evaluated in homogeneous coordinates \((t,z)\sim(kt,kz)\). A representative linear operation for \(\Phi_c\) is

\[
B_c(t,z)=\left((1+s)t+2b^\top z,\ (1-s)z+2(t+b^\top z)e c\right).
\]

On the cone \(\|z\|=r|t|\) this is a scalar multiple of a Lorentz boost, after rescaling space by \(1/r\) for \(r>0\). Its quotient at \((1,z)\) gives the Möbius map, and \(B_{-c} B_c=(1-s)^2 I\). In the elliptic case apply \(B_c\), apply \(R_\theta\) to the spatial part, then apply \(B_{-c}\). Write \(g=1-s\), \(w=z/(1+r^2)\), and let \(\Delta z=R_\theta z-z,\Delta w=R_\theta w-w,\Delta c=R_\theta c-c\). Define

\[
\Delta d=c^\top\big[g\Delta w+2(1+d)e(1-e)\Delta c\big],\qquad \delta=-2\Delta d/g^2.
\]

Subtracting the no-rotation calculation gives the final homogeneous time \(t_3=g^2-2\Delta d\) and spatial part \(z_3=g^2 R_\theta z+2e[g(1+d)\Delta c+\Delta d c]\). The output and contribution to logdet are therefore

\[
\Psi_E(z)=\frac{z+\Delta z+ 2e[g(1+d)\Delta c+\Delta d c]/g^2}{1+\delta},
\qquad \log\det_{\rm angular}=-(d_g-1)\log(1+\delta).
\]

For logdet, the product of the angular scales of the two Möbius maps is \(g^2/t_3\), because the middle rotation preserves angular measure. This calculation avoids a separate normalization of each intermediate result and permits stable logdet evaluation via log1p at small angles. The implementation uses \(\cos\theta-1=-2\sin^2(\theta/2)\) for the rotation differences. The formulas extend smoothly to \(r=0\). The independent reference in the elliptic experiment evaluates the three transformations in series and checks output and determinant agreement in both directions.

## Computation and prior art

With \(H\) heads of width \(w\), the mixer takes \(O(N D H w + H N^2 w)\) operations for the dense softmax variant. The associative variant takes \(O(N D H w + H N w^2)\) operations and memory \(O(ND+NHw+Hw^2)\) apart from parameters. The block action, determinant evaluation, and elliptic variant have \(O(ND)\) work. Both directions use the same conditioner and the same arithmetic structure. Accelerated fused attention can avoid materializing dense softmax weights on supported devices. This theoretical cost does not establish a hardware speedup.

The angular Möbius action is classical; [Rezende et al., ICML 2020, §§2.1 and 2.2](https://proceedings.mlr.press/v119/rezende20a/rezende20a.pdf) use sphere and circle Möbius transformations in normalizing flows, discuss closure under composition, and learn conditional angular flows. The associative factorization follows the kernel-attention calculation in [Katharopoulos et al., ICML 2020, §3.2](https://proceedings.mlr.press/v119/katharopoulos20a.html). [Gerdes et al., 2026, §4.4](https://arxiv.org/html/2601.10774v1#S4.SS4) use the complementary pattern of changing radius conditionally on a preserved angle and discuss the origin issue. These precedents rule out novelty claims for the separate mechanisms. The combination here is a smooth Euclidean, all-coordinate simultaneous lift of explicit spherical actions, with cross-token multihead query-key conditioning from the recoverable radius quotient and accompanying ambient determinant and conditioning bounds. A targeted search did not establish priority for this combination.

The reproducible micro-evaluations use the independent evaluator in [mathematics.py](../../src/evaluators/mathematics.py) and produce [the basic report](../../experiments/results/stage_a_torus.json) and [the matched elliptic report including the homogeneous implementation](../../experiments/results/stage_a_torus_elliptic_fused.json). The proofs are conventional and have no machine-checked formalization.
