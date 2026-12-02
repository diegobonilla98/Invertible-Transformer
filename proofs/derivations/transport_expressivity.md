# Expressivity of positional seed stacks

## E1. Approximation theorem

Fix \(N,D\ge2\) and \(E=\mathbb R^{N\times D}\). At each contextual layer select two distinct feature columns \(q,p\) in order. Let \(J_{q,p}\in\mathbb R^{D\times D}\) act by \(\begin{pmatrix}0&1\\-1&0\end{pmatrix}\) on this ordered pair and by zero on the other features, and \(S(X)=XJ_{q,p}X^\top\). Allow arbitrary fixed positional centres \(A\in E\) independently at each layer. The following two choices of contextual primitive each suffice.

- The translated seed \(X\mapsto A+\exp[tS(X-A)](X-A)\).
- The translated normalized Cayley seed \(X\mapsto A+R\big(tS(X-A)/(N+\|X-A\|_F^2)\big)(X-A)\), where \(R(B)=(I-B/2)^{-1}(I+B/2)\). The parameter \(t\) can be restricted to any open interval containing zero.

In addition, allow shared coordinatewise transport \(W_a\), where

\[
W_a(s)=s\sqrt{\frac{1+a s^2}{1+s^2}},
\]

for \(a\) in any positive open interval containing \(1\), and allow the inverse of each layer. In the normalized Cayley variant, also allow shared scalar dilations in any positive open interval containing \(1\). These are available from the affine part of FeatureTransport. The same \(a\) may be used for every coordinate in its nonlinear part.

**Theorem E1.** Finite compositions of these layers approximate any smooth orientation-preserving diffeomorphism \(f:E\to E\) on any compact set in \(C^r\) for any finite \(r\). The forward and inverse approximations can be made simultaneously in \(C^1\) on any two prescribed compact sets.

Each constituent is a global smooth diffeomorphism with direct inverse and exact log-absolute determinant. The contextual layers have determinant \(+1\) by [S1 and S5](seed.md). Scalar dilations have determinant \(c^{ND}\) for \(c>0\). For \(W_a\), the map between squared radii is \(v=u(1+au)/(1+u)\), with derivative \((1+2au+au^2)/(1+u)^2>0\). Its inverse is

\[
W_a^{-1}(y)=y\sqrt{\frac{2}{1-y^2+\sqrt{(1-y^2)^2+4ay^2}}}.
\]

The denominator is positive including at zero. The derivative of the forward map at \(s\) is

\[
W_a'(s)=\sqrt{\frac{1+a s^2}{1+s^2}}
\left(1+\frac{(a-1)s^2}{(1+s^2)(1+a s^2)}\right).
\]

The shared scalar warp contributes the sum of the coordinate log-derivatives. The inverse contributes the negative sum evaluated at the respective preimage. These formulae describe the maps over the reals.

## E2. Local flow closure

For the proof use the locally approximable smooth vector fields. A field is in this set \(\mathcal L\) if its time maps can be approximated in \(C^r(K)\) by finite layer compositions, for every finite \(r\), every compact \(K\), and every time for which the field has a flow on a neighborhood of \(K\) throughout the time interval from zero. Fields in \(\mathcal L\) can have finite escape times away from the tube under consideration. The layer compositions used to approximate them are globally defined.

The set \(\mathcal L\) is closed under real linear combinations, Lie brackets and \(C^\infty_{\mathrm{loc}}\) limits. It contains the infinitesimal field of any smooth layer family \(P_h=\mathrm{id}+hV+O(h^2)\) with identity at \(h=0\), since \(P_{t/m}^m\) converges locally to the time-\(t\) flow. Inverses provide the negative step if the family is one-sided. For fields \(V,W\in\mathcal L\), the product of their local time-\(h\) flows is a first-order step for \(V+W\). With the bracket convention \([V,W]=DW\,V-DV\,W\), their local flow commutator is

\[
\phi_{-h}^W\circ\phi_{-h}^V\circ\phi_h^W\circ\phi_h^V
=\mathrm{id}+h^2[V,W]+O(h^3)
\]

on compact sets, with the reverse order for the negative bracket. These Taylor expansions hold in all finite \(C^r\) norms on compact neighborhoods of the target tube. More explicitly, on a larger compact tube, a step at time \(\delta\) is \(\mathrm{id}+O(\delta)\) in \(C^{r+1}\) and differs from the target flow step by \(O(\delta^{1+\alpha})\), with \(\alpha=1\) for a first-order product and \(\alpha=1/2\) for a commutator. The chain rule and the discrete Grönwall estimate give an accumulated \(O(\delta^\alpha)\) error and ensure the discrete trajectory stays in the tube for sufficiently small \(\delta\). For each fixed finite product the local constituent flows can be replaced by layer compositions approximating them on all needed intermediate compact sets, by continuity of finite composition. This also handles localization for an incomplete constituent. For a converging sequence of fields, ordinary ODE stability on an enlarged tube and differentiation of the variational equations give convergence of the local flows in each \(C^r\).

If a diffeomorphism \(L\) and its inverse are locally approximable by the layer compositions, then \(L_*V\in\mathcal L\) for all \(V\in\mathcal L\), since its local flows are \(L\circ\phi_t^V\circ L^{-1}\). The product and bracket construction is an instance of the Lie algebra approach to diffeomorphism approximation. See [Agrachev and Sarychev, Control on the Manifolds of Mappings as a Setting for Deep Learning, Theorem 5.1](https://doi.org/10.1007/s10883-021-09561-2) for an abstract strong-approximation criterion. The argument here uses the localized product construction to obtain derivative convergence and to accommodate seed maps rather than only continuous-time controls.

## E3. Translated seeds generate affine symplectic fields on each feature pair

For the exponential variant the derivative at \(t=0\) gives the translated cubic

\[
V_A(X)=S(X-A)(X-A).
\]

The corresponding derivative for the normalized Cayley variant is \(V_A(X)/(N+\|X-A\|^2)\). Write \(L_c(X)=cX\) for \(c>0\). A finite number of allowed shared dilations realizes \(L_c\) and \(L_c^{-1}\). Pull back the normalized field with centre \(cA\) by \(L_c\) and multiply by \(N/c^2\). The result is \(N V_A(X)/(N+c^2\|X-A\|^2)\), which converges to \(V_A\) locally in every derivative as \(c\downarrow0\). Thus either variant puts all \(V_A\) in \(\mathcal L\). The implemented bounded GramCayley primitive with one head, no learned Gram gate and projection onto the selected features gives this normalized Cayley form up to the sign of \(t\). This theorem assumes applying that primitive in arbitrary translated positional coordinates.

For a selected pair \((q,p)\), use the standard symplectic form on that pair and write the Hamiltonian field as \(X_H=(\partial_pH,-\partial_q H)\). The two components of \(V_0\) in the pair are \(-X_H\) for

\[
H(q,p)=\tfrac12\big(\|q\|^2\|p\|^2-(q^\top p)^2\big).
\]

A component \(j\) outside the pair is \(S(X-A)(X_{:j}-A_{:j})\). For a translation only in \(p\), \(S(X-A)=(q-A_q)(p-A_p)^\top-(p-A_p)(q-A_q)^\top\) is affine in \(A_p\), and the outside feature residual \(X_{:j}-A_{:j}\) is unchanged. Therefore these components cancel in every second central difference in \(p\) or \(q\). In the selected pair a translation of the field translates its Hamiltonian. The second central difference in \(p\) gives the field of

\[
H(q,p+b)+H(q,p-b)-2H(q,p)=q^\top\big(\|b\|^2I-bb^\top\big)q.
\]

The matrices \(bb^\top\) span the symmetric matrices. On that space the map \(B\mapsto\operatorname{tr}(B)I-B\) is invertible when \(N\ge2\). It multiplies the scalar component by \(N-1\) and negates the traceless component. Thus every pure \(q\)-quadratic Hamiltonian field is in \(\mathcal L\). Taking the central difference in \(q\) establishes all pure \(p\)-quadratic fields. The same linear combination starting from centres shifted in \(q\) produces every translated pure \(q\)-quadratic. First differences of translates of \(q_i^2\) therefore generate the linear Hamiltonian \(q_i\), and the \(p\)-quadratic gives \(p_i\). Their fields span the translations.

The Poisson bracket of \(q^\top Bq/2\) and \(p^\top Cp/2\) is, up to convention sign, \(q^\top BCp\) for symmetric \(B,C\). Products \(BC\) span all matrices. The elementary matrix \(E_{ii}\) uses \(B=C=E_{ii}\), and \(E_{ij}\) for \(i\ne j\) uses \(B=E_{ii}\) and \(C=E_{ij}+E_{ji}\). This yields the mixed quadratics, hence all quadratic Hamiltonian fields. Their matrices are exactly \(\mathfrak{sp}(2N,\mathbb R)\), since a matrix is infinitesimally symplectic exactly when its product with the matrix of the symplectic form is symmetric.

Therefore every linear symplectic map acting on a selected feature pair and fixing the other coordinates, and its inverse, are in the local layer closure. Indeed, the connected real symplectic group is generated by exponentials of its Lie algebra. For connectedness, the orthogonal and positive factors of a symplectic matrix's polar decomposition are both symplectic. The positive matrix \(B=A^\top A\) obeys \(B J_{2N} B=J_{2N}\), so all real powers of \(B\) do also by spectral calculus. The positive factor contracts to identity through these powers, and the orthogonal symplectic subgroup is the connected unitary group. The exponential image contains an identity neighborhood by the inverse function theorem, so finite products give the connected group. The same reasoning about exponentials applies to \(GL^+(ND,\mathbb R)\), which is connected by its ordinary polar decomposition.

## E4. A shared scalar warp supplies every polynomial vector field

Write \(m=ND\) and \(z\) for the vector of all scalar coordinates. The tangent at \(a=1\) of the shared scalar warp is

\[
U(z)=\sum_{i=1}^{m}g(z_i)e_i,\qquad
g(s)=\frac{s^3}{2(1+s^2)}.
\]

Thus \(U\in\mathcal L\). Translate only coordinate \(i\) by \(\pm h\) and take the second central difference of the resulting fields. It cancels every other coordinate and leaves \([g(z_i+h)+g(z_i-h)-2g(z_i)]e_i\). Let \(D_c\) be the symplectic dilation that scales \(i\) by \(c\), its canonical partner by \(c^{-1}\), and all other coordinates by \(1\). For \(b\ne0\) fixed, set \(h=cb\), pull back the field by \(D_c\), and multiply by \(2/c^2\). The resulting field tends, with all derivatives on compact sets, to

\[
\lim_{c\downarrow0}\frac{2}{c^3}
\big[g(c(z_i+b))+g(c(z_i-b))-2g(cz_i)\big]e_i
=6b^2z_i e_i.
\]

Consequently one-coordinate scaling fields are in \(\mathcal L\). Symplectic conjugacy of \(z_i e_i\) within a selected feature pair gives every rank-one linear field \(v\ell(z)\) on that pair with \(\ell(v)=1\). To see this, write \(\ell=\omega(\cdot,w)\) on the pair. The pair \(v,w\) is symplectic and extends to a symplectic basis, so a linear symplectic map can carry the coordinate basis pair associated with \(z_i e_i\) to \(v,w\). For two distinct scalar coordinates \(i,j\), select a feature pair containing both, choosing any other feature if \(i,j\) belong to the same feature. The elementary matrix \(e_i e_j^\top\) is \((e_i+e_j)e_j^\top-e_j e_j^\top\), a difference of two of these rank-one fields for that pair. The diagonal fields were already obtained. It follows that \(\mathcal L\) contains all linear fields, and all of \(GL^+(m,\mathbb R)\) and its inverse maps are in the local layer closure.

The pullback of \(U\) by uniform dilation \(L_c(z)=cz\), multiplied by \(2/c^2\), tends locally in all derivatives to \(\sum_i z_i^3e_i\). Pulling this field back by the diagonal linear map with diagonal \(2\) at coordinate \(i\) and \(1\) elsewhere multiplies only its \(i\)-th term by \(4\). Subtracting the original field isolates \(z_i^3e_i\). Bracketing with the constant field \(e_i\) yields \(3z_i^2e_i\), and for \(k\ge3\)

\[
[z_i^2e_i,z_i^k e_i]=(k-2)z_i^{k+1}e_i.
\]

Thus all coordinate monomial fields belong to \(\mathcal L\). For any \(\ell(v)=1\) a positive-determinant linear map can send \(e_i\) to \(v\) and the complementary coordinate hyperplane to \(\ker\ell\), choosing the orientation of its basis in the latter hyperplane. Its pushforward takes \(z_i^k e_i\) to \(v\ell(z)^k\). Scaling \(v\) handles \(\ell(v)\ne0\). If \(\ell(v)=0\) and \(\ell\ne0\), choose \(w\) with \(\ell(w)=1\) and subtract \(w\ell^k\) from \((v+w)\ell^k\). Homogeneous scalar polynomials of degree \(k\) are spanned by powers of linear forms by polarization, so all polynomial vector fields are in \(\mathcal L\).

## E5. From polynomial fields to transports

Polynomial fields are dense locally in the smooth topology. On each enlarged compact cube, multiply a smooth field by a compactly supported smooth cutoff equal to one on a neighborhood of the cube. Convolution with a narrow Gaussian approximates the field and all derivatives up to any prescribed finite order on the cube. For each fixed Gaussian width, the convolution extends to an entire function of the complexified coordinates since the integrand is entire and the integration is over compact support. Its Taylor polynomials converge with derivatives on compact real cubes. Taking a sequence of cubes and derivative orders proves \(C^\infty_{\mathrm{loc}}\) density. The closure property of \(\mathcal L\) now contains every smooth vector field.

Given a smooth isotopy \(f_t\) through global diffeomorphisms from identity, the velocity \(U_t=\partial_t f_t\circ f_t^{-1}\) is smooth and has the isotopy as its nonautonomous flow. For each compact input set the trajectory tube over \(t\in[0,1]\) is compact. Freezing \(U_t\) on successive time subintervals gives convergence in \(C^r\) on that set. On an enlarged compact tube, the one-step defect is \(O(h^2)\) in \(C^r\) by smoothness in time and the variational equations. Each frozen local flow is locally approximable by definition of \(\mathcal L\), and finite composition transfers the approximation to the endpoint \(f_1\).

Every orientation-preserving smooth diffeomorphism \(f\) of \(\mathbb R^m\) admits an isotopy of this type. Subtract \(f(0)\), and let \(g=f-f(0)\). For \(s>0\), use \(z\mapsto g(sz)/s\). Its smooth endpoint at \(s=0\) is \(Dg(0)z\), as follows from \(g(sz)/s=\int_0^1 Dg(us z)z\,du\). The endpoint \(Dg(0)\) lies in \(GL^+\), which has a smooth path to identity. Adjoin a translation path at the other end, and smoothly reparameterize the segments to concatenate them. This is a smooth isotopy in the compact-open topology.

To obtain inverse convergence on an output compact \(L\), include a compact neighborhood of \(f^{-1}(L)\) in the forward approximation domain. For each approximant \(F\), the map \(H=f^{-1}\circ F\) is uniformly \(C^1\)-close to identity there. For each \(x\in f^{-1}(L)\), solve \(H(u)=x\) on a ball of uniform positive radius about \(x\) by the contraction \(u\mapsto x+u-H(u)\). Uniform closeness ensures the contraction maps the ball into itself and makes \(u\) close to \(x\). Global bijectivity identifies \(u=F^{-1}(f(x))\), and \(DF^{-1}(f(x))=[DF(u)]^{-1}\) converges uniformly to \([Df(x)]^{-1}\). This establishes the simultaneous inverse statement.

## E6. Density approximation in total variation

**Corollary E2.** With the standard Gaussian as base, the exact change-of-variables densities of these stacks are dense in total variation in all Lebesgue probability densities on \(E\).

First suppose an orientation-preserving smooth diffeomorphism \(f\) carries the target density \(p\) to the standard Gaussian density \(\phi\). By E1 there is a sequence of finite stacks \(F_j\to f\) locally in \(C^1\), obtained by approximating on an exhaustion of compact balls. Then

\[
p_j(x)=\phi(F_j(x))\det DF_j(x)
\quad\longrightarrow\quad
\phi(f(x))\det Df(x)=p(x).
\]

Both sides integrate to one. Dominated convergence for \(\min(p_j,p)\le p\) and the equality \(\|p_j-p\|_1=2-2\int\min(p_j,p)\) give total-variation convergence.

An arbitrary Lebesgue density is approximable in \(L^1\) by smooth compactly supported probability densities, by truncation, renormalization and convolution with a nonnegative smooth compactly supported approximate identity. Mix each resulting density with an arbitrarily small positive weight of the standard Gaussian. The resulting density \(h\) is smooth and positive everywhere. Its marginal densities over all initial coordinate subsets are also smooth and positive. For the compactly supported component this follows by integration over a common compact box, and the Gaussian component has explicit smooth marginals. Each conditional CDF \(C_i(x_i\mid x_1,\ldots,x_{i-1})\) is smooth jointly, increasing strictly in \(x_i\) and taking all values in \((0,1)\). Joint smoothness follows from the same compact integration and explicit Gaussian CDF, divided by the positive marginal. The map with components \(\Phi^{-1}(C_i(x_i\mid x_1,\ldots,x_{i-1}))\), where \(\Phi\) is the standard normal CDF, is globally bijective by successive scalar monotonicity. The positive diagonal of its triangular derivative makes it an orientation-preserving smooth diffeomorphism by the inverse function theorem. Its Jacobian sends \(h\) to the product Gaussian by multiplication of the conditional densities. Apply the first part to \(h\) and take the \(L^1\) approximation error of \(h\) to the original density arbitrarily small. The conditional CDF map is an existence witness used in this proof. The approximating layers use their own explicit inverses. [Rosenblatt, Remarks on a Multivariate Transformation](https://doi.org/10.1214/aoms/1177729394)

## H1. Hamiltonian approximation by translated exponential seeds

For \(D=2\), the translated exponential seeds alone approximate the endpoints of smooth, possibly time-dependent Hamiltonian flows on compacts in every finite \(C^r\) norm. The target flow must exist along the compact tube for the time in question. Each approximating seed is itself Hamiltonian by E3, so each approximant is symplectic and preserves volume exactly.

Use the local flow closure generated by the translated exponential seeds alone. E3 puts all affine symplectic fields in it and all linear symplectic maps in the local map closure. The quartic \(H\) in E3 has \(H(b)>0\) at some \(b\in\mathbb R^{2N}\) because \(N\ge2\) allows choosing independent columns. Choose a symplectic linear map \(A\) taking the first coordinate vector \(e_{q_1}\) to \(b\). Such a map exists by extending \(b\) to a symplectic basis. Let \(D_s\) scale \(q_1\) by \(s\) and \(p_1\) by \(s^{-1}\), fixing other coordinates. Symplectic pullback of a Hamiltonian field pulls back its Hamiltonian. By homogeneity,

\[
s^{-4}H(AD_s z)\longrightarrow H(b)q_1^4
\]

locally with all derivatives, since \(s^{-1}AD_s z\to bq_1\) linearly. Thus the Hamiltonian field of \(q_1^4\) is in the flow closure. The symplectic group is transitive on nonzero linear forms, as follows again by symplectic basis extension and duality. Conjugation and polarization give all homogeneous quartic Hamiltonian fields. Bracketing with a constant field differentiates the Hamiltonian, producing all cubic fields. If all homogeneous Hamiltonians of degree \(k\ge4\) have their fields in the closure, the Poisson bracket

\[
\{q_1^3,q_1^{\,k-1}p_1\}=3q_1^{\,k+1}
\]

up to the convention sign puts the field of a pure power of degree \(k+1\) in the closure. Conjugation and polarization extend it to all homogeneous Hamiltonians of that degree. The affine and quadratic Hamiltonians were already obtained in E3. All polynomial Hamiltonian fields follow. Polynomial approximation of a smooth Hamiltonian and all derivatives on an enlarged tube gives the corresponding vector-field approximation. The autonomous and nonautonomous flow convergence arguments in E2 and E5 complete the proof.

## Scope and proof status

- The centres need only be chosen from matrices with at most two nonzero scalar entries, each of equal magnitude and arbitrary sign. The common magnitude can be fixed at one for the exponential variant. For the normalized Cayley argument it can be any positive real number, to allow the rescaling \(A\mapsto cA\). Indeed, to span all \(bb^\top\) in E3, use \(b=e_i\) and \(b=e_i+e_j\). To form the diagonal quadratics \(q_i^2\), the \(b=e_j\) family alone suffices because the trace-adjusted map restricts to an isomorphism on diagonal matrices. Shifting that diagonal construction by \(e_i\) in the \(q\) column preserves the two-entry bound. Swapping \(q,p\) gives the same property for the other half. The proof otherwise uses centres only through those vector fields. These position choices break token permutation equivariance. A shared token bias, or the default permutation-equivariant Gram flow, lacks these choices.
- The result is approximation on compacts at unbounded depth, with total-variation density approximation using a Gaussian base. It leaves practical depth, uniform tail errors, KL convergence, exact matching of densities with zeros, and benchmark performance open.
- Each scalar warp with \(a>0\) is bi-Lipschitz because its derivative is positive and tends to \(\sqrt a\) in both tails. The normalized Cayley primitive is globally bi-Lipschitz by the bound in S5 after scaling the normalizer. This gives per-layer conditioning only.
- The proof is conventional and symbolic. Proof-assistant verification and comparison of this precise generating set to the literature remain open.

Prior universality results cover other invertible architectures, including triangular coupling flows and neural ODEs. Prior work also obtains universal approximation of Hamiltonian flows by splitting among exact Hamiltonian shear maps. E1 and E2 characterize the specific translated contextual seed and shared scalar warp generators. [Ishikawa et al., Universal Approximation Property of Invertible Neural Networks](https://jmlr.org/papers/v24/22-0384.html). [Tapley, Symplectic Neural Networks Based on Dynamical Systems](https://arxiv.org/html/2408.09821)
