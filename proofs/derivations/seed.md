# Invariant skew generators

## S1. Global inverse, full derivative and determinant

Fix positive integers \(N,D\), a real skew matrix \(M\in\mathbb R^{D\times D}\) and \(t\in\mathbb R\). Use the Frobenius Euclidean structure on \(E=\mathbb R^{N\times D}\). Write

\[
K=X^\top X,\qquad S=XMX^\top,\qquad Q_t=\exp(tS),\qquad F_t(X)=Q_tX.
\]

Since \(S^\top=-S\), \(Q_t\in SO(N)\). For \(Y=F_t(X)\),

\[
Y^\top Y=K,\qquad S(Y)=Q_t S(X)Q_t^\top=S(X).
\]

The second identity uses commutation of \(S\) with its exponential. It implies \(F_s\circ F_t=F_{s+t}\) for all real times, and hence \(F_t^{-1}=F_{-t}\). These maps are analytic globally, including at the origin and on every deficient-rank stratum.

For \(H\in E\) put \(T_X(H)=HMX^\top+XMH^\top\). The complete derivative is

\[
DF_t(X)[H]=Q_tH+t\int_0^1 e^{(1-u)tS}\,T_X(H)\,e^{utS} X\,du.
\]

To derive the integral, differentiate the matrix ODE \(\partial_t e^{t(S+\epsilon T)}=(S+\epsilon T)e^{t(S+\epsilon T)}\) with respect to \(\epsilon\) at zero and use variation of constants. The product rule then gives the displayed derivative. For derivatives with respect to \(M\), replace \(T_X(H)\) by \(X(\Delta M)X^\top\) in the integral and drop \(Q_tH\). Also \(\partial_t F_t(X)=S F_t(X)\).

The vector field is \(V(X)=SX=XMK\). Since \(S(F_t(X))=S(X)\), \(F_t\) is the complete flow of \(V\). In particular

\[
DV(X)[H]=HMK+XM H^\top X+XM X^\top H.
\]

The first linear operator has trace \(N\operatorname{tr}(MK)\) by summing rowwise. The second has trace \(\sum_{i,a}(XM)_{ia}X_{ia}=\operatorname{tr}(M^\top K)\) by taking coefficients of \(H_{ia}\). The third has trace \(D\operatorname{tr}(S)=D\operatorname{tr}(MK)\) by summing columnwise. Each trace vanishes by skew–symmetric contraction. If \(W(t)=DF_t(X)\), then \(\dot W=DV(F_t(X))W\) and \(W(0)=I\). Jacobi's determinant identity yields \(\det W(t)=1\) for all \(t\), and the exact log-absolute determinant is zero. This argument includes differentiation through the generator.

## S2. Orbits and contextual expressivity

The matrices \(K,S\) are conserved under \(F_t\). The row space, all singular values and \(\|X\|_F\) are determined by \(K\). The column space is also preserved, since \(S\) has image in \(\operatorname{col}(X)\) and vanishes on its orthogonal complement. Consequently all linear relations among tokens are conserved. The token Gram matrix \(XX^\top\) is conjugated and can change. For example, a nontrivial rotation of \(X=\operatorname{diag}(a,b)\) with \(a,b>0\) and \(a\ne b\) generically changes the individual row norms. The stationarity condition \(SX=0\) is equivalent to \(S=0\), because \(S\) already vanishes off the column space. Every rank-one input is stationary.

For fixed \(M,X\), choose a real orthogonal block form of \(S\) on the column space, with two-dimensional rotation planes of frequencies \(\omega_j>0\) and a zero block. The orbit consists of the simultaneous rotations of \(X\) with angles \(t\omega_j\bmod 2\pi\). Its closure is the subtorus of the product of those circles satisfying every character relation \(k\cdot\phi=0\bmod 2\pi\) for integers \(k\) with \(k\cdot\omega=0\). There is no additional quotient since a rotation fixing \(X\) acts identically on its column space. For fixed nonzero \(t\) and unrestricted \(M\), the union of orbits is broader. In a rank-\(r\) thin SVD \(X=U\Sigma V^\top\),

\[
F_t(X)=U\exp(t\Sigma V^\top M V\Sigma)\Sigma V^\top.
\]

Every \(A\in\mathfrak{so}(r)\) is realized in the exponential by choosing \(M=t^{-1}V\Sigma^{-1} A\Sigma^{-1}V^\top\). Every element of \(SO(r)\) admits a real skew logarithm by taking logarithms of its real rotation blocks. Thus the set of images is exactly \(\{UR\Sigma V^\top:R\in SO(r)\}\). The joint conditions of unchanged \(K\), unchanged column space and unchanged orientation within that space characterize this set. Indeed any \(Y\) with the first two conditions is \(UR\Sigma V^\top\) for some orthogonal \(R\), as seen by writing \(R=U^\top Y V\Sigma^{-1}\). Orientation specifies the determinant of \(R\). Any depth of these layers with varying \(M\) remains within the same set. A reference isotropic Gaussian is exactly unchanged in distribution by any such stack, by preservation of its density value and of Euclidean volume.

The interaction is dense in the derivative despite those orbit restrictions. Write \(x_i\in\mathbb R^{1\times D}\) for token \(i\). For \(i\ne j\), \(c=x_iMx_j^\top\) and \(h\in\mathbb R^{1\times D}\),

\[
D_{x_j} V_i[h]=c h+(x_i M h^\top)x_j.
\]

The determinant of this block is \(2c^D\) when \(c\ne0\), by the rank-one determinant lemma. For \(D\ge2\), this can hold simultaneously for every pair at some \(X,M\), for example by taking \(x_i=(1,a_i,0,\ldots,0)\) with distinct \(a_i\), and a skew \(M\) supported on the first two coordinates. Since \(D F_t=I+t D V+O(t^2)\) at fixed \(X\), all off-diagonal blocks of the full map then have rank \(D\) for sufficiently small nonzero \(t\). Nevertheless, the entire dependence of the matrix acting on each token passes through a shared \(D\times D\) statistic, because \(F_t(X)=X\exp(tMK)\). Changing the other tokens while holding \(K\) and \(x_i\) fixed cannot affect output token \(i\).

## S3. Equivariance, recoverability and the volume obstruction

Let \(G:E\to\mathfrak{so}(N)\) be \(C^1\) and satisfy \(G(PX)=P G(X)P^\top\) for all \(P\in O(N)\). Then \(G(e^{tG(X)}X)=G(X)\) by substitution. The same proof applies to a matrix function \(A(G(X))\in O(N)\) commuting with \(G(X)\), provided \(A\) is differentiable. Its inverse is \(Y\mapsto A(G(Y))^{-1}Y\). The compact group may be replaced by any matrix group with the same conjugation law and an admissible action. More generally, for a time-independent differentiable \(G\), the identity \(DG(X)[G(X)X]=0\) for every \(X\) suffices for invariance for all times. Along the local flow of \(G(X)X\) it makes \(G\) constant, giving the frozen-generator solution and extending the flow globally. It is also necessary if the stated invariance holds for all times, by differentiation at \(t=0\).

Generator invariance is stronger than invertibility or even exact inversion by the same signed-time family. For \(x\in\mathbb R^N\), \(N\ge2\), choose \(G(x)=I+\|x\|^2 I-xx^\top\). Since \(G(x)x=x\), the flow is \(F_t(x)=e^t x\), but \(G(F_t(x))\ne G(x)\) for \(x\ne0\) and \(t\ne0\). The two matrices differ by a term annihilating the acted-on vector. At a fixed time, the identity \(F_{-t}\circ F_t(X)=X\) only requires the product \(e^{-tG(F_t(X))}e^{tG(X)}\) to lie in the stabilizer of \(X\). Both signed compositions must be checked to conclude a two-sided inverse by that formula without another argument.

**Equivariance obstruction.** Every \(C^1\) globally diffeomorphic \(T:E\to E\) which is \(O(N)\)-equivariant and preserves \(X^\top X\) has \(\left|\det DT(X)\right|=1\) everywhere. First, \(O(N)\) is transitive on each Gram fibre, by extending the isometry between column images defined by \(Xv\mapsto Yv\) when \(X^\top X=Y^\top Y\). The equivariance identity for the derivative is conjugation by left multiplication, so \(d(X)=|\det DT(X)|\) is constant on each fibre. For \(R>0\) the bounded open set \(U=\{X:\|X\|_F<R,\ d(X)>1\}\) is invariant under \(T\) and \(T^{-1}\), since both preserve the Gram matrix. If it is nonempty then change of variables gives \(\operatorname{vol}(U)=\int_U d(X)\,dX>\operatorname{vol}(U)\). The same contradiction with the reversed inequality follows from \(d(X)<1\). Hence neither strict inequality occurs. For continuous paths of such diffeomorphisms from identity, the signed determinant is \(+1\).

Every \(O(N)\)-equivariant map with values in \(E\) has output columns in \(\operatorname{col}(X)\), since the columns must be fixed by all orthogonal maps that fix \(X\) and these include reflection on the complement. The same stabilizer argument forces the skew \(G(X)\) above to vanish on the complement and have image in \(\operatorname{col}(X)\). Indeed commutation with reflection eliminates cross-blocks and commutation with all sign flips in an orthonormal complement basis forces a skew complement block to vanish. Consequently \(G(X)=X M(K) X^\top\), where on every fixed-rank stratum the choice \(M(K)=X^+G(X)(X^+)^\top\) is independent of the representative \(X\), as follows from equivariance and the orthogonal transformation law of the Moore–Penrose inverse. The coefficient is smooth on that stratum when \(G\) is smooth. An extension across strata may be singular, so the representation does not assert an ambient smooth \(M\) at singular \(K\).

For a concrete family, choose any smooth map \(M(K)\in\mathfrak{so}(D)\) on symmetric matrices. Every resulting \(G(X)=XM(X^\top X)X^\top\) satisfies inversion and the volume obstruction. A sum of constant-form heads is exactly \(X(\sum_h M_h)X^\top\). Averaging separate head outputs can lose injectivity even in the smallest nontrivial dimensions, since for \(N=D=2\), \(X=I_2\), \(t=1\) and \(M_1=\pi J_2/2=-M_2\) with \(J_2=\begin{pmatrix}0&1\\-1&0\end{pmatrix}\), the average of the two rotated matrices is zero, also the output of the average at zero. Composition gives joint invertibility by reversed composition and can exhibit noncommuting heads, for example choose two generic skew rotations in intersecting planes at \(K=I_3\). All such compositions retain \(K\) and the original column space. With a fixed positional offset \(P\in E\), the conjugate \(X\mapsto F_t(X+P)-P\) is invertible with determinant \(+1\) and is equivariant under any token permutation stabilizing \(P\). The dependence on position can break the raw Gram and column-space restrictions, while preserving them in shifted coordinates within that layer. A shared invertible right linear feature transform can alter \(K\) but preserves the raw column space. A shared elementwise nonlinear diffeomorphism can also change the column space, e.g. \(x\mapsto x+x^3\) for rows \((1,0),(0,1),(2,3)\) changes their linear relation. A permutation-equivariant architecture still maps coincident token rows to coincident rows, as their swapping permutation fixes its input.

A general symmetric pair mask \(B\circ S\) does not inherit the generator identity. As a minimal three-token example use \(X\) with columns \((1,0,1)^\top,(0,1,1)^\top\), \(M=J_2\) and a symmetric mask \(B\) keeping the \(12\) and \(23\) entries and their transposes. Along the frozen exponential path, the derivative of the masked generator at zero time is \(B\circ[B\circ S,S]\), whose \(12\) entry is \(-1\). This rules out the invariance argument for this masked family. It does not decide existence of a different inverse. In contrast, a projected generator \(P_0 S P_0\) with a symmetric orthogonal projector \(P_0\) is invariant under its own flow because it commutes with \(P_0\) and its exponential. That version only acts within the projected token subspace.

## S4. Hamiltonian interpretation and nonorthogonal actions

For invertible \(M\) choose the constant symplectic form \(\omega(U,V)=\langle UM,V\rangle_F\). The Hamiltonian \(H(X)=\operatorname{tr}(S(X)^2)/4\) has gradient \(SXM\). Indeed, differentiation gives \(\tfrac12\operatorname{tr}(S(H_0 M X^\top+ X M H_0^\top))\) in direction \(H_0\), and each trace equals and sums to \(\langle SXM,H_0\rangle_F\) after the factor of one half. Therefore \(X_H=\nabla H M^{-1}=SX\) with the convention \(\omega(X_H,\cdot)=dH\). In momentum-map language this is the collective Hamiltonian of the quadratic coadjoint Casimir on \(\mathfrak{so}(N)^*\), up to the conventional pairing. A nondegenerate \(M\) is congruent to the canonical real symplectic block matrix and the seed is carried to the canonical case by the corresponding invertible linear feature change. The momentum maps \(X\mapsto X M X^\top\) and \(X\mapsto M X^\top X\) for the orthogonal/symplectic actions in canonical coordinates appear explicitly in [McLachlan, Modin and Verdier, 2014, Example 4.4](https://arxiv.org/html/1308.6620). The related orbit and fibre geometry is developed in [Skerritt and Vizman, 2019, Section 4](https://arxiv.org/html/1805.01519). The Hamiltonian calculation here applies with \(M^{-1}\) only when \(M\) is invertible. The volume and inverse proofs of S1 include singular \(M\).

For a real nonsingular symmetric \(B\in\mathbb R^{N\times N}\), the pseudo-orthogonal extension is \(G(X)=X M X^\top B\). It satisfies \(G^\top B+BG=0\). For \(Q=e^{tG}\) we have \(Q^\top BQ=B\) and \(G(QX)=Q G(X)Q^{-1}=G(X)\). Thus \(F_{-t}\) remains the inverse and the conserved Gram is \(X^\top B X\). The divergence calculation in S1 carries over with \(K_B=X^\top B X\), since the three traces are \(N\operatorname{tr}(M K_B)\), \(\operatorname{tr}(M^\top K_B)\), and \(D\operatorname{tr}(M K_B)\). If \(B\\) is positive definite, a fixed change of token basis reduces this to S1. For indefinite \(B\) Euclidean norm need not be preserved. In particular with \(N=D=2\), \(B=\operatorname{diag}(1,-1)\), \(M=J_2\) and \(X=sI_2\), \(G(X)=s^2\begin{pmatrix}0&-1\\-1&0\end{pmatrix}\\) and the frozen exponential has singular values \(e^{\pm t s^2}\). The direct-inverse property survives even as this parameterization becomes severely ill-conditioned. The Euclidean-skew Cayley formulas below require additional nonsingularity conditions for an indefinite \(B\) because its generator can have nonzero real eigenvalues.

## S5. Compact algorithms, conditioning and a rational alternative

By termwise use of \(S X=X M K\),

\[
F_t(X)=X\exp(t M K).
\]

The dense feature-side computation needs \(O(ND^2+D^3)\) arithmetic at fixed matrix-function approximation accuracy, compared with \(O(N^2D+N^3)\) for materializing and exponentiating an \(N\times N\) generator. The cost of the exponential numerical kernel also depends on its scaling and precision. In the compact alternative \(M=A J A^\top\), \(A\in\mathbb R^{D\times r_0}\), \(J^\top=-J\), \(U=XA\) and \(C=U^\top U\),

\[
F_t(X)=X+t U\varphi_1(t J C)J U^\top X,\qquad \varphi_1(Z)=\sum_{k=0}^\infty Z^k/(k+1)!.
\]

This follows by collecting powers of \(UJ U^\top\). The function \(\varphi_1(Z)\) is the upper-right block of \(\exp\begin{pmatrix}Z&I\\0&0\end{pmatrix}\), which avoids inverting \(Z\) and works for every rank of \(U\). With \(r_0\le \min(N,D)\), the cost is \(O(ND r_0+r_0^3)\), with \(O(ND+N r_0+D r_0+r_0^2)\) working storage when evaluating a single layer, excluding kernel or autodiff workspace. Substitution of \(-t\) implements the inverse at the same asymptotic cost.

For a rational alternative, let \(R_t(G)=(I-tG/2)^{-1}(I+tG/2)\). Euclidean-skew \(G\) makes \(I-tG/2\) nonsingular for all real \(t\) and \(R_t(G)\) orthogonal with \(R_t(G)^{-1}=R_{-t}(G)\). Since \(R_t(G)\) commutes with \(G\), its use in S3 gives a global sign-flip inverse and determinant \(+1\) by the equivariance obstruction. For \(G=S\),

\[
F^{\mathrm C}_t(X)=X+t U(I-tJ C/2)^{-1}J U^\top X.
\]

Indeed \(R_t(G)=I+t(I-tG/2)^{-1}G\), and \((I-t UJ U^\top/2)U=U(I-tJ C/2)\). The reduced coefficient is invertible by Sylvester's determinant identity and does not require full rank. With \(A_0=I-tG/2\), the full derivative for any differentiable \(G\) in this family is

\[
DF_t^{\mathrm C}(X)[H]=R_t(G)H+t A_0^{-1} DG(X)[H] A_0^{-1} X.
\]

Differentiate \(R_t(G)=2 A_0^{-1}-I\). In exact arithmetic, the compact exponential and compact Cayley formulas retain the dense invariant and Jacobian guarantees. The small compressed matrices can be nonnormal. For example \(J=J_2\), \(C=\operatorname{diag}(s^2,0)\) produce a reduced Cayley coefficient equal to the identity plus a lower-triangular shear of size \(|t|s^2/2\), although \(S=0\). Consequently the reduced linear solve can have poor condition independently of the ideal frozen orthogonal action. This algebraic example concerns the coefficient; it does not assert that every right-hand side gives a large reconstruction error. Orthogonal factorization \(U=Q_U R_U\) with \(Q_U^\top Q_U=I\) permits a skew compressed generator \(R_U J R_U^\top\), but differentiating QR with respect to deficient-rank inputs requires care.

For both S1 and the Cayley form, \(\|DF_t(X)\|_{F\to F}\le 1+2|t|\|M\|_2\|X\|_2^2\). For the exponential apply norm preservation to the integrand in S1; for Cayley use \(\|A_0^{-1}\|_2\le1\) from \(A_0^\top A_0=I-t^2G^2/4\succeq I\). The bound transfers to the inverse by using \(Y\) and \(-t\) and \(\|Y\|_2=\|X\|_2\). For the normalized generator \(G(X)=S(X)/(1+\|X\|_F^2)\), both maps are globally bi-Lipschitz. Their Jacobian and inverse Jacobian norms are at most \(1+4|t|\|M\|_2\) by the product rule and the inequalities \(\|T_X(H)\|_F\le2\|M\|_2\|X\|_2\|H\|_F\), \(\|S\|_F\le\|M\|_2\|X\|_2\|X\|_F\). The two derivative contributions in \(DG[H]X\) have bounds \(2\|M\|_2 (u/(1+u))\|H\|_F\) and \(2\|M\|_2 (u^2/(1+u)^2)\|H\|_F\) respectively, with \(u=\|X\|_F^2\). For the exponential sandwich, bound \(DG[H]\\) in Frobenius norm and then multiply by \(\|X\|_2\); the same separate bounds hold because \(e^{ut G}\) is orthogonal. Straight-line integration of the derivative bounds establishes global Lipschitz bounds for both directions. The elementary depth bound is the product over layers.

The unnormalized exponential cannot have such a global bound for nonzero \(tM\) and \(N\ge2\). Choose a two-dimensional skew block \(mJ_2\) with \(m\ne0\) and restrict to the corresponding \(2\times2\) inputs \(sI_2\) with the remaining coordinates zero. On the invariant plane spanned by \(I_2,J_2\), use the orthonormal radial and tangential directions, then rotate the output basis by \(e^{tm s^2 J_2}\). The Jacobian on the plane is the shear with diagonal entries \(1\), lower-left entry \(2tm s^2\) and upper-right entry \(0\), since \(X\mapsto F_t(X)\) rotates by angle \(tm s^2\) as \(s\) changes. Its largest singular value grows without bound and its smallest tends to zero. This gives a counterexample to identifying the conditioning of the frozen orthogonal matrix with conditioning of the nonlinear map.

These are conventional proofs. A proof assistant has yet to check them.
