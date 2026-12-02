# Bounded singular-value transport

Let \(a>0\), and let \(n\times d\) real matrices be equipped with the Frobenius inner product. Set \(p=\min(n,d)\) and \(q=\max(n,d)\). Define the odd scalar map

\[
f_a(s)=s h(s^2),\qquad
h(u)=\sqrt{a+(1-a)/(1+u)}.
\]

For any thin singular decomposition \(X=U\operatorname{diag}(s_i)V^\top\), set

\[
F_a(X)=U\operatorname{diag}(f_a(s_i))V^\top.
\]

This is the classical matrix Löwner operator for the scalar function \(f_a\). General matrix spectral operators, including coupled spectra, and the Fréchet derivative in singular bases are studied by Ding, Sun, Sun and Toh. The calculation below specializes that calculus to this rational squared-radius map. [Ding et al., §3.2](https://arxiv.org/abs/1401.2269)

## Global inverse and smoothness

For \(C=X^\top X\), an SVD-independent formula is

\[
F_a(X)=X\left[aI+(1-a)(I+C)^{-1}\right]^{1/2}.
\]

The bracket is positive definite with eigenvalues between \(\min(1,a)\) and \(\max(1,a)\). The principal square root and inverse are analytic on the relevant domains, so \(F_a\) is analytic, including at repeated and zero singular values. The displayed SVD therefore computes an invariant function of \(X\), independent of the singular basis.

The squared singular radii transform by the scalar map

\[
\phi_a(u)=f_a(\sqrt u)^2
=a u+(1-a)\frac{u}{1+u},\qquad
\phi_a'(u)=a+\frac{1-a}{(1+u)^2}>0.
\]

This is an increasing bijection of \([0,\infty)\), with \(\phi_a(0)=0\) and linear growth at infinity. If \(v=\phi_a(u)\), inversion solves \(a u^2+(1-v)u-v=0\). For \(0\leq v\leq1\) use

\[
u=\frac{2v}{\sqrt{(1-v)^2+4av}+1-v}.
\]

For \(v\geq1\) use the positive branch \((\sqrt{(1-v)^2+4av}-1+v)/(2a)\). The implementation divides the latter expression by \(v\) before the square root to evaluate the ratio \(u/v\) without squaring a large \(v\). Apply \(t\mapsto\operatorname{sgn}(t)\sqrt{\phi_a^{-1}(t^2)}\) to the output singular values. This uses the same parameter and the output alone. The closed form and smooth extension of the inverse at every spectrum also follow from the positive lower bound on the derivative below.

## Complete matrix differential

Assume \(n\geq d\) first. Extend the thin left basis to \((U,U_0)\). For a tangent \(H\), let \(E=U^\top HV\), \(E_0=U_0^\top HV\), and decompose \(E\) into its symmetric and skew-symmetric parts. With \(f=f_a\), define

\[
\begin{aligned}
L^-_{ij}&=\frac{f(s_i)-f(s_j)}{s_i-s_j},&
L^+_{ij}&=\frac{f(s_i)+f(s_j)}{s_i+s_j},&
h_i&=h(s_i^2).
\end{aligned}
\]

Use the confluent value \(L^-_{ij}=f'(s_i)\) when \(s_i=s_j\), and \(L^+_{ij}=f'(0)\) when both singular values vanish. These are continuous divided differences. The full nonlinear Jacobian acts by

\[
DF_a(X)[H]=U\left[L^-\odot\operatorname{sym}(E)+
L^+\odot\operatorname{skew}(E)\right]V^\top
+U_0 E_0\operatorname{diag}(h_i)V^\top .
\]

To see this directly, differentiate \(Xh(C)\). The two terms are \(Hh(C)\) and \(XDh_C[X^\top H+H^\top X]\). In the diagonal spectral basis of \(C\), the matrix-function derivative multiplies the \(ij\) entry by the symmetric divided difference \(h[s_i^2,s_j^2]\), confluent at equality. This standard derivative follows by differentiating powers at a diagonal matrix and extending to analytic functions. Hence the thin \(ij\) coordinate is

\[
E_{ij} h_j+s_i h[s_i^2,s_j^2](s_i E_{ij}+s_j E_{ji}).
\]

The coefficients on the symmetric and skew combinations simplify to \(L^-_{ij}\) and \(L^+_{ij}\), respectively. The complement sees just \(Hh(C)\). For a wide matrix transpose both input and output and apply the same proof. The nonconstant right multiplier and its derivatives are accounted for in the divided differences.

Using \(d_i=1/\sqrt{1+s_i^2}\) and \(r_i=s_i d_i\), both differences can be evaluated without subtracting close singular values:

\[
L^{\mp}_{ij}
=\frac{h_i+h_j}{2}+\frac{a-1}{2(h_i+h_j)}(r_i d_j\pm r_j d_i)^2.
\]

Here the upper signs give \(L^-\), and the lower signs give \(L^+\). The inverse differential uses the same factors at the recovered spectrum, with every factor reciprocated.

## Exact (log) determinant

The differential is diagonal on an orthonormal Frobenius basis with one diagonal direction per singular value, one symmetric and one skew direction for every unordered pair, and \(q-p\) unpaired directions per singular value. The eigenvalues are \(f'(s_i)\), \(L^-_{ij}\), \(L^+_{ij}\), and \(h_i\) in the unpaired block. Their multiplicities sum to \(pq\), the full ambient number of entries.

The product of two paired factors simplifies because the squared-radius map is rational:

\[
L^-_{ij}L^+_{ij}
=\frac{\phi_a(s_i^2)-\phi_a(s_j^2)}{s_i^2-s_j^2}
=a+(1-a)e_i e_j,
\qquad e_i=\frac1{1+s_i^2}.
\]

The equality holds at repeated values by continuity. The diagonal satisfies \(f'(s_i)=[a+(1-a)e_i^2]/h_i\). The positive exact ambient determinant therefore has logarithm

\[
\log\det DF_a(X)
=\sum_{i\leq j}\log\left[a+(1-a)e_i e_j\right]
+\frac{q-p-1}{2}\sum_i\log\left[a+(1-a)e_i\right].
\]

The inverse log-determinant is the negative of this expression at the recovered singular values. This avoids explicit matrix Jacobians and divided differences in the logdet calculation. It is also consistent with the earlier Gram-lift calculation when the smaller Gram side is used. [Gram-lift proof](recoverable_actions.md)

## Uniform conditioning

The scalar derivative is

\[
f_a'(s)=\frac{a+(1-a)e(s)^2}{\sqrt{a+(1-a)e(s)}} ,
\qquad e(s)=(1+s^2)^{-1}.
\]

Consequently \(m_a\leq f_a'(s)\leq M_a\) with

\[
m_a=\min(1,a)/\sqrt{\max(1,a)},\qquad
M_a=\max(1,a)/\sqrt{\min(1,a)}.
\]

The divided differences of the odd scalar map, including the sum difference between \(s_i\) and \(-s_j\), and the ratio \(f_a(s_i)/s_i\) all obey the same bounds by the mean value theorem. Thus \(DF_a(X)\) is self-adjoint positive definite on Frobenius space, with eigenvalues in \([m_a,M_a]\) uniformly in \(X,n,d\). Integrating the differential along the segment from \(X\) to \(Y\) gives both

\[
\langle F_a(X)-F_a(Y),X-Y\rangle_F\geq m_a\|X-Y\|_F^2,
\qquad \|F_a(X)-F_a(Y)\|_F\leq M_a\|X-Y\|_F.
\]

The first inequality also implies \(\|F_a(X)-F_a(Y)\|_F\geq m_a\|X-Y\|_F\). Parameterizing \(a=\exp(b\tanh\theta)\) gives the uniform pair of constants \(e^{-b},e^b\) for all parameters. The bounds apply to one layer and the Frobenius norm. Self-adjointness also identifies a convex potential whose value is \(\sum_i\int_0^{s_i} f_a(t)\,dt\).

## Equivariance and architecture limits

The transport is equivariant under \(O(n)\times O(d)\), where \((L,R)\) acts by \(X\mapsto LXR^\top\). It preserves rank and both row and column spaces. Its singular directions are unchanged, and the updated singular values follow the same scalar function independently. Written as \(F_a(X)=Xh(X^\top X)\), the only token context is the feature Gram; all rows receive the same right feature map. This can change the condition of a distribution and can respond to a remote row through the Gram. It supplies no independent token addressing or position dependence.

There is a corresponding obstruction for the broader equivariant class. At a rectangular diagonal matrix, simultaneous sign flips of its matching active row and column axes lie in the stabilizer. Independent sign flips on null axes also lie in it. Equivariance thus forces the output to be rectangular diagonal with no support beyond the active axes. Simultaneous orthogonal rotations within a repeated positive singular block force the associated output block to be scalar. Conjugating back proves that a fully equivariant map only replaces amplitudes in the inherited singular subspaces. A bijective map has an equivariant inverse, so it preserves rank and row and column spaces exactly. Fixed positions, non-equivariant coordinate transforms and narrower equivariance groups can escape these premises.

## Runtime and evidence

A thin SVD requires conventional dense work \(O(qp^2+p^3)\) in either direction and \(O(qp+p^2)\) working storage for the spectral data. Logdet evaluation takes \(O(p^2)\) additional arithmetic. At fixed feature width and long sequences this work is linear in length but has an SVD-dependent constant. The inverse scalar radius formula is algebraic, while the matrix algorithm relies on numerical factorization in both directions.

The prototype uses the complete analytical first-order pullback instead of differentiating arbitrary singular frames. Its logdet pullback differentiates the smooth symmetric scalar expression above and maps the resulting singular derivatives back into the original coordinates. The CPU test observes nonfinite native SVD-frame gradients at an exactly repeated spectrum. The explicit pullback remains finite there and agrees with independent finite differences through the Gram matrix square root. Across eight FP64 cases, the maximum forward/inverse differential discrepancies were \(1.17\times10^{-9}\) and \(5.73\times10^{-10}\). Both round trips were below \(3.1\times10^{-15}\). The maximum forward logdet error against the independent finite-difference Jacobian was \(2.82\times10^{-9}\). Input and parameter directional VJPs also passed in both directions. The custom implementation is first-order.

[Prototype](../../src/candidates/singular_value.py) · [Executable checks](../../experiments/singular_value_transport_checks.py) · [Raw FP64 evidence](../../experiments/results/singular_value_transport_checks.json)
