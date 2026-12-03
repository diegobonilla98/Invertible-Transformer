# Diagonal adaptive lifts for complementary phase layouts

Let \(x=(x_{i,+},x_{i,-})_{i\in\mathbb Z/m}\) be \(m\ge2\) pairs of Cartesian complex planes and \(\theta\) their phases where all radii are positive. Let \(K_i\) read the sum of the two phases in pair \(i\) plus the difference in pair \(i-1\). On pair \(g\), only row \(g\) with restriction \((1,1)\) and row \(g+1\) with restriction \((1,-1)\) act. Put

\[
w_g=\left(\tau^2+\tfrac12(|x_{g,+}|^2+|x_{g,-}|^2)\right)^{-1},
\qquad \ell_i=w_i+w_{i-1},
\qquad W=\operatorname{diag}(w_0,w_0,\dots,w_{m-1},w_{m-1}).
\]

## Diagonal Gram and exact inverse

The two row restrictions within each pair are orthogonal. Consequently \(C=KWK^\top=2\operatorname{diag}(\ell)\). The weighted right inverse \(B=WK^\top C^{-1}\) allocates quotient shifts \(\delta\) to pair \(g\) as

\[
(B\delta)_{g,\pm}
=\tfrac12\left(\frac{w_g}{\ell_g}\delta_g
       \ \pm\ \frac{w_g}{\ell_{g+1}}\delta_{g+1}\right).
\]

More generally, with weights shared on arbitrary groups, the row Gram is diagonal for every positive choice of those weights precisely when the restricted rows are mutually orthogonal in every group. The off-diagonal entries are linear functions of the group weights, so necessity follows by varying each weight independently. If every full row is nonzero, its diagonal entry is positive and the corresponding right inverse uses a diagonal solve and the given sparse incidence operator.

Write \(P_{g,+}=w_g x_{g,+}x_{g,-}\), \(P_{g,-}=w_g x_{g,+}\overline{x_{g,-}}\), and \(P_i=P_{i,+}P_{i-1,-}\). Each pair product has modulus at most one by the arithmetic-geometric mean inequality. The realized phase amplitude uses the softened character magnitude and the guard \(H_i=\ell_i/(\sqrt2(\ell_i+\mu))\) for \(\mu>0\). For a smooth complex center \(c_i\) read from all unchanged radii, with \(|c_i|\le\rho<1\), set \(u_i=H_i\overline{c_i}P_i\) and \(\delta_i=-2\arg(1+u_i)\). The argument is single-valued in the right half-plane. Rotate every plane by the corresponding component of \(B\delta\). Because \(KB=I\), every quotient phase is transformed by the intended circle Möbius map. The radii, guard, metric and centers are unchanged. Negating the centers gives the inverse circle increments from the output, and allocating them with the same \(B\) reconstructs the input.

On positive radii, the full Jacobian in polar coordinates is triangular in the radius block. Sylvester's determinant identity reduces its angular determinant to the product of the scalar circle slopes, with \(\log|\det DF|=\sum_i[\log(1-|u_i|^2)-2\log|1+u_i|]\). The polar volume factors cancel because the radii agree. The soft Cartesian products, guard and angles are smooth on all of Cartesian space. A zero plane suppresses each quotient factor containing it, and its own rotation leaves it zero. Thus both compositions extend by continuity over all zero strata, as does the full determinant formula.

## Length-uniform bounds

Let \(R\) contain all plane radii on the diagonal, and assume \(\|Dc\|_{\rm op}\le L_c\) in Cartesian coordinates uniformly in length. This holds for the bounded width factored radius conditioner with fixed weights by its normalized moment formulas. With \(B\) right-inverting \(K\), the derivative of the angular update is

\[
D(B\delta)[h]
= B D\delta[h]+(I-BK)\operatorname{diag}(D\log w[h])B\delta ,
\]

where each logarithmic derivative is repeated on its pair. The identity follows by differentiating \(WK^\top C^{-1}\).

The rotation correction is controlled after multiplication by \(R\). Since \(\|R W^{1/2}\|\le\sqrt2\) and \(W^{1/2}K^\top C^{-1/2}\) has orthonormal columns, \(\|R B D\delta[h]\|\le\sqrt2\|C^{-1/2}D\delta[h]\|\). The pair products have derivative norm at most \(2\sqrt{2w_g}\) and \(\|\nabla\log w_g\|\le\sqrt{2w_g}\). For a row's two support pairs, these facts give derivative norms at most \(2\sqrt{2\ell_i}\) for its softened character and \(\sqrt{2\ell_i}\) for \(\log H_i\). A physical pair belongs to two supports, so after dividing rows by \(\sqrt{C_i}\), the two resulting operators have norms bounded by \(2\sqrt2\) and \(\sqrt2\). The center derivative contributes at most \(L_c/(4\sqrt\mu)\) because \(H_i/\sqrt{C_i}=\sqrt{\ell_i}/(2(\ell_i+\mu))\). Differentiating \(\arg(1+u)\) then bounds \(\|C^{-1/2}D\delta\|\) by a constant depending on \(\rho,\mu,L_c\).

For the metric derivative, \(W^{-1/2}(I-BK)W^{1/2}\) is an orthogonal projector. The pairwise lift formula bounds \(\|(B\delta)_g\|\) by \(\sqrt2\|\delta\|_\infty\), and \(|D\log w_g[h]|/\sqrt{w_g}\le\sqrt2\|h_g\|\). Therefore \(\|R(DB[h])\delta\|\le2\sqrt2\|\delta\|_\infty\|h\|\). The same bounds apply with centers negated. Adding the direct unit-norm rotation term gives finite global Cartesian bounds for both directions independent of \(m\). The spectrum for a deep composition still depends on the product of layer bounds.

## A complementary layout detects the allocation

Swap the two planes in each pair to get rows \(L_i\). The unweighted Gram satisfies \(KL^\top=0\). In the shared metric, cancellation between the two common pairs is incomplete when their weights differ. Precisely,

\[
K W L^\top (LWL^\top)^{-1}
= \operatorname{diag}\left(\frac{w_i-w_{i-1}}{w_i+w_{i-1}}\right).
\]

Thus an active \(L\) quotient update at unequal adjacent metric weights shifts the \(K\) quotient although an orthogonal \(L\) lift keeps it fixed. Both Grams remain diagonal. An active subsequent \(K\) encoder yields conditional dependence and the positive fixed-control KL obstruction described in the independent teacher proof. The result uses the complementary \(K,L\) layouts and radius-only centers. [Conditional likelihood and controls](changed_layout_cycle_density.md)

The allocation and phase features require linear work and memory in the plane count, with a bounded number of parallel stages at fixed widths. The global conditioner has linear work in plane count at fixed head width. The implementation uses peak-scaled Cartesian products and normalizes relative metric weights in log space. Odd total plane counts pass the final plane through. [Implementation](../../src/candidates/pair_metric_cycle_phase.py) · [Dense lift, two-sided Jacobian and precision audit](../../experiments/results/pair_metric_cycle_checks.json)
