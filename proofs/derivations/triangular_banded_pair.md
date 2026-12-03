# Recoverable triangular frames for banded pair transport

For regular rows \(x_1,x_2\in\mathbb R^D\), retain the same three Gram coordinates \(t=(a,b,c)\) from the [joint banded chart](banded_pair_polar_transport.md). The Gram factorization \(G=L L^\top\) with positive diagonal now uses

\[
L(t)=\begin{pmatrix}e^a&0\\ e^b\tanh c&e^b\operatorname{sech} c\end{pmatrix},\qquad U=L(t)^{-1}X .
\]

Both frame rows are explicit. First \(U_1=e^{-a}x_1\), then \(U_2=\cosh(c)(e^{-b}x_2-\tanh(c)U_1)\). A jointly conditioned scalar table acts on all three Gram coordinates as in the banded flow. The resulting Cartesian rows are \(X'=L(t')U\). The guard and triangular frame are exactly preserved, so all input-dependent tables are reconstructed from the output and each scalar is inverted in parallel. The zero-guard extension is identity and retains the same regular support. Each layer fixes a row order for its chart. Both actual rows can change and reconstruct together.

The determinant is unchanged in form. For fixed \(t\), the symmetric polar frame equals \(G(t)^{-1/2}L(t)U\). This multiplying matrix is in \(SO(2)\), so it preserves the invariant Stiefel volume by the orthogonal action on the two frame rows. The coordinate change between these two frame choices is triangular with unchanged \(t\), even though its orthogonal factor depends on \(t\). Consequently the density factor of the new ambient chart is proportional to \(e^{D(a+b)}\operatorname{sech}(c)^{D-1}\), with the same scalar slope factors for the learned map. More generally, any smooth recoverable choice of frame gauge related by orthogonal left multiplication depending only on \(t\) has this volume element, when the chosen new frame itself stays fixed during the contextual update.

For finite precision the update is formed as a displacement. Use \(\sinh(\Delta c)/(\cosh(c)\cosh(c+\Delta c))\) for the change of \(\tanh c\), and \(-2\sinh(c+\Delta c/2)\sinh(\Delta c/2)/(\cosh(c)\cosh(c+\Delta c))\) for the change of \(\operatorname{sech} c\). This gives exact identity at zero Gram movement in working arithmetic. The usual Gram guard bounds both row rescalings and correlation conditioning. Marginal cases still require numerical tests near the aggregate guard and scalar spline boundary.

The symmetric construction is equivariant to swapping the two rows when the conditioning and tables are chosen equivariantly. The triangular frame privileges the first row in its local chart and can respond differently after swapping the pair. Both retain an intrinsic frame invariant. Their similarities in determinant and parameter count permit a controlled efficiency comparison. The particular input-dependent map changes when the frame changes at fixed table parameters.

For the centered controller, replace each value \(v_j\) by \(v_j-\bar v\) before normalized aggregation. Since attention weights sum to one, this subtracts precisely the recoverable unweighted value mean from the old attention context. The conditioner still depends only on the preserved frame and guard. This operation keeps the same conditional inverse and volume expression, with its own recomputed table. It can reduce a shared context direction and can also reduce the absolute response strength. [Image ablations](../../research/sparse_banded_image_results.md)

Gram–Schmidt, triangular Gram factors, and their Jacobians are classical. The scope here concerns a frame choice in a particular recoverable, jointly conditioned spline transport. [Householder and QR volume and matrix factorizations](https://math.mit.edu/~edelman/publications/random_matrix_theory.pdf#page=9) · [Code](../../src/candidates/triangular_banded_pair.py)
