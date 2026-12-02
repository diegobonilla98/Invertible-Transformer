# Factored cubic phase moments and smooth projection contrast

The [mixed-key study](../../research/phase_moment_routing_protocol.md) estimates a radial sort direction using a cubic cosine-phase weight and a Gaussian contrast on projected pair differences. Its recorded exact selection used explicit token pairs. The cubic moment admits an exact sequence-linear evaluation at fixed plane count. The Gaussian contrast also has a sequence-linear approximation with uniform value and gradient error bounds.

## Exact cubic phase moment

Let \(p\) be the number of phase planes. Let \(u_i\in\mathbb R^{2p}\) be the concatenated unit phase vectors divided by \(\sqrt p\), with zero used for a zero plane. Put \(c_{ij}=\langle u_i,u_j\rangle\), so \(|c_{ij}|\le1\). With \(R_i\in[0,1]^p\) the vector of bounded radial powers, the cubic moment is

\[
M_3=\sum_{i<j}c_{ij}^3(R_i-R_j)(R_i-R_j)^\top.
\]

Take the coordinates of \(\Phi(u)\) to be the degree-three monomials \(u_a u_b u_c\) for \(a\le b\le c\), times the square root of the multinomial factor \(1,3\) or \(6\). The multinomial expansion gives \(c_{ij}^3=\langle\Phi(u_i),\Phi(u_j)\rangle\), with dimension \(s={2p+2\choose3}\). Taking \(\Phi\) as the matrix of row features gives the identity

\[
M_3=R^\top\operatorname{diag}\big(\Phi(\Phi^\top\mathbf1)\big)R
-(\Phi^\top R)^\top(\Phi^\top R).
\]

Expand each pair difference and use the symmetry of \(\Phi\Phi^\top\). The diagonal terms cancel exactly. The cost is \(O(N(sp+p^2))\) and memory \(O(N(s+p)+sp)\) per sequence with \(s=O(p^3)\). The outer-product moment is exact in real arithmetic. At \(p=8\) the feature width is 816, so the dense-pair formulation can have smaller constants at short lengths.

## Gaussian contrast through trigonometric features

For unit candidate direction \(w\), put \(t_i=w^\top R_i\). Then \(|t_i-t_j|\le R=\sqrt p\). Let \(g(x)=\exp(-x^2/(2\tau^2))\), \(L=2R\), \(\omega=2\pi/L\), \(\alpha=\tau^2\omega^2/2\), and \(a_0=\sqrt{2\pi}\tau/L\). Periodizing the Gaussian and taking its Fourier coefficients gives \(\sum_{k\in\mathbb Z}g(x+kL)=a_0(1+2\sum_{n\ge1}e^{-\alpha n^2}\cos(n\omega x))\). Both the periodization and the Fourier series converge absolutely with their first derivatives. This follows by the Gaussian tail bounds and the elementary Fourier transform of a Gaussian.

For \(|x|\le R\) the uniform alias error is bounded by \(2\sum_{k\ge1}e^{-(kL-R)^2/(2\tau^2)}\). If \(R\ge\tau\), the derivative alias bound is \(2\sum_{k\ge1}(kL-R)e^{-(kL-R)^2/(2\tau^2)}/\tau^2\), because \(x e^{-x^2/(2\tau^2)}\) decreases for \(x\ge\tau\). For the partial Fourier sum \(g_m\) through \(m\), add \(2a_0\sum_{n>m}e^{-\alpha n^2}\) and \(2a_0\omega\sum_{n>m}n e^{-\alpha n^2}\) to the respective bounds. A normalized contrast averaged over pairs has value error no larger than the scalar uniform error, since \(|c_{ij}^3|\le1\). Its directional gradient as a function of \(w\) on the unit sphere has ambient error at most \(R\) times the scalar derivative error by \(\|R_i-R_j\|\le R\). Orthogonal projection to the tangent space cannot increase that error.

Write \(\Psi_i=\Phi(u_i)\). Each Fourier feature contributes

\[
2\sum_{i<j}\langle\Psi_i,\Psi_j\rangle\cos(n\omega(t_i-t_j))
=
\Big\|\sum_i\Psi_i\cos(n\omega t_i)\Big\|^2
+\Big\|\sum_i\Psi_i\sin(n\omega t_i)\Big\|^2-\sum_i\|\Psi_i\|^2 .
\]

The identity follows from the cosine difference formula. Each step costs \(O(Nsp+N s m)\) with feature setup and \(O(N(p+m)+N s m)\) once \(\Phi\) is cached. Differentiating the same computation gives the contrast gradient with the same asymptotic cost. The maps preserve fixed-width linear arithmetic in \(N\). The feature and Fourier widths depend on \(p,\tau\) and tolerance, and the approximation does not replace the exact likelihood search.

On two sequences per shape, \(p=8,\ \tau=0.16,\ m=48\), the factored cubic moment matched the independent explicit pair sum within \(1.1\cdot10^{-13}\) maximum absolute entry across lengths 24–1,024. Fourier contrast values and gradients agreed within \(6.3\cdot10^{-18}\). At length 1,024, factored setup took 16.0 ms rather than 113.2 ms for explicit pair prep, and the value-and-gradient median was 24.9 ms versus 22.4 ms after caching. Cached inputs had 1.69 million versus 9.43 million elements. Shorter direct contrast steps were faster in the explicit version. These are CPU timings from a small audit and leave end-to-end search speed and long-length statistical recovery open. [Raw audit](../../experiments/results/phase_polynomial_moment_checks.json)
