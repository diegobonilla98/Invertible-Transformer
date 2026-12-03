# Exact mixed characters on two companion planes

The [aligned quaternion chart](orthogonal_anchor_transport.md) expresses the normalized companion of each token pair as \(v\in\mathbb R^4\). Write \(v=(z_1,z_2)\in\mathbb C^2\), with \(z_j=r_j e^{i\theta_j}\). Let \(I\) be the recovered chart signature, including the original gate \(g\in[0,1]\). Learn two complex centers \(b_1(I),b_2(I)\) with magnitudes at most one by the same dense multi-head readout that supplies the scalar tables. Define

\[
w(s)=\frac{s}{s+\varepsilon}(1-s)_+^2,\quad
\widehat w(s)=\frac{w(s)}{\max_{t\ge0}w(t)},\quad
a_j=\kappa g\,\widehat w(r_1^2)\widehat w(r_2^2)b_j(I).
\]

The implementation uses \(\varepsilon=0.04\) and \(\kappa=0.55\). The positive stationary point is \(s_*=2\varepsilon/(3\varepsilon+\sqrt{9\varepsilon^2+8\varepsilon})\), so the coefficient bound follows without a numerical optimizer.

## Forward, inverse and full determinant

Take the character matrix \(K=k\begin{pmatrix}1&1\\1&-1\end{pmatrix}\), where the implementation supports \(k=1,2\). For the independent control use \(K=2kI_2\). Set \(\psi=K\theta\) modulo \(2\pi\), and define \(D_j=1+\bar a_j e^{i\psi_j}\). Since \(\operatorname{Re}D_j\ge1-\kappa\), the argument uses its unique branch on the open right half-plane. The joint angular step is

\[
\theta'=\theta-2K^{-1}\arg D,\qquad
\log\det J_{\rm angle}=\sum_j[\log(1-|a_j|^2)-2\log|D_j|].
\]

The radii stay fixed. For \(k=1\) the mixed action multiplies the first companion plane by \(\bar D_1\bar D_2/(|D_1||D_2|)\) and the second by \(\bar D_1 D_2/(|D_1||D_2|)\). The independent control multiplies each plane by \(\bar D_j/|D_j|\). For \(k=2\) take each factor \(\bar D_j/|D_j|\) through its positive-real square-root branch before combining factors. These real Cartesian formulas use no trigonometric or iterative inversion in either harmonic arm.

**Inverse.** In quotient coordinates each map is the circle Möbius map \(w\mapsto(w+a_j)/(1+\bar a_j w)\), with inverse parameter \(-a_j\). The lifted map is well-defined on the torus because the angular increment is periodic in each input angle. After using signs \(+a\) and \(-a\), the quotient returns to the original point. The lift could only differ by a member of the finite deck group of \(K\). Scaling \(a\) continuously to zero makes this member constant and equal to the identity, in both composition directions. The original radii and signature allow both directions to use the same coefficient magnitudes and readout.

**Determinant.** At fixed radii the angular derivative is \(K^{-1}\operatorname{diag}((1-|a_j|^2)/|D_j|^2)K\). The exact full Cartesian determinant of the local angular step equals the product of those two factors. Here the block of unchanged radii is the identity, and the polar volume \(r_1r_2\,dr_1\,dr_2\,d\theta_1\,d\theta_2\) is equal at both endpoints. Derivatives through the two radii are off-diagonal. At strictly positive gates the angular step acts only inside the product of the open unit disks, a subset of the companion cube with all its tail values zero. It stays there with the same signature and both positive radii. Outside it is identity. Derivatives through attention into the moving angular blocks are off-diagonal after listing the fixed chart coordinates first. Add the above logdet to the original scalar and anchor polar logdets. Inverse reconstruction applies the angular inverse first and the scalar inverse second.

**Degenerate planes and seams.** Each \(|a_j|\) is \(O(r_i^2)\) when either plane \(i\) collapses. Both rotations then displace the other plane by \(O(r_i^2)\), and their partial derivatives with respect to the collapsing plane's Cartesian coordinates are \(O(r_i)\). The factor \(1/r_i\) for the angle derivative is canceled by the quadratic vanishing. Derivatives of the softened radial envelope in the same coordinates are \(O(r_i)\). This yields an identity continuation through either zero plane. At \(r_i=1\) the squared cutoff and its first derivative vanish, which yields an identity continuation through the disk boundary as well. If the Cartesian implementation masks values before computing squared norms, outside the enclosing cube the action already equals the identity. The two formulas thus define globally \(C^1\) maps and inverses for all admissible trained weights.

## Distortion and computation

On the regular set the angular singular values in phase coordinates belong to \([(1-\kappa)/(1+\kappa),(1+\kappa)/(1-\kappa)]\) because both implemented matrices are scaled orthogonal. Cartesian angular coordinates conjugate the angular derivative by \(R=\operatorname{diag}(r_1,r_2)\). For the independent control the derivative commutes with \(R\). In the mixed case the off-diagonal entries before this conjugation are \((d_1-d_2)/2\), with \(d_j=(1-|a_j|^2)/|D_j|^2\). They are \(O(r_1^2r_2^2)\) uniformly on the compact support, since \(d_j-1=O(|a_j|)\). Hence the factors \(r_1/r_2\) or \(r_2/r_1\) leave a bounded off-diagonal contribution even under arbitrarily uneven radii. Radius-to-angle derivatives are bounded by smoothness of the envelope and the nonzero denominator, with the conversion to Cartesian displacement multiplying by \(r_i\le1\). The inverse shares the same bound. These local claims cover fixed recovered parameters and all plane radii; learned signature derivatives must additionally be accounted for in the full chart.

For a fixed feature width and head width, a length-uniform single-layer bound also follows under the implemented bounded projection and support assumptions. Each active band's chart motion has bounded partial derivatives in itself and in its table coefficients because its anchor and companion receivers lie in a bounded region away from the raw anchor singularity. For an inactive band, the direct term is identity and the coefficient derivative vanishes. The signature is a smooth bounded-derivative function on each band. For instance, anchor direction is suppressed on a neighborhood of zero, and its derivative is bounded outside that neighborhood. The aligned partner tail taper gives bounded signature derivatives where its product gate is nonzero. Any hard bounding-box mask in the numeric realization acts on a region where the changed part is identically zero. These facts give bounded block-diagonal analysis and synthesis derivatives and a bounded block-diagonal coefficient derivative.

For dense softmax at fixed head width \(W\), all logits have absolute value at most \(\sqrt W\) because query and key components lie in \([-1,1]\). For \(P\) pairs, each weight \(A_{ij}\) is at most \(\exp(2\sqrt W)/P\). The value and key derivative blocks have norms bounded by a fixed constant times \(A_{ij}\), from
\[
\delta o_i=\sum_j A_{ij}\delta V_j+\sum_j A_{ij}(V_j-o_i)\delta\ell_{ij}.
\]
The query term is block-diagonal in pair indices with a fixed norm bound. The weighted block norm is bounded by the square root of the product of the row and column sums of its nonnegative block-majorizing matrix. These sums are bounded independently of \(P\). The same projection and attention are used in both directions. The resulting global single-layer bi-Lipschitz bound is qualitative and can grow rapidly with width and when multiplied through depth. It does not imply stable reduced precision or competitive measured runtime.

The angular step uses constant arithmetic per four-dimensional band with a constant number of reductions and square roots. The overall layers retain quadratic dense attention at the chosen width. The two-character quotient geometry is a fixed-width instance of [earlier overlapping character lifts](overlapping_character_heads.md), with [classical Möbius circle transport](https://proceedings.mlr.press/v119/rezende20a.html). The scoped implementation here supplies smooth two-disk support, independently matched readout shape and an ambient aligned-chart insertion. A comparison at fixed radii shows a genuine mixed-phase capacity gain over independent phase factors. It gives no universality result for these fixed character matrices.

## Final likelihood signal for a rotation control

If a final action consists of independent angle shifts that depend only on the preserved radii and signature, its extra logdet is zero. Its score under an isotropic Gaussian stays exactly constant. The same action before a diagonal Gaussian scoring map with unequal scales in a physical rotation plane can have a nonzero likelihood derivative. If the scoring precision matrix is \(A\) and a skew generator is \(J\), the infinitesimal score is \(-x^\top A J x\). It vanishes identically precisely when \(AJ=JA\). In raw paired rows the equal scales applied across tokens commute with their Haar sum and difference but need not commute with the aligned companion rotation in feature coordinates. A shared diagonal tail therefore removes the mathematical zero-gradient confound. The numerical readiness test checks the actual implementation and a fixed fixture.
