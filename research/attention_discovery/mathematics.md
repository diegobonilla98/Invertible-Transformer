# Exact signed attention from positive-definite token operators

## What conditional likelihood can identify

Fix a recoverable address \(s\) and a centered payload \(v\) with nonsingular conditional covariance \(C_s\). Consider affine conditional maps \(v\mapsto S_sv+b_s\) with symmetric positive-definite \(S_s\), and score them against an isotropic Gaussian. The unique optimum is \(b_s=0\) and \(S_* = C_s^{-1/2}\). The expected negative log likelihood up to a constant is

\[
 L(S)=\tfrac12\operatorname{tr}(S C_s S)-\log\det S .
\]

On the positive cone \(\nabla L(S_*)=0\). Expanding the quadratic gives the exact identity

\[
 L(S)-L(S_*)=
 \tfrac12 \mathbb{E}\|(S-S_*)v\|^2+
 \big[-\log\det S+\log\det S_*+
 \operatorname{tr}(S_*^{-1}(S-S_*))\big].
\]

The bracket is a nonnegative Bregman divergence, with equality only at \(S_*\). With finite second moment this identity holds even if the true conditional law is not Gaussian. Conditional expected excess NLL thus controls paired squared error to a particular whitening map. If \(S,S_*\) have eigenvalues in a fixed positive interval, the inverse map error is also controlled by the resolvent identity. The statement concerns single affine fibres and a canonical map defined by the observable covariance. A whole network with moving nonlinear charts may retain substantial nonidentifiability. A density can also lack any useful covariance signal about the desired route. The paired teacher uses this convention explicitly. The prior audit's equal-covariance orthogonal family has the opposite property. [Previous symmetry witness](../independent_audit/retrieval/findings.md#when-unpaired-likelihood-identifies-the-route)

## Make the complete dynamic operator positive by construction

Each tile has \(b\le r\) tokens. A head computes conventional row-softmax weights from learned query/key features. Remove the uniform row and call the centered matrix \(A_h(s)\). Heads may use overlapping donor sets and can select different mixtures for different receivers. They directly analyze signed payload values through \(A_hv\). The transpose synthesizes signed features back to tokens. Subject to the stated normalization, use

\[
 G_h(s)=\beta_h A_h^\top A_h,\qquad
 R_h(s)=(I+G_h(s))^{-1},\qquad \beta_h>0 .
\]

All columns of \(A_h\) at padded sites are zero. Padded rows are zero as well. Only real coordinates appear in outputs and in the active determinant. Within a head the same operator is applied simultaneously to all \(p\) feature channels. Orthogonal channel rotations between stages change which original feature directions belong to which head. Across stages, these heads interact without independent input partitions. A stage \(B_j\) is the tile resolvent followed by an orthogonal channel rotation. For \(L=B_k\cdots B_1\) and a positive per-feature diagonal scale \(D\), the actual fibre map is

\[
 F_s(v)=D L^\top L D\,v .
\]

Symmetry and positivity hold with no commutativity assumptions. The inverse traverses the same palindrome, using \(I+G_h\) where the forward uses its inverse, the appropriate transposed channel rotations, and \(D^{-1}\) at both ends. Ordinary softmax is never itself inverted. The frozen and complete fibre log determinant equals \(2N\sum_f\log D_f-2p\sum_{j,t,h}\log\det(I+G_{jth})\). Varying the learned addresses changes the positive definite operator and the determinant exactly.

The whole flow uses the chart \(s=a+c\tanh(Wv+b)\), which can be inverted by subtraction at fixed \(v\) and has unit determinant. A scalar hyperbolic warp on \(s\) moves those coordinates, and a conditional location term translates the payload. Remove the location and undo the base warp to recover \(s\) first. Then apply the fibre inverse with those same recovered addresses. The block triangular Jacobian in chart coordinates establishes the full nonlinear determinant. The output has no mandatory raw preserved conditioning coordinates. The chart still defines a recoverable statistic and a fibre. [Full flow used on images](cifar_fit.py) · [Head operators](../../src/candidates/headwise_tiles.py)

The stages tile the radix digits of the integer token index. For power-of-radix lengths, changing each digit once supplies a complete temporal path between arbitrary token positions. These are allowable paths, not guarantees of dense weights, high gain or learned routing. Tiles are small, and a learned key cannot teleport to an arbitrary other key in one tile operation. Content-dependent absolute long-range spectra and generalization must be measured. Within a fixed-width head the attention analysis/synthesis is reciprocal. The full palindromic conditional linear operator is also reciprocal, which excludes general asymmetric conditional maps in one layer. Multiple moving charts and successive SPD maps lift that fixed-fibre restriction. This was not established empirically for arbitrary directed retrieval.

There is a quantitative obstruction even for two such maps on the same fibre. A product \(AB\) of positive-definite matrices is similar to \(A^{1/2} B A^{1/2}\) and has a positive eigenvalue \(\lambda\). For any orthogonal quarter-turn \(J\) satisfying \(J^2=-I\) on the entire tested fibre, and a unit eigenvector \(w\) for \(\lambda\), \(\|(J-AB)w\|=\sqrt{1+\lambda^2}\ge1\). Consequently one or two positive-definite layers on that fixed fibre cannot approximate a unit signed quarter-turn to operator error below one. This restriction does not apply to a subset of a larger unconstrained fibre, or to a changing chart. It exposes a price of the simple covariance-identifiable design.

## A structural ceiling and its removal

The first tiled construction had one feature vector \(w_h\) per head, with rows \(A_{h,i:}\otimes w_h^\top\). Although it can combine overlapping spatial donors, changes to each token remain in \(W=\operatorname{span}\{w_h\}\) at fixed addresses, before the final diagonal. This happens at every scale. The remote payload Jacobian into one token has rank at most \(H\), even across an arbitrarily large number of levels sharing this span. A wider payload does not increase that capacity.

The whole-feature heads above remove this particular ceiling. For two tokens, choose opposite query and key embeddings shared across heads. The centered attention has the form \(A=\omega\left[\begin{smallmatrix}1&-1\\-1&1\end{smallmatrix}\right]\) with \(\omega>0\). The frozen cross-token block of \(R_h^2\) is a positive scalar times \(I_p\), of magnitude \(\frac12[1-(1+4\beta_h\omega^2)^{-2}]\). Its rank is \(p\), so over all the jointly applied heads every payload channel can transfer signed information. This is a controlled witness. It says nothing about the learned minimum gain through a stack or on a natural-data cut.

## Invert the small tiles without a factorization

Because \(A_h\mathbf1=0\), the constant mode is exactly fixed. A predetermined Helmert basis \(Q\) spans its orthogonal complement. Thus \(S=I+G\) has \(\det S=\det H\), where \(H=I+Q^\top GQ\) has dimension at most three for radix four. Also

\[
 S^{-1}=I-QH^{-1}(Q^\top GQ)Q^\top.
\]

In dimensions one and two use reciprocal and adjugate formulas. In dimension three use the three row cross products divided by the determinant. This removes the general solver and avoids learning or caching a matrix basis. The implemented dense small-matrix operations still have GPU dispatch and memory costs. An implementation timing is given separately from the result that the formulas are exact in real arithmetic. [Closed-form implementation](../../src/candidates/small_tile_inverse.py)

## Global stability via projective tiles

An unguarded address-dependent affine payload map cannot have a finite global joint Lipschitz bound unless the payload matrix is constant. Fix addresses \(s\ne t\) and let the common payload grow as \(Rv\). The input difference stays fixed while the matrix difference causes order-\(R\) output separation.

A separate exact variant works on each tile's local Cartesian payload, with \(E=\|v\|^2\), \(\alpha=E/(1+E)^{3/2}\) and \(M=(I+\alpha G(s))^{-1}\). Apply \(f_s(v)=\sqrt E\, Mv/\|Mv\|\), with the continuous value zero at the origin. The local energy is recoverable unchanged. Recompute \(M\), replace it by its inverse, and renormalize to obtain the direct inverse. If \(m\) denotes the number of real tile payload coordinates, the complete tile factor is

\[
 \log|\det Df|=\log\det M-m\log(\|Mv\|/\|v\|).
\]

In polar coordinates the radius row is the identity. Derivatives through the energy-dependent matrix appear off that row. The angular determinant at fixed radius is the spherical projective determinant, equivalently obtained by differentiating \(v\mapsto \|v\|Mv/\|Mv\|\) while holding \(M\) fixed. At zero, \(M-I=O(E)\), so dividing the change of squared norm by \(E\) cancels analytically and the logdet tends to zero. The code uses scaled sums so extreme finite inputs do not first overflow when squaring.

For a fixed tile width, finite features and bounded weights, the normalized score derivative is bounded, and the eigenvalues of \(I+\alpha G\) stay in a compact positive interval. In the joint address derivative, the matrix variation is bounded by a constant times \(\alpha\|v\|\), which is at most one times that constant. The same holds for the inverse. The radial derivative includes \(\|v\|\|\partial_r M\|\) and is bounded since \(r|\alpha'(r)|\) is bounded. Disjoint tiles avoid a whole-sequence energy normalizer in each stage. The resulting bound is per stage, not uniform in trained depth. This prototype still uses the rank-one head construction and was verified numerically. It was not the model fitted on CIFAR.

Projective transport of an isotropic Gaussian is not generally likelihood-blind. At fixed radius the pushforward of the uniform angular law is proportional to \((\det M)^{-1}\|M^{-1}y\|^{-m}\) on unit directions \(y\). Equality of two such densities implies equality of their positive quadratic forms up to a scalar. Under symmetry and positivity the map is thereby identified up to the scalar already removed by normalization. This establishes a route for addressing the orthogonal symmetry without imposing distinct variances on supplied donor banks. Overlapping nonlinear projective stages need a separate identifiability argument.

Small random nonuniform attention starts generally supply usable gradients. Precisely uniform normalized attention makes the centered matrix zero. The Gram derivative then vanishes even if the softmax derivative is live. Both zero query and zero key weights also make the bilinear score derivative zero. The proved inverse does not prevent these initialization failures. Neither failure requires an open compact gate. [FP64 and realistic-precision checks](checks.json)

For the full-width linear transport an explicit additional spectral budget bounds conditional amplification with depth. Each row-stochastic tile weight matrix \(W\) has \(\|W\|_2\le\sqrt r\) and its centered form is a right orthogonal projection (on the valid coordinates), so \(\|A\|^2\le r\). For \(k\) stages and a per-block budget \(B\), cap \(\beta\le(\exp(B/(4k))-1)/r\) and cap each exterior log gain at \(B/4\). Then the fibre's singular values lie in \([e^{-B},e^{B/2}]\). Composition multiplies the bounds if the payload fibre is fixed. With changing charts the claim is restricted to the conditional matrices, since chart and address derivatives add shear. The depth test repeats the same initialization and inputs with and without this cap. The cap reduces the admissible single-stage transfer strength. [Depth evidence](checks.json)

## Constructive precedents

Static learned butterfly linear flows precede this work. The original repository also used XOR schedules for angular interactions. The construction here uses content-dependent tile operators on actual signed values, enforces joint positive definiteness by a palindrome, and derives an exact conditional-likelihood guarantee. Broad architectural priority remains open. [ButterflyFlow](https://proceedings.mlr.press/v162/meng22a.html) · [Archived relative-phase butterfly](../../proofs/derivations/butterfly.md)
