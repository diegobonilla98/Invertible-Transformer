# Directionality, propagation and what likelihood can see

## What Gram tiles remove

Let \(e=\mathbf1/\sqrt n\), \(U=ee^\top\), and \(P=I-U\). Row-stochastic attention fixes \(e\), so the Gram baseline uses \(A=W-U=WP\). The symmetric Gram also fixes the orthogonal split: \(A^\top A e=0\). Thus its tile acts as identity on constants and cannot move any contrast into the mean. It also erases directed information before the mirrored composition: any two centered matrices with the same Gram produce identical stages. Transposing a stage inside the full palindrome additionally forces reciprocity for the whole fibre.

The small-gain order illustrates a separate restriction. Let the contextual deviation satisfy \(\|A\|=O(\epsilon)\). Then \(R_{\rm G}=I-\beta A^\top A+O(\epsilon^4)\). A distinct-address signal through two layers of weak crossed cuts can begin at fourth order in \(\epsilon\). A product expansion only has a contribution for a token pair if there is a path along the corresponding block factors. In particular any off-tile corner requiring two crossing stages has each path bounded by the product of those two cross-stage block norms and other unchanged or within-tile factors. A dense tile removes the path product, while retaining the second-order Gram response. This expansion diagnoses mechanisms, not measured effects on its own.

The frozen CIFAR comparison measures each stage separately, the complete palindrome, an equal-power non-mirrored sweep, and a dense tile at the original coefficients. The sweep squares each local resolvent and omits the inter-stage channel rotations to isolate ordering. It is not a new trained arm. [Prespecified intervention](protocol.md) · [Raw checks](checks.json)

## Direct row-stochastic resolvent

Use the same learned logits, heads, payload dimensions, orthogonal channel rotations and outer scales. Replace each tile solve by

\[
 M=(1+\alpha)I-\alpha W,\qquad R=M^{-1},\qquad 0<\alpha<1 .
\]

Writing \(\tau=\alpha/(1+\alpha)\) gives \(R=(1-\tau)\sum_{j\ge0}\tau^j W^j\). This establishes nonnegativity and row sums one. The implementation uses a direct LU solve, not the series. In the corresponding weighted operator on signed values, every recipient reads overlapping donors with its own weights. A tile has generally asymmetric forward and inverse action. Using forward token factors again on the mirrored sweep, while transposing the channel rotations, keeps the two-pass scaffold and removes the positive-definite restriction. At fixed recovered context the full sequence is still a palindrome of individually invertible steps. Its inverse reverses the order and uses \(M\) instead of \(R\).

Since \(\rho(\tau W)<1\), every eigenvalue factor of \(I-\tau W\) is nonzero. Its real eigenvalue factors are positive and complex pairs contribute positive products. The forward full fibre logdet is \(2N\sum_f\log D_f-2p\sum_{j,t,h}\log\det M_{jth}\), with \(p\) channels per head. The existing additive chart and evolving statistic yield the same ambient block-triangular proof. Their determinant factors are unchanged. Invalid padding is a decoupled identity. No train–inference difference or stored data-dependent state enters either direction. A Markov resolvent also occurs in the power-series derivation of PageRank. The tensor here acts on signed values and is inverted directly. [Primary stochastic-matrix reference](https://www2.cs.uh.edu/~ceick/7363/Papers/langville.pdf) · [Implementation](../../src/candidates/directional_tiles.py)

At uniform attention \(R_0=U+(1+\alpha)^{-1}P\). The first derivative \(\mathrm dR=R\alpha(\mathrm dW)R\) is nonzero for any nonzero \(\mathrm dW\) at uniform weights. In contrast the Gram derivative vanishes there. Both formulations can remain flat if the query and key score itself has a vanishing derivative. Full support does not guarantee large learned transfers.

### Centering and likelihood

In the split \(e\oplus e^\perp\),

\[
 W=\begin{pmatrix}1&b^\top\\0&B\end{pmatrix},
 \qquad
 R=\begin{pmatrix}1&\alpha b^\top[(1+\alpha)I-\alpha B]^{-1}\\
 0&[(1+\alpha)I-\alpha B]^{-1}\end{pmatrix}.
\]

Replacing \(W\) by \(U+PWP\) removes contrast-to-mean transfer and leaves the contrast block and determinant exactly unchanged. This is a fixed-weight clean test of one specific meaning of centering. The modified matrix can have negative entries. It remains invertible by the identical diagonal blocks. Replacing \(W\) by \(W-U\) while changing the reference identity to \(P\) gives the original \(I-W=P-(W-U)\). Such centering removes nothing. Conversely the Gram centering removes mean injection entirely.

For conditional Gaussian likelihood with a fixed address and centered payload covariance \(C\), the map \(S\) is observable through \(K=S^\top S\), since expected NLL depends on \(\operatorname{tr}(KC)\) and \(\log\det K\). If two invertible maps have identical \(K\), they differ by a left orthogonal factor. A single token operator preserving constants adds the condition \(Se=e\); hence permissible orthogonal factors fix \(e\). This implies an identifiable directed component \(S^\top e=K e\), which is precisely the mean functional on input values. Directions of contrast output can still be ambiguous. At \(n=2\), positive determinant makes a constant-fixing orthogonal ambiguity trivial. At \(n\ge3\), take a strictly positive \(W\), fix \(\alpha>0\), and multiply \(R\) on the left by a small nontrivial orthogonal rotation fixing \(e\). The inverse remains a strict off-diagonal M-matrix by openness. Define \(W'=(1+\alpha)I/\alpha-(OR)^{-1}/\alpha\). Its row sums stay one and every entry stays positive for sufficiently small rotation, so the ambiguity exists within the unrestricted dense Markov resolvent family. The parametrized softmax may realize only a subset. Exterior scaling and moving charts add other degrees of freedom in the complete flow. The useful likelihood gradients observed here do not imply recovery of a prescribed directed map from arbitrary densities.

### Conditioning and restrictiveness

For every tile, \(\|R\|_\infty=1\) and \(\|M\|_\infty\le1+2\alpha\). With the positive stationary distribution \(\pi\) of the real softmax rows, Jensen gives \(\|W\|_{L^2(\pi)}\le1\) and \(\kappa_{L^2(\pi)}(R)\le1+2\alpha\). This need not be a strong Euclidean bound. For a limiting star attention \(W=\mathbf1 e_1^\top\), \(R=(I+\alpha W)/(1+\alpha)\), and a single donor broadcasts to all recipients. Its Euclidean condition number grows with tile size. Removing mean injection in that fixture gives condition \(1+\alpha\). Well-conditioned tiles in their own weighted norms are not a guarantee of conditioning across composed stages with different stationary distributions. Moreover the joint address derivative of any nonconstant linear payload matrix grows with unbounded payload along a suitable ray.

A single Markov head is still a convex combiner. It can transfer arbitrary signed input features, though it cannot produce arbitrary negative token weights. Its diagonal is at least \(1/(1+\alpha)\), so a unit pure copy from a different donor is excluded at finite strength. Fixed channel rotations between scales can create signed channel interactions but do not grant arbitrary directed-map realizability. The controlled teacher uses a forward mixture \(0.56 I+0.44 W_{\mathrm{teacher}}\), which differs from this resolvent and its mirrored square. The dense student has all spatial interactions available in one stage. In the non-mirrored fixed-address comparison the lower bound against all symmetric maps is the skew component of the teacher in Frobenius norm. [Synthetic protocol](protocol.md) · [Paired and likelihood evidence](retrieval_results.json)

## Why averaging can be the wrong direction for likelihood

For one channel on a fixed fibre, let its covariance be \(C=\lambda_e U+\lambda_c P\), with \(\lambda_e>\lambda_c>0\). Consider any product of Markov resolvents and a common positive scale \(t\). In the \(e\oplus e^\perp\) coordinates its matrix is \(\left[\begin{smallmatrix}t&b^\top\\0&V\end{smallmatrix}\right]\). The quotient determinant satisfies \(|\det V|\le t^{n-1}\), since a product of row-stochastic matrices is row-stochastic. Expected NLL up to constants is

\[
 \tfrac12\lambda_e t^2+\tfrac12\lambda_c(\|V\|_F^2+\|b\|^2)
 -\log t-\log|\det V|.
\]

At fixed determinant, the arithmetic–geometric mean inequality minimizes \(\|V\|_F^2\) when all singular values are equal. Dropping \(b\) only improves the bound. The optimum common quotient singular value under the determinant constraint is therefore \(\min(t,\lambda_c^{-1/2})\). For \(t\le\lambda_c^{-1/2}\), the remaining scalar optimum has \(t^2=n/[\lambda_e+(n-1)\lambda_c]\). For \(t>\lambda_c^{-1/2}\) the mean term is increasing because this is beyond \(\lambda_e^{-1/2}\). The globally best scaled identity attains the bound on the closure of this class. Thus the original averaging orientation cannot improve even over a scalar map on this covariance. This applies to every row-stochastic factor under the stated assumptions. Nonlinear charts and channel mixing can change the covariance seen at later layers.

The same system used in the other direction, \(S=t[I+\alpha(I-W)]^2\), solves this example exactly with \(W=U\), \(t=\lambda_e^{-1/2}\) and \(1+\alpha=(\lambda_e/\lambda_c)^{1/4}\). Whitening then subtracts a positive weighted donor read to amplify relative contrasts. A single coefficient can also learn either direction directly. For \(-1/2<\alpha<0\), the system equals \(I-\lvert\alpha\rvert(I-W)\), with a diagonal weight of at least \(1-\lvert\alpha\rvert\), strict diagonal dominance, and a direct inverse. More generally the eigenvalues \(1+\alpha(1-\lambda(W))\) avoid zero throughout \(-1/2<\alpha<\infty\). The implemented signed variant uses \((-0.22,0.88)\), leaving both conditioning margins positive. Reversing the direction reverses the logdet sign. The same moving-statistic inverse still applies. [Oracle and ambient checks](contrast_oracle.json) · [Development protocol](contrast_protocol.md)

Both directions retain a deeper constraint. At fixed chart addresses, each head fixes an exactly token-constant donor payload. Channel rotations preserve the constant-token subspace, and the exterior feature scalings are independent of context. Consequently the entire conditional operator acts on the constant-token subspace by a fixed feature map, regardless of the attention weights, sign or number of scales. The full raw-state derivative can differ because the chart changes with the input. A family of conditional covariances with independently moving mean-mode variance exposes the fixed-fibre limitation; adjusting the sign of a Laplacian alone cannot make that mode adaptive.

The smallest theoretical relaxation is a separately recoverable gain on the constant mode. If \(Me=e\) and \(\zeta(s)\) is any real scalar, set \(\widetilde M=M+(\exp\zeta-1)U\). In the block split only the top-left entry changes, so

\[
 \log\det\widetilde M=\log\det M+\zeta,\qquad
 \widetilde M^{-1}=[I+(\exp(-\zeta)-1)U]\,M^{-1}.
\]

This is a direct consequence of block elimination or the rank-one inverse formula. It identifies how to test the deeper assumption next. It does not show that changing the constant mode improves natural density or long-range contextual representation.
