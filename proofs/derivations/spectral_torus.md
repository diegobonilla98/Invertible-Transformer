# Real Fourier charts for contextual diffeomorphisms

The [implementation](../../src/architectures/spectral_torus.py) supplies an invertible linear token mixer, its conjugation of elliptic spherical-fibre attention, and the forward pre-mixing composition. The three variants separate the contribution of the learned static spectral transport from that of the contextual angular action in controlled experiments.

## C1. Fixed real orthonormal chart and linear transport

For length \(N\geq1\), take the real Fourier basis indexed by positions \(j=0,\ldots,N-1\). Its ordered list consists of the mean mode \(u_0(j)=N^{-1/2}\), followed by cosine and sine pairs \(\sqrt{2/N}\cos(2\pi h j/N)\) and \(\sqrt{2/N}\sin(2\pi h j/N)\), in increasing frequencies \(1\leq h<N/2\). If \(N\) is even the last mode is Nyquist, \(u_{\rm Nyq}(j)=(-1)^jN^{-1/2}\). For \(N=1\) only the mean mode is present. Orthogonality follows from the complex roots-of-unity sums, pairing the conjugate nonreal modes. The Nyquist and mean modes are each self-conjugate, so there is one real column each.

Let \(K=\min(N,k)\) with requested rank \(k\), and let \(U\in\mathbb R^{N\times K}\) contain the first \(K\) of these columns. For feature \(f\), constrain the learned gains to \(\lambda_{hf}=\exp(\ell\,\tanh a_{hf})\), where \(\ell>0\) is finite. The same mode ordering and weights \(a_{hf}\) are reused across sequence lengths. Define

\[
L(X)_{:f}=X_{:f}+U\,\operatorname{diag}(\lambda_{:f}-1)U^\top X_{:f}.
\]

On the span of \(U\) this linear operator multiplies by the gains, and on its orthogonal complement it is the identity. Its inverse is obtained by replacing \(a\) by \(-a\), so the inverse gains are exactly \(\lambda^{-1}\). Its positive full determinant and exact logdet are

\[
\det L=\prod_{h<K,f}\lambda_{hf},\qquad \log\det L=\ell\sum_{h<K,f}\tanh(a_{hf}).
\]

The singular values of \(L\) and its inverse lie in \([e^{-\ell},e^\ell]\), uniformly in \(N\). The update \(L-I\) has ambient rank at most \(KD\), with rank exactly equal to the number of nonunit feature-specific gains. This algebra works without a solve or a division by an input-dependent statistic. A projection and reconstruction cost \(O(NKD)\) and use \(O(NK+KD+ND)\) temporary storage for a single sequence, including the basis and returned state. For \(K\) proportional to \(N\) the stated dense implementation becomes quadratic in sequence length. Fixed \(k\) gives linear work.

## C2. Exact contextual conjugation and pre-mixing

Let \(T\) denote the explicit, volume-changing elliptic attention [proved separately](torus.md). The contextual conjugation is

\[
G=L^{-1}\circ T\circ L,\qquad
G^{-1}=L^{-1}\circ T^{-1}\circ L.
\]

The Fourier chart is public and regenerated from shape. All contextual parameters are recovered from the chart's preserved block radii, as in \(T\). The linear log-determinants cancel between the ingress and egress, giving \(\log\det DG(X)=\log\det DT(LX)\). Each direction is globally smooth and orientation-preserving. By the chain rule the directionwise Lipschitz bounds for \(T\) increase by at most \(\kappa(L)\leq e^{2\ell}\), so they remain length-independent for fixed learned weights and attention width. Any depth-wide estimate must still account for compounding across different charts and nonlinear parameters.

The pre-mixing composition \(G_{\rm pre}=T\circ L\) instead has inverse \(L^{-1}\circ T^{-1}\) and \(\log\det DG_{\rm pre}(X)=\log\det DT(LX)+\log\det L\). Its inverse logdet subtracts the same linear term. With identity \(T\), the conjugation is identity, while the pre-mixing composition retains the static linear transport. This is a distinction between the transformations, including as density estimators. Dynamic spectra would need a separate recoverability and determinant proof.

The conjugate preserves the block radii of \(LX\), where each block is a paired or tripled feature subset at one position. Consequently a stack with the same exact \(L\) still operates separately on angular blocks in that chart when the block grouping is fixed. Distinct gains between layers can break this fixed mixed-radius constraint, because intervening chart changes mix the positions prior to the next angular action. The no-go for one fixed chart still applies to target motions that change those mixed radii. By taking rank one, the conjugation reproduces [the mean-mode architecture](mixed_torus.md) exactly over the reals.

## C3. Receiver rank and scope of positional structure

For the linear map \(L\), the off-diagonal token block from source \(j\) to receiver \(i\) is a diagonal feature matrix with entries \(\sum_{h<K}u_h(i)u_h(j)(\lambda_{hf}-1)\). It can have rank \(D\) for each pair of distinct positions even at rank one, but across all sources and receivers its departure from the identity is limited to \(KD\) directions. Additional modes let the response vary with both positions, including separated pairs. For example, an equally scaled complete sine/cosine pair at frequency \(h\) yields an interaction proportional to \(\cos(2\pi h(i-j)/N)\).

Let \(J=DT(LX)\) as an operator on all \(ND\) coordinates. Since \(L-I\) and \(L^{-1}-I\) both have rank at most \(KD\),

\[
DG(X)-J=(L^{-1}-I)J L+J(L-I),\qquad
\operatorname{rank}(DG(X)-J)\leq 2KD.
\]

The comparison to \(J\) is at the same mixed input, essential because \(DT(X)\) can differ independently. With constant conditioning, \(J\) is tokenwise block diagonal, so any disjoint sender–receiver submatrix of \(DG\) has rank at most \(2KD\). With the learned conditioner, the bound is on the *additional* chart-induced interaction and excludes the baseline contextual contribution from \(J\). Together with the mean-mode witness, it shows that individual cross-token blocks can be full feature rank even with a low-rank chart and no learned pairwise context. Therefore full cross-token rank alone cannot distinguish a useful contextual mechanism from a well-chosen static position mixer.

The Fourier chart is indexed by fixed positions. For \(k>1\), arbitrary token-permutation equivariance generally fails even when the attention uses only content. A permutation commuting with the featurewise spectral operators and respected by \(T\) is a symmetry of \(G\). For example, cyclic shifts commute with \(L\) when the gain is equal across each sine/cosine pair, treating an omitted partner as unit gain. The Nyquist and mean modes each stay one-dimensional under shifts. A shift symmetry of \(L\) may still be broken by fixed positional features of \(T\). The mean-only chart retains full token permutation equivariance in content-only mode. There is no causal token order in either direction.

## Numerical scope and precedent

The [CPU checks](../../experiments/spectral_torus_checks.py) cover \(N=1\), Nyquist and odd lengths, both attention kernels, clipped \(K\), exact linear and nonlinear determinants in both directions against full autodiff Jacobians, parameter directional derivatives, independent inverse inputs, and receiver rank. The maximum basis orthogonality discrepancy over the tested shapes through \(N=4096\) was \(2.38\times10^{-7}\) in FP32 and \(2.22\times10^{-15}\) in FP64. Maximum full FP64 Jacobian determinant discrepancy was \(1.01\times10^{-15}\). In the \(N=9,D=2\) rank fixture, \(K=1,2,3\) gave rank \(4,8,12\) for the departure from \(DT(LX)\), matching the \(2KD\) ceilings in both the constant and learned contexts. The first-from-last token block had full rank two in all six sampled cases. On the repeated untuned \(N=31,D=6,K=6\) depth-12 CPU check, maximum roundtrip errors over the tested scales were \(8.94\times10^{-16}\), \(8.37\times10^{-7}\), \(4.79\times10^{-4}\), and \(3.22\times10^{-3}\) for FP64, FP32, FP16 states and BF16 states, respectively. These are small numerical checks on the chart and its inverse. [Raw outputs](../../experiments/results/spectral_torus_checks.json).

Fourier-domain token mixing and learned Fourier-mode operations are established in Transformers. This chart uses bounded fixed-basis scales for an exact inverse and composes them with an independently invertible attention primitive. The linear chart itself is a standard spectral construction, and the code and proofs provide no empirical advantage or priority claim. [FNet](https://aclanthology.org/2022.naacl-main.319/) · [Adaptive Fourier Neural Operators](https://openreview.net/pdf?id=EXHG-A3jlM).
## Learned orientation within the chart span

Let \(U\) denote the selected real Fourier basis at length \(N\), with \(k\) retained columns. With the optional learned modes use \(UQ\), where \(Q=(I-S)^{-1}(I+S)\) is the Cayley transform of the skew part of a learned \(k\times k\) matrix divided by \(\sqrt{k}\). The shortest supported lengths use the leading \(k\)-row and \(k\)-column submatrix. Because \(Q\) is orthogonal, all exact determinants and spectral bounds for \(L\) hold with \(UQ\) in place of \(U\). This allows the \(D\) feature charts to share a learned mode orientation and keep independent eigenvalues. The direct implementation uses an additional \(O(k^3+Nk^2)\) arithmetic cost to form the rotated basis. The fixed-mode path retains its previous implementation. This parameterization has an exact differential audit. Its density fit has not yet been measured.
