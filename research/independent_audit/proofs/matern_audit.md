# Independent checks of scalar-address Matérn value transport

## What survives the structured inverse

Let \(K_{ij}=(1+|q_i-k_j|)\exp(-|q_i-k_j|)\), \(A=D_q^{-1/2}KD_k^{-1/2}\) with row and column sums plus positive ridge on the diagonals, and \(G=\left(\begin{smallmatrix}0&A\\-A^\top&0\end{smallmatrix}\right)\). Write \(C=(I-dG)^{-1}(I+cG)\). For fixed addresses, each complex conjugate eigenpair \(\pm i\sigma\) of \(G\) gives singular value \(\sqrt{(1+c^2\sigma^2)/(1+d^2\sigma^2)}\) for \(C\). Weighted Cauchy–Schwarz gives \(\|A\|\le1\) even with the ridge. Both linear factors and all principal factors of \(I-dG\) are invertible over the reals.

Consider any prefix/suffix cut in the sorted union of query and key locations. Insert a separator \(s\) at the cut. For \(x\le s\le y\), the kernel separates as

\[
e^{-(s-x)}(1+s-x,1)\cdot e^{-(y-s)}(1,y-s).
\]

There are at most two such directions for left queries / right keys and two for left keys / right queries. Degree scaling preserves rank. Hence \(\operatorname{rank}G_{LR}\le4\), including ties. When \(d\ne0\),

\[
C=- (c/d)I+(1+c/d)(I-dG)^{-1}.
\]

By the two-block inverse formula, the off-diagonal block of \((I-dG)^{-1}\) equals \((I-dG_{LL})^{-1}dG_{LR}S^{-1}\), with invertible Schur complement \(S\). Its rank equals the rank of \(G_{LR}\). Thus every nontrivial transform with \(c+d\ne0\) exactly preserves the sorted cross-cut rank; \(d=0\) follows directly. With \(c=-d\), the transform is the identity. With \(p\) independent value channels the bound is \(4p\). This is a fixed-address payload result. Other cuts, including the cut between interleaved query and key banks, can have extensive rank. Differentiating a full learned chart also differentiates its scalar addresses. Multiple heads ordered by different learned projections generally have no common sorted cut to which this bound applies. Related inverse subblock-rank identities and ordered Matérn representations have long-standing precedents. [Nullity theorem](https://doi.org/10.1016/j.cam.2005.02.007) · [Hartikainen and Särkkä](https://users.aalto.fi/~ssarkka/pub/gp-ts-kfrts.pdf)

An independent SciPy dense construction at 27 tokens gave rank four for all four cuts and all three nonidentity gain choices in the fixture. The cancelling-gains case had zero numerical rank at threshold \(10^{-12}\). The hierarchical PyTorch solver agreed with independent states within \(1.34\,10^{-15}\), and logdets within \(1.47\,10^{-14}\). The small rank also explains the efficient direct solver and prevents conditioning on one scalar order from supporting arbitrary independently chosen routing across that order. [Results](matern_checks_88813beafa3a.json)

## Guard stability and the size of the routed signal

Use \(E=\|v\|^2\), \(\delta=0.8\tanh b\), \(s=\sqrt{1+\delta/(1+E)}\), \(\alpha=a/\sqrt{1+E/R^2}\), \(U=(I-\alpha G)^{-1}(I+\alpha G)\). The standalone guarded payload map at fixed addresses is \(v\mapsto s Uv\). Its orthogonal part preserves \(E\). In polar coordinates it acts on each sphere by a rotation and on squared radius by \(\phi(E)=E(1+\delta/(1+E))\), with \(\phi'=1+\delta/(1+E)^2>0\). Its positive determinant in dimension \(m\) is \(s^{m-2}\phi'\), including the continuous limit \(s^m\) at zero. The full fixed-address cut Jacobian acquires at most one extra rank over \(4p\): differentiating \(E\) gives a single outer product.

With varying independent addresses, \(|d\log K_{ij}|\le\|dq\|_\infty+\|dk\|_\infty=:L\). The log-derivatives of each regularized degree obey the same bound, hence \(|dA_{ij}|\le2L A_{ij}\), and \(\|dG\|\le2L\). Orthogonality gives \(\|dU\|\le2\|d(\alpha G)\|\) from \(U=2(I-\alpha G)^{-1}-I\). Now \(|\alpha|\|v\|\le |a|R\) and \(\|v\|\,\|D_v\alpha\|\le2|a|/(3\sqrt3)\). The latter follows by maximizing \(t/(1+t)^{3/2}\) for \(t=E/R^2\). The radial map has positive tangential and radial singular values \(s,\phi'/s\), bounded above and below uniformly on the domain. Composing its inverse with the opposite-signed radius-dependent rotation gives a globally bounded payload inverse derivative. The independent-address contribution to the forward derivative is bounded by \(4s_{\max}|a|R L\). These estimates concern the guarded conditional map.

This guard limits the **total Euclidean displacement** at every length. With \(s_{\min}=\sqrt{1-|\delta|}\) and \(s_{\max}=\sqrt{1+|\delta|}\),

\[
\|sUv-v\|
\le \frac{|\delta|}{2(1+s_{\min})}+2s_{\max}|a|R .
\]

The radial term uses \(|s-1|\|v\|=|\delta|\|v\|/[(1+E)(s+1)]\). The angular term uses \(\|(U-I)v\|\le2|\alpha|\|G\|\|v\|\). Thus for bounded gains and fixed \(R\), RMS movement per value coordinate decays at least as \(m^{-1/2}\). Even several such payload stages with fixed depth and unchanged interstage coordinates have bounded total displacement by the triangle inequality. If a target has mean squared displacement \(\Omega(m)\), the reverse triangle inequality in \(L^2\) gives a positive per-coordinate approximation floor asymptotically. Learned feature mixers, moving charts and length-dependent guards require their own analysis. Reported FP32/64 exact round trips at extreme magnitude can simply reflect sub-ULP motion in this guarded regime.

The address part of the unguarded fitted original layer is a separate conditioning obstruction. Write its two coordinates \(a'=a+\beta\tanh b,\ b'=b\exp(\gamma\tanh a')+\epsilon\tanh a'\). At \(a=-\beta\tanh b\) the derivative of \(b'\) with respect to \(a\) is \(\gamma b+\epsilon\). Choose payload zero and cancel the constant input chart offset to realize this witness in the full model. The observed largest ambient singular value grew from 1.71 to \(1.09\,10^5\) as \(b\) grew from 1 to \(10^6\). The full map has no global Lipschitz bound when \(\gamma\ne0\). Replacing the product \(b e^t\) by the archived scalar \(H_t(b)=\operatorname{asinh}(e^t\sinh b)\) is a possible distinct model with bounded \(\partial_t H_t(b)=\tanh H_t(b)\). Its empirical performance would require retraining. [Signed scalar chart](../../../src/candidates/signed_fibre_transport.py)

## Floating-point defect and replay

The initial guard formed \(\sum v_i^2\) directly. For FP32 with all entries \(10^{20}\), the computed energy became infinite, the forward state was finite and inverse quantities became nonfinite. The correction computes normalized squared entries using the maximum magnitude. It solves the inverse for the bounded squared scale through a sign-dependent stable quadratic formula. Source-digested outputs retain both versions. The compared trained image candidate uses the unguarded rational map, so this defect concerns the separate guard study. [Before correction](matern_checks_6174dc6233b2.json) · [After correction](matern_checks_88813beafa3a.json)

On the corrected source, both compositions are analytic at payload zero and the derivative there is \(sU\), or its reciprocal for the inverse. Full Jacobian errors against that formula were \(2.23\,10^{-16}\) or smaller in 24 coordinates. The logdet derivatives with respect to radial gain at gain zero were \(+9.6\) and \(-9.6\); its state derivatives with respect to that parameter vanished at zero payload. On a nonzero payload at gain zero the two state-parameter finite-difference errors were below \(2.44\,10^{-11}\) and logdet-parameter errors were below \(5.56\,10^{-17}\). FP32 inputs \(10^{20},10^{36}\) and FP64 inputs \(10^{140},10^{300}\) produced finite forward states, inverse states and log determinants on these fixtures. This tests the reported failure and a range of magnitudes. The state was constant across slots in the extreme tests, and at those magnitudes the predicted absolute motion is far below an ULP. [Executable checks](matern_checks.py)

## Closest mechanisms in the 87-entry registry

The closest algebraic ancestor is `gram_cayley`, a compact skew Cayley map computed from low-rank Gram factors. The nearest prior dynamic-address mechanism is `sorted_relative_edge`, which recomputes invariant keys and rotates disjoint adjacent ranked edges with smooth gates. `paired_token_rotation` and `weighted_paired_rotation` move token rows within predefined pairs. `orthogonal_channel_carrier` modulates how a fixed signed Walsh transform allocates channels. `dense_context_triangular` uses global dense attention on recoverable Gram-frame summaries, with an ordinary triangular active spline. `signed_fibre_transport` already hides a triangular transformation in a signed nonlinear chart, and `global_rms_radial` supplies precedent for a globally recoverable radius. The new combination uses its scalar address ordering solely to factor a dense value operator, with genuine signed payload movement between query and key banks. It remains a skew product in learned coordinates, with a closed base-address dynamics. This comparison covers the local registry. It gives no priority claim for the broader field. [Registry](../../candidate_registry.json)

For replay in the specified environment, run `python -m research.independent_audit.proofs.matern_checks` from the repository root. Each output filename includes the first twelve characters of the implementation SHA-256 digest.
