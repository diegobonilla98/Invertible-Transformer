# Exact padding behaviour of a conditioned sparse sequence flow

The [source-weighted rotation](weighted_paired_rotation.md) has linear sequence cost and a marked-source response that can persist as zero pairs are added. The following variant combines it with the [depth-uniform distortion budget](budgeted_fit.md) and gives an exact relation between the dimensions.

Use the real pair masses \(e_i=\sum_h\rho_{ih}^2/(1+\rho_{ih}^2)\) without a per-position floor. Include a virtual term of fixed mass \(\sigma>0\) in the shared key and value sums. Its key and value are the outputs of the learned projection on a deterministic zero descriptor. It is an algebraic term in the conditioner, with no transported state to retain or reconstruct. Then appending pairs with zero energy leaves the complete key and value sums unchanged, including their normalization. The source-derivative proof still applies, since the total mass includes \(\sigma\), zero masses have zero state derivative and \(D e_i\) is bounded by \(2\sqrt{e_i}\) times the state perturbation norm. In the proof any term \(D e_i/e_i\) is used only for positive masses, with the variance bound extending by \(D e_i=0\) at zero. The same weight-normalized angle bound gives \(e^{2T}\) for the full inverse and forward composition condition number.

In the feature shell set the affine shift to zero. Replace each scalar \(\varphi\) by \(\widetilde\varphi(t)=\varphi(t)-\varphi(0)\). This fixes zero and ties the same monotone slope function to both directions. The inverse shifts the output by \(\varphi(0)\) and applies the original analytic inverse. The shift contributes unit determinant and leaves all Lipschitz bounds intact. A zero token remains zero through the feature shell, and a wholly zero pair remains zero under any rotation.

## Padding theorem

Consider the position-free form and a sequence of fixed matchings in which each old pair remains the same after padding and no new pair crosses the prefix boundary. For instance, for butterfly levels \(0,\dots,L-1\), this holds at a prefix size divisible by \(2^L\), with padding in whole blocks of that size. Let \(F_N\) denote the depth-\(L\) map using length \(N\) and fixed learned parameters. Write \(\lambda_0\) for the sum of the feature-shell logdet on one zero token across all layers. Then

\[
F_{N+m}(X\oplus0)=F_N(X)\oplus0,\qquad
F_{N+m}^{-1}(Y\oplus0)=F_N^{-1}(Y)\oplus0,
\]
\[
\log|\det DF_{N+m}(X\oplus0)|
=\log|\det DF_N(X)|+m\lambda_0.
\]

The corresponding inverse correction is \(-m\lambda_0\). Induct over the layers. In each feature chart the same learned map acts on every token and outputs zeros for the newly added positions. Those zero pairs then have zero contribution to the contextual moments. Their presence does not alter any original query or angle, and they stay zero under the action. Each new zero token adds its independent feature logdet and each pair action contributes zero logdet, including through its conditioner. The proof works in either direction by reverse layer order and the exact reconstruction. With fixed depth the number of active tokens can at most double at each layer, so total energy mass remains bounded under arbitrary such zero padding of a fixed input. A different position encoding, changed old pairing or nonzero padding can change the contextual moments.

The [FP64 audit](../../experiments/results/anchored_budgeted_checks.json) covers four full-Jacobian shapes with maximum discrepancy \(1.74\cdot10^{-15}\). Padding a fixed 16-token prefix to lengths up to 2,048 in both directions changed its relative state by at most \(1.67\cdot10^{-16}\), left new states zero to numerical precision and changed the direct logdet exactly by the expected zero-token sum to within \(2.28\cdot10^{-13}\). [Executable tests](../../experiments/anchored_budgeted_checks.py)
