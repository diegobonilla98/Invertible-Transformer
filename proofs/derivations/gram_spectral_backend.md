# Exact factorizations for the bounded spectral transport

Let \(X\) be tall with \(N\ge D\), \(C=X^\top X\), \(e_i=(1+\lambda_i)^{-1}\), \(s_i=\sqrt{a+(1-a)e_i}\), and \(G_{ij}=a+(1-a)e_i e_j\). Write \(C=V\operatorname{diag}(\lambda)V^\top\). The spectral map and eigenvalue map are

\[
F(X)=X V\operatorname{diag}(s)V^\top,\qquad
\lambda_i'=\lambda_i s_i^2 .
\]

One can evaluate this from a small symmetric eigensolve and the quadratic inverse on squared singular values. A finite real eigensolve evaluates the same map as the tall SVD. The transpose convention covers wide inputs. The determinant is

\[
\sum_{i\le j}\log G_{ij} +(N-D-1)\sum_i\log s_i .
\]

For a perturbation \(H\), write \(S(C)=V\operatorname{diag}(s)V^\top\). Then \(DF[H]=HS+X\,DS(C)[X^\top H+H^\top X]\). The divided-difference coefficients of \(DS\) are

\[
L_{ij}=\frac{(a-1)e_i e_j}{s_i+s_j}.
\]

There are no subtractions of near-equal eigenvalues. The inverse coefficient at \(\lambda_i',\lambda_j'\) is \(-L_{ij}/(s_i s_j G_{ij})\). This follows by differencing \(1/s_i\) and using \(\lambda_i'-\lambda_j'=G_{ij}(\lambda_i-\lambda_j)\). Both hold by continuation at repeated and zero eigenvalues. For an output cotangent \(U\), the state pullback is \(US+2X\,DS(C)[\operatorname{sym}(X^\top U)]\); the inverse uses the inverse coefficients. The output logdet is a symmetric scalar spectral function, so its gradient uses only the diagonal eigenvalue derivatives conjugated by \(V\). Neither pullback differentiates arbitrary vectors inside a repeated eigenspace. At fixed \(\lambda_i\), the forward \(a\)-derivative of \(s_i\) is \((1-e_i)/(2s_i)\). At fixed \(\lambda_i'\), the inverse \(a\)-derivative of \(1/s_i\) is \(-(1-e_i)/(2s_iG_{ii})\). The inverse logdet also includes the change of \(\lambda_i\) with \(a\).

A different exact execution factors the tall input \(X=QR\), performs a square SVD \(R=U_R\Sigma V^\top\), and takes \(Q U_R\) as left singular vectors. Reuse the same analytical SVD pullback. This avoids squaring the condition number and provides a distinct hardware option. The reduced QR and square SVD affect only execution. None of the backends solves a nonlinear inverse by iteration.

## Numerical scope

The direct Gram backend is faster on the measured small-width CUDA study shape and has an adversarial FP32 failure mode. If an almost-null direction has an eigensolve absolute error of order \(\varepsilon\|X\|^2\), the Gram method can misclassify that direction in the determinant while returning a small relative state error. A variant measures singular radii with \(\|Xv_i\|\) after computing the Gram eigenspace. This helps on certain near-rank-one inputs, while an inaccurately resolved low spectral subspace still gives incorrect individual radii. Compare the direct SVD and QR references in the stress output. This is separate from the exact-arithmetic conditioning of the underlying diffeomorphism. The nominal training study records the Gram backend, while the implementation's default remains the direct SVD.

[Underlying spectral lift](singular_value_transport.md) · [Ding et al., spectral operators](https://arxiv.org/abs/1401.2269) · [FP64 backend parity](../../experiments/results/gram_spectral_backend_checks.json) · [FP32 adversarial spectra](../../experiments/results/gram_spectral_precision.json) · [QR checks](../../experiments/results/qr_spectral_checks.json)
