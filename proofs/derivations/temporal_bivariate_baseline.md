# Calibrated conditional bivariate velocity baseline

The [implementation](../../src/baselines/temporal_bivariate.py) provides an optional fixed trajectory calibrator and a learned exact bivariate coupling for real sequences of planar velocities. It uses a temporal checkerboard partition. In each stage both coordinates of every donor token are copied and both coordinates of every active token can change. Alternating the partition lets every token change in the two-stage baseline.

## Exact conditional map

For the given stage, let \(C_i\) be the active token's context from only copied tokens. The conditioner uses the two nearest donor vectors with missing-neighbor flags and position harmonics, then cross-attention over all copied vectors. The choice of softmax or bounded factored attention has no effect on the triangular argument. Within active token \(i\), set
\[
t_1=s_1(z_1;C_i),\qquad t_2=s_2(z_2;C_i,t_1),
\]
where \(s_1,s_2\) are monotone rational-quadratic splines with unit endpoint slopes and identity exterior. The second spline's parameters have an additional bounded dependence on the observed first spline coordinate. A standalone variant evaluates two independent splines in one vectorized call.

The physical conditional innovation is
\[
x_i=\mu_i+R_{\theta_i}
\begin{pmatrix}1&0\\ b_i&1\end{pmatrix}
\operatorname{diag}\big(e^{\ell_{i1}},e^{\ell_{i2}}\big)
\begin{pmatrix}t_1\\t_2\end{pmatrix}.
\]
The shift, rotation, shear and scales are all functions of the copied context. The positive diagonal allows both scales to vary, while the shear and rotation provide a fully oriented conditional bivariate affine map within the selected parameter bounds. The inverse reads \(C_i\) from the output, removes the shift, rotation, shear and scales, and reads both \(t_1,t_2\). It inverts \(s_1\) and \(s_2\) analytically, passing the already observed \(t_1\) to \(s_2\). No sequential scan across token positions is needed in either direction. The within-token dependence requires two scalar spline stages, independent of sequence length.

The complete Cartesian differential is block triangular in copied/active order, with two-dimensional diagonal blocks for the active tokens. The triangular bivariate spline and shear have respective determinant \(s'_1(z_1)s'_2(z_2)\) and one, and the rotation determinant is one. The complete forward log determinant is
\[
\sum_{i\text{ active}}\left[\log s'_1(z_{i1})+\log s'_2(z_{i2})+\ell_{i1}+\ell_{i2}\right].
\]
The second spline slope is evaluated holding \(t_1\) fixed. All derivatives through the donor context and the first-to-second spline conditioning occur in off-diagonal blocks of the corresponding factorizations. The inverse obtains the opposite determinant at corresponding inputs. Finite trainable parameters, bounded log scales and strictly positive spline widths, heights and slopes give a global diffeomorphism including outside the spline support. A one-token sequence uses the identity. This is a deliberately conventional coupling control with explicit partitions and an optional within-token order. It does not impose a global joint Lipschitz bound: if an affine scale changes with a donor, the derivative into another token can grow with the size of its active coordinate.

## Fixed physical calibration and costs

For train examples of one length only, the optional calibrator fits the full flattened location and covariance, shrinking toward the covariance diagonal and adding a strictly positive variance-scaled ridge. Write \(LL^{\mathsf T}\) for the regularized covariance. The fixed inverse from physical data toward standardized state is \(L^{-1}(x-\mu)\) and the generative direction is \(\mu+Lz\). The calibration log determinant is \(\pm\sum_k\log L_{kk}\). Both matrices are compiled once and inference uses dense matrix multiplication, with no sample-dependent solve. The calibrator accepts a training tensor from the caller and performs no data loading. A model can instead be given a common external calibrated state to preserve matched preprocessing.

Defaults are two temporal stages, width 12, two attention heads, four spline bins per coordinate, bound 3.5, softmax, and within-token spline dependence. The model has 2,166 trainable scalars, or 1,880 with independent token splines. The fitted calibration has no trainable parameters during flow fitting. At fixed width and bin count, softmax has quadratic sequence work and the factored kernel has linear sequence work. The separate fixed full-trajectory calibrator has quadratic work and storage in \(N\), so use a common banded or other structured calibration for longer sequences when that cost matters. The inverse runs the same number of conditional blocks as the forward; scoring receives the full physical calibration determinant when one is installed.

## Independent checks

The [CPU audit](../../experiments/temporal_bivariate_checks.py) compares the affine calibration to NumPy and SciPy, the per-token inverse to a scalar bisection reference, and the complete Jacobians to autodiff. It also checks both inverse directions, spline boundaries, odd parity, independently sampled output points and readout parameter gradients. For length 16 with a full fitted calibration and randomly perturbed controls, worst FP64 reconstruction was \(4.35\times10^{-12}\), the complete ambient log-determinant disagreement was \(2.14\times10^{-13}\), and the inverse Jacobian product differed from the identity by \(2.54\times10^{-11}\). Uncalibrated single blocks had smaller errors, with ambient log-determinant differences below \(1.8\times10^{-15}\). [Recorded audit](../../experiments/results/temporal_bivariate_checks.json)

The [synthetic comparison](../../experiments/temporal_bivariate_synthetic.py) uses 4,096 training and 4,096 independent held draws of a 16-by-2 model with signs and local and global donor context controlling conditional offset, rotation, covariance and one monotone nonlinearity. The teacher evaluates its likelihood at sampled observations from the original Gaussian latent draws using its true determinant. Both learned arms start after the same training-only Cholesky calibration, and use three matched minibatch seeds, 160 updates, and comparable CPU fit times of about two seconds per seed. The bivariate arm has 2,166 scalars and the existing feature-spline plus attention-spline control has 2,168. Held NLL is \(1.44994\)–\(1.45241\) for the bivariate arm, \(1.48907\)–\(1.48969\) for the matched spline control, \(1.49450\) for the calibrated Gaussian, and \(1.41019\) for the oracle, in nats per physical coordinate. The teacher's alternating temporal layout is supplied to the bivariate arm. The comparison establishes conditional-capacity separation on this synthetic distribution. [Training and held scores](../../experiments/results/temporal_bivariate_synthetic.json)

Across both observed-data and independent-latent FP32 closure checks for the fitted bivariate models, maximum state error was (1.38	imes10^{-6}) and maximum log-determinant closure was (1.44	imes10^{-6}). The model uses established checkerboard coupling and analytically invertible rational-quadratic splines. Its intended comparison value is a strong, trainable, context-dependent bivariate control at a matched parameter count. [Real NVP](https://arxiv.org/abs/1605.08803) · [Neural Spline Flows](https://proceedings.neurips.cc/paper/2019/hash/7ac71d433f282034e088473244df8c02-Abstract.html)
