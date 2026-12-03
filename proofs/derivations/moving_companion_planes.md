# Donor-dependent motion of the hidden companion planes

## An exactly invertible conditional teacher

Let \(D\) and \(X\in\mathbb R^4\) have independent standard Gaussian coordinates. Let \(O_0\) be a fixed orthogonal frame and \(R_{02}(\theta)\) the Givens rotation between the first and third real coordinates. Set

\[
O(d)=O_0 R_{02}(\theta(d)),\qquad \theta(d)=0.88\tanh(1.6d),\qquad
c(d)=.68\exp\!\left[i\big(.43+.64\tanh(.85d)\big)\right].
\]

In the frame \(O(d)\), apply the [guarded order-(2,2) chart](mixed_harmonic_teacher.md) with center \(c(d)\). Write its four-dimensional generative action as \(M_{c(d)}\). The observed teacher has forward map

\[
(d,x)\longmapsto(d,O(d)M_{c(d)}(O(d)^\mathsf{T}x)).
\]

The inverse uses the same \(O(d)\) and the negative center. The donor is unchanged, and both orthogonal factors have unit absolute determinant. In the complete Cartesian Jacobian, differentiation through \(O(d)\) and \(c(d)\) contributes to the donor column below the identity donor row. The log-determinant is therefore exactly that of the inner angular chart. Both the learned and teacher Givens products can be evaluated directly in reverse order with signs reversed. No transport parameters need to be reconstructed from the rotated companion.

At each donor, the companion mean is zero, the covariance is \(I_4\), and the law outside the angular chart's outer norm cutoff agrees with the Gaussian base. The conditional density is a Gaussian times the chart's exact normalized angular factor. The receiver's pooled marginal is a mixture in moving frames, for which Gaussian covariance alone gives no Gaussian-law conclusion.

## Obstruction for a static chart

In a test direction \(t\), the conditional fourth Gaussian Hermite moment has the quartic form

\[
P_d(t)=\operatorname{Re}\!\left(\gamma(d) z_{1,d}(t)^2 z_{2,d}(t)^2\right),
\qquad
\gamma(d)=\tfrac34\overline{c(d)}\,\mathbb E_r[r_1^2r_2^2H(r)],
\]

where \(z_{1,d},z_{2,d}\) are the two complex projections in frame \(O(d)\) and \(H\) is the existing radial guard. Its ambient gradient vanishes precisely on the union of the two physical planes by [the quartic identifiability result](mixed_plane_recovery.md). Any fixed frame with an arbitrary donor-dependent center yields that same frame's two planes whenever its amplitude is nonzero. Exact agreement therefore requires the fixed and moving unordered pairs to agree at nearly every donor. The continuous tilt has \(\theta'(0)\ne0\) and changes the projection of the first physical coordinate onto the second plane, so this is impossible.

There is a quantitative obstruction even if the static model can choose the best unrestricted measurable center at each donor, subject to a fixed magnitude cap strictly below one. Represent \(P_d(t)=T_d[t,t,t,t]\) by its symmetric fourth tensor. A model in any single static order-(2,2) chart has fourth tensor in a fixed real linear subspace of dimension at most two, spanned by the real and imaginary parts of the fixed character polynomial. Let \(G_D=\mathbb E_D[T_D\otimes T_D]\) on the space of symmetric quartic tensors with Frobenius inner product. The expected squared residual of approximating \(T_d\) by any fixed two-dimensional subspace is at least

\[
\sum_{j>2}\lambda_j(G_D)
\]

with decreasing eigenvalues. The bound grants more than the static model because it allows every two-dimensional subspace and every coefficient in it.

This tail energy is strictly positive in the experiment. Work in the latent coordinates at \(d=0\). The polynomial \(P_0\) is nonzero and has block bidegree \((2,2)\). The first donor derivative retains part of that bidegree and gains terms of bidegrees \((3,1)\) and \((1,3)\), since the active rotation moves one real axis into the other complex plane. At least one of these new real polynomials is nonzero for any nonzero \(\gamma(0)\). For example, the \((1,3)\) component is a nonzero constant times the real part of \(\gamma(0) z_1 x_2 z_2^2\), with \(x_2=\operatorname{Re}z_2\). The second derivative is nonzero on the second plane, where the previous two derivatives vanish. With \(z_1=0\), the leading polynomial term near zero donor is \(\theta'(0)^2 d^2 \operatorname{Re}(\gamma(0) x_2^2 z_2^2)\), which cannot vanish for every \(z_2\). Thus \(T_0,T'_0,T''_0\) are linearly independent. If the population covariance operator \(G_D\) had rank at most two, its orthogonal complement would annihilate \(T_d\) almost everywhere and, by continuity and full donor support, at every \(d\). Differentiating would put all three tensors in the same two-dimensional subspace, a contradiction.

To turn tensor error into likelihood error, write \(h,k\) for the conditional Gaussian-relative densities of the teacher and static model, and choose a common finite pointwise upper bound \(M\) on both. For Poisson factors with amplitude at most \(\rho_{\max}<1\), one can take \(M=(1+\rho_{\max})/(1-\rho_{\max})\). The second derivative of \(s\log s\) is at least \(1/M\) on \((0,M]\). Integrating its Bregman inequality against the Gaussian measure \(\varphi\) and using the normalization of \(h,k\) gives

\[
D_{\mathrm{KL}}(p_d\|q_d)\ge \frac{\|h-k\|_{L^2(\varphi)}^2}{2M}
\ge \frac{\|T_d-T_{q_d}\|_F^2}{48M}.
\]

The last step is the degree-four Gaussian Hermite projection. Contracting the order-four Hermite tensor with a unit Frobenius test tensor has Gaussian variance \(4!=24\), since the Gaussian moment generating function factors over orthogonal coordinates. Take the test tensor in the direction of \(T_d-T_{q_d}\) and apply Cauchy–Schwarz. Averaging over donors proves

\[
\mathbb E_D[D_{\mathrm{KL}}(p_d\|q_d)]\ge
\frac{\sum_{j>2}\lambda_j(G_D)}{48M}>0.
\]

This bound covers arbitrary shared orientations and bounded donor-conditioned readouts of one order-(2,2) density factor. More generally, suppose the model retains the independent Gaussian plane radii and has angular density depending on the two angles only through the same fixed character \(e^{2i(\theta_1+\theta_2)}\), possibly with an arbitrary normalized radius-dependent circle law. Only the first mode of this character can enter a fourth directional moment. Thus its Hermite tensor still lies in the same fixed two-dimensional span. This includes any stack of radius-preserving lifts of this one character in the same chart when its readouts use only the retained radii and donor. If a global relative density cap \(M\) is available, the same KL bound holds. Interleaving other harmonics, moving radii or changing charts can leave this class.

## Controlled CPU experiment

Every fitted arm uses the same 338-parameter center MLP on the raw donor. The oracle-frame arm receives the actual moving frame but fits its own center. The static arm learns six constant Givens angles. The adaptive arm learns the same six base angles and 12 coefficients mapping \(\tanh D,\tanh(2D)\) to all six angle offsets. It receives neither the true angles nor the direction indices of the teacher's active tilt. Select the static and adaptive frame fits from three and two optimization restarts, respectively, by independent validation likelihood. The oracle-frame fit has one restart. The optimizer sees 16,384 training states, selection uses 4,096 states, and final likelihood uses 16,384 separately drawn held states per seed.

Both fitting and scoring are normalized change-of-variables likelihood calculations. The frame parameterization is matched in kind and the center networks are matched exactly. The static frame fit has six trainable geometry parameters and the adaptive fit has 18. This comparison tests the conditional chart family on a known-form teacher and leaves discovery of the harmonic, dimension, or parameterization open.

Across three seeds, validation-selected static fits gave held excess NLLs of 0.24852–0.26350 nats, with per-seed sampling SEs of 0.00565–0.00574. The adaptive six-Givens fits gave 0.001134–0.003161 nats, with SEs of 0.000348–0.000594. The known-frame fits gave 0.000148–0.001426 nats with SEs of 0.000178–0.000410. The trained adaptive frames agree with the unordered true planes to 0.27–2.18 degrees over seven prespecified donor values. Each selected static fit favored one side of the donor distribution and missed planes at the opposite end by up to 89.46 degrees. One of the six adaptive starts found a poor solution and is retained in the archive. Thus validation can select a successful trial in this experiment without guaranteeing all optimizations recover it.

The population tensor quadrature estimates uncaptured static tail energy of 0.425730 and the general bounded static KL lower bound of 0.00104054 nats, with 80-to-144-node disagreement of \(1.43\times10^{-6}\) nats. The proof establishes strict positivity independently of rounding or quadrature. This bound is weaker than the observed fitted static gap and does not imply the empirical optimization reaches the best static model.

The FP64 teacher audit uses 38 ambient forward or inverse maps, including zero and tiny companions and an inactive tail, with maximum autodiff log-determinant disagreement \(1.56\times10^{-15}\), inverse Jacobian product defect \(3.68\times10^{-15}\), and independent density discrepancy \(1.43\times10^{-15}\). In all fitted arms the held density agrees with the explicit inverse log-determinant within \(2.67\times10^{-15}\); state reconstruction and log-determinant closure err by at most \(4.89\times10^{-15}\) and \(7.11\times10^{-15}\), respectively.

[Teacher evaluator](../../src/evaluators/moving_companion_planes.py) · [CPU runner](../../experiments/moving_companion_planes_checks.py) · [CPU archive](../../experiments/results/moving_companion_planes_checks.json)
