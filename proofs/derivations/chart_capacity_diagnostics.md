# Capacity of the fitted triangular image chart

The [dense-context image study](../../research/signed_carrier_image_results.md) gives the triangular chart ordinary dense attention yet leaves a development gap of about 0.11 bits per dimension to dense coupling at ten optimizer seconds. The following comparisons use frozen checkpoints and two disjoint 768-image subsets of the checksum-verified Fashion-MNIST training portion. Neither development nor official-test examples are used. The orchestration, optimizer, budgets and previous evidence are unchanged.

## Exact pointwise reachability bound

At a regular band, use the fixed triangular frame \(u,v\) from a source pair of rows. A chart output has the form

\[
 Y_1=e^{a'}u,\qquad
 Y_2=e^{b'}\{\tanh(c')u+\operatorname{sech}(c')v\}.
\]

Each active scalar stays in its own movement interval. Each inactive scalar, each band of zero guard and the unpaired token remain fixed. Let a scalar’s normalized input phase be \(p=K(1+t/\ell)/2\) in its \(K\)-bin interval \([-\ell,\ell]\). With \(H_j(p)\) the integral of the \(j\)-th unit triangular knot basis from 0 to \(p\), a scalar table at fixed guard \(\gamma\) gives the displacement

\[
 g(t)-t=\frac{\gamma\,\delta\,\ell}{K}
 \sum_{j=1}^{K-1}\left(H_j(p)-\frac1{K-1}\sum_{h=1}^{K-1}H_h(p)\right)\tanh L_j .
\]

Here \(\delta\) is the existing maximum slope deviation and \(L_j\) are the supplied table logits. The centered deviations in the [scalar evaluator](grouped_quadratic_fibre.md) give this expression by direct integration. At one fixed input, the closure of the attainable displacement interval with freely chosen table logits is therefore

\[
 [-a_{\mathrm{free}},a_{\mathrm{free}}],
 \qquad
 a_{\mathrm{free}}=\frac{\gamma\,\delta\,\ell}{K}
 \sum_j|H_j(p)-\overline H(p)|.
\]

The endpoints are suprema, reached as the relevant logit magnitudes diverge. Every interior value can be attained with finite logits, because the expression is linear in independent \(\tanh L_j\in(-1,1)\). This is an upper envelope for a trained controller with shared weights and bounded projections. The relevant half-width is zero in an inactive coordinate. Four nested relaxed pointwise output sets are available for comparison. Project both rows onto the unrestricted source row span first. Add the oriented triangular frame, then activity intervals, then the actual slope-induced free-table intervals.

Each projection has a closed-form squared error. The first-row target residual is minimized by clamping its dot product with \(u\) into the allowed positive radial interval. For the second row, the feasible unit direction is an arc in the \(u,v\) plane. Maximize its inner product with the target by testing both endpoints and the aligned direction if it belongs to the arc. Clamp this maximum to the radial interval to obtain the best radius. To see optimality, for any allowed positive radius, squared error is decreasing in the directional inner product. The Euclidean objective separates over rows, bands and pairs. Mapping scaled lattice coordinates back to physical states multiplies both residual and target-displacement energies by the same scalar. Thus this oracle gives a pointwise lower bound on squared imitation error even if every input is allowed a different set of logits, attention is unrestricted and optimization is exact. It says nothing about whether one must imitate a coupling model to learn its density.

## Final-stage density obstruction

Use the frozen trained upstream path, and let \(P\) be its distribution immediately before the final triangular mixer. Let \(Q\) be the Gaussian reference on that mixer's output. Denote by \(I\) its invariant data including all regular triangular frames, the mask of active coordinates, exact inactive coordinates, the fixed raw values of zero-guard bands and the unpaired token. Guard values are determined by these quantities, since the cutoffs are constant in every active interval. The mixer preserves \(I\). Its tables are fixed once \(I\) is given, and the active Gram coordinates change by separate strictly increasing scalar bijections.

Under \(Q\), the two Gaussian row norms in a band are independent chi variables. Their directions are independent and uniform. For first row direction \(u\), the second direction decomposes into \(\rho u+\sqrt{1-\rho^2}v\), where \(v\) is uniform on the sphere orthogonal to \(u\) and independent of \(\rho\). The distribution of \(\rho\) is independent of \(u\), by rotation invariance. Consequently \(a,b,c\) are mutually independent and independent of the frame. Under \(Q\) conditioned on \(I\), the remaining active coordinates have a product law with each scalar truncated to its own allowed interval. Conditioning on the full \(I\) restricts each active scalar only to that interval. Bands with no active coordinate give no conditional factor. This is an almost-everywhere statement on regular support, with fixed raw states in the zero-guard region.

Conditional total correlation of the active coordinates is invariant under the separate bijections. On each \(I\)-fibre, KL to a product reference decomposes into this total correlation and a sum of marginal KL divergences. The chain rule yields

\[
 D(F_\#P\|Q)\ \ge\
 D(I_\#P\|I_\#Q)
 +\mathbb E_{I_\#P}\operatorname{TC}_P((a,b,c)_{\rm active}\mid I)
\]

for every controller on the fixed chart and frozen upstream path. In particular raising attention rank or changing the table network alone cannot remove either term. A different jointly trained upstream map or a later frame-changing map can change this obstruction. This theorem does not attribute the entire observed gap to the chart, and the audit does not estimate the conditional total correlation.

The numerical witness uses a simpler exactly invariant fingerprint. Retain the signs of first-row components and a low, inner or high indicator for each log norm and Fisher correlation. The Gaussian reference of all these chosen discrete variables is a product. Normal signs are independent of norms, the diagonal row lengths are independent and the relative angle is independent of the first frame direction. The norm bin masses come from chi CDFs with the chart’s band rescaling. The relative cosine satisfies \((1+\rho)/2\sim\operatorname{Beta}((d_b-1)/2,(d_b-1)/2)\). Fit a product categorical model with 32 reference-distributed pseudo-observations on the calibration images. Its test statistic is the log density ratio to the Gaussian fingerprint law, with partition function one under that law. Its population expectation is a lower bound on the fingerprint KL by the KL variational inequality. The held mean is an estimate of that expectation, with its conditional sampling standard error in the archive.

## What survives on archived checkpoints

The independent [runner](../../experiments/chart_capacity_diagnostics.py) compares the dense-context triangular checkpoint and dense coupling checkpoint for each of the three wall-time seeds. It traces inputs, outputs, and exact reported log determinants through each frozen model. It also measures the norm of the projection of the suffix state-score covector onto the available Cartesian state directions. At fixed triangular frame, those orthonormal directions are first-row radial, second-row radial, and second-row angular, with inactive directions suppressed. For coupling the available subspace is the transformed feature half. The suffix covector is the gradient of Gaussian latent score plus downstream log determinants with respect to the current module's output. This diagnostic omits the current module’s direct logdet gradient and does not compare optimizer parameterizations.

Across seeds the triangular relative RMS movement by depth was 2.01, 1.65, 4.58 and 9.57 percent, against 20.62, 34.39, 48.21 and 35.48 percent for coupling. The triangular ambient activity fractions were 4.46, 13.54, 12.27 and 8.14 percent. Yet positive guard occupancy was 94.7 to effectively 100 percent except at the four-band layer, where it was still 82.6 percent. Merely counting positive guards overstates the available state movement.

On coupling’s own pre-mixer states, the fractions of coupling displacement energy left by the fixed triangular frame alone were 78.7, 20.7, 28.3 and 78.7 percent. Activity intervals and tails raised the floors to 95.8, 79.0, 63.5 and 89.3 percent. Exact free-spline amplitude limits raised them further to 97.4, 96.7, 92.6 and 93.5 percent. Applying those same frozen coupling mixers to triangular pre-mixer states still left 97.0, 97.0, 94.1 and 92.6 percent after the final oracle constraint. The early and late one-band charts lose much of this target already due to orientation. The middle charts show additional major losses from activity intervals and pointwise slope budget. The tail and amplitude restrictions should therefore be isolated separately from frame changes in matched tests. The cross-model projection concerns the given fixed stage input and target, with no equivalence claim between those two learned feature representations.

The available fractions of suffix state-gradient energy averaged 2.13, 13.91, 22.52 and 69.38 percent for the chart, versus 49.85, 40.11, 49.92 and 50.19 percent for coupling. At the final triangular mixer Gaussian state-energy gradient is radial, and the chart accommodates a substantial fraction even with few active directions. The correlation direction has zero state-score projection there and still affects the mixer’s log determinant. The exact final-mixer gain relative to bypass is 0.0335 bits per dimension for the chart and 0.1265 for coupling on their respective fixed upstream paths. Earlier reported local Gaussian-score increments are diagnostics, since later maps can change these increments. The final incremental contrast is likewise conditional on separately fitted upstream paths and does not decompose the full-model gap.

The final triangular mixer preserved every held fingerprint entry. Its three joint held witnesses were 0.01166, 0.01215 and 0.01300 bits per dimension. For dense coupling the same geometric fingerprint is not invariant. Its three before-mixer witnesses were 0.01951, 0.01974 and 0.02807, and after the mixer they were 0.01033, 0.01374 and 0.01259. Coupling changes these particular invariants and improves its witness in all seeds. The post-mixer witness magnitudes overlap the triangular values and so cannot establish that this restricted fingerprint explains the full likelihood gap. [Raw audit](../../experiments/results/chart_capacity_diagnostics.json)

## Controller-independent final Gaussian score ceiling

The pointwise free-table relaxation also bounds actual final-stage likelihood, without using a coupling target. For a fixed active coordinate, both its displacement \(d\) and its change in slope \(s\) are linear functions of the free response vector \(v=(\tanh L_j)_j\in[-1,1]^{K-1}\). The slope dependence is obtained from the unintegrated centered knot hats. At fixed chart rescale \(f\) and band width \(d_b\), the Gaussian log-score increment for either log norm \(t\) is

\[
 d_b d-\frac{e^{2(t+d)}-e^{2t}}{2f^2}+\log(1+s).
\]

For the Fisher correlation coordinate \(t\) it is

\[
 -(d_b-1)\big[\log\cosh(t+d)-\log\cosh t\big]+\log(1+s).
\]

The expressions include the complete chart log determinant and separate into three coordinates on each pair band. They are concave in \(v\). In fact the radial Gaussian term is a negative exponential, the correlation term is a negative log-cosh, and the last term is log of a positive affine response. Even without solving the free-table problem exactly, any feasible iterate \(v_0\) gives a lower value \(L(v_0)\) for its optimum and a tangent upper value

\[
 L(v_0)+\|\nabla L(v_0)\|_1-\nabla L(v_0)\cdot v_0 .
\]

The upper value follows from concavity and maximization of a linear form over the box. Optimizing each coordinate independently gives substantially more freedom than a single shared learned controller, making the sum an upper bound on the final Gaussian likelihood improvement on the fixed inputs. The expression is an exact-real certificate; its evaluation here uses FP64 arithmetic.

On the three frozen triangular paths, the observed final-stage gains were 0.03250–0.03419 bits per dimension. Approximate free-table solutions were within \(3.54\times10^{-6}\) bits per dimension of their mean upper bounds. Those upper bounds were 0.07998–0.08218, so even this oracle can add at most 0.04748–0.04799 bits per dimension on the evaluated states. Setting active gates to one and raising the spline deviation budget from 0.8 to 0.98, while retaining the same frame and activity intervals, raises the upper bounds to 0.09401–0.09647. This leaves a substantial residual to the roughly 0.11-bit full-checkpoint gap on this cohort, even under the relaxed final-stage model on the fixed upstream path. The oracle does not bound simultaneous reoptimization of earlier layers. Swapping the separately trained dense final mixer into the triangular pre-mixer states instead worsens the score by 0.09454–0.19530 bits per dimension. The coupling gains on its own states therefore should not be treated as an interchangeable layer comparison. [Final likelihood runner](../../experiments/chart_capacity_diagnostics_likelihood.py) · [Raw bounds](../../experiments/results/chart_capacity_diagnostics_likelihood.json)

## An angular teacher with identical Gram laws

Take product Gaussian inputs on two full pairs. Let \(D\) be a coordinate in the first row of the donor pair. In the receiver first row identify two coordinates as \(z=r e^{i\theta}\). With positive \(\rho<1,\beta,\tau\), define \(a=\rho\,\tanh(\beta D)r/\sqrt{\tau^2+r^2}\). Rotate the first two feature coordinates of both receiver rows by \(\Delta_a(\theta)=-2\arg(1+a e^{i\theta})\). This is a joint orthogonal action on the two receiver rows and preserves their complete \(2\times2\) Gram matrix at every point. It also preserves \(D\) and \(r\). The first-row phase follows the circle Möbius map \(z/r\mapsto(z/r+a)/(1+a z/r)\). The inverse applies the corresponding shift with \(-a\) to both receiver rows. The offset \(a e^{i\theta}=\rho\,\tanh(\beta D)z/\sqrt{\tau^2+|z|^2}\) gives a smooth Cartesian expression at \(r=0\).

At fixed \(D,r\) the first-row phase transformation has positive derivative \((1-a^2)/|1+a e^{i\theta}|^2\). The dependent rotation of the second row has determinant one at fixed first row. The full determinant is therefore the Möbius angular derivative, with its continuous extension at the zero plane. Conditional on \(D,r\), the receiver first-component sign aligns with the donor sign with probability \(\tfrac12+\tfrac2\pi\arctan|a|\), by integrating the Poisson kernel over a semicircle. The two sign marginals are each balanced, but the joint alignment probability obeys

\[
 p_*=\frac12+\frac2\pi\mathbb E[\arctan|a|]>\frac12 .
\]

Both signs are invariant for a triangular chart on the same pair arrangement, regardless of controller, guard or slope budget. The [angular teacher](../../experiments/chart_capacity_diagnostics_teacher.py) therefore gives an exact population KL floor \(\log 2-h(p_*)\) for any such Gaussian-base chart, with \(h\) the binary entropy in nats. The Gram distributions alone cannot detect this mismatch.

At \((\rho,\beta,\tau)=(0.55,1.5,0.7)\) quadrature gives \(p_*=0.6794231\) and a floor of approximately 0.06584 nats per sample. On 32,768 independent draws, empirical alignment was 0.6784668 and the receiver sign-positive frequency was 0.5026245. FP64 tests verify Gram preservation within \(7.11\times10^{-15}\), determinant discrepancies within \(2.36\times10^{-16}\), and inverse Jacobian closure at regular and zero-plane inputs. The reachability oracle also gives at most \(3.15\times10^{-12}\) summed squared residual when asked to reproduce its own checkpoint's exact mixer outputs on eight invented inputs. These controls distinguish the isolated angular obstruction from empirical image likelihood. [Teacher and oracle checks](../../experiments/results/chart_capacity_diagnostics_teacher.json)

A matched follow-up can alternate this teacher and a direct scalar-transport teacher on the same Gaussian base and same frozen conditioning input. Keep the controller, data, pairing, number of fitted scalar parameters and train budget fixed. Compare the original chart, a guard/slope relaxation that keeps the frame, and one recovered angular degree of freedom with matched amplitude. The sign likelihood floor applies only to the frame-preserving controls on the angular teacher. This would test whether restoring a frame degree repairs a known obstruction before paying for another image fit.
