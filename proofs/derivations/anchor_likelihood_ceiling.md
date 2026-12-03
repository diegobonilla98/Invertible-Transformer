# Final Gaussian likelihood ceiling for fitted anchor charts

The [triangular chart audit](chart_capacity_diagnostics.md) bounded the maximum likelihood gain of its last mixer on a frozen upstream path. The newer anchor charts expand the moving coordinates of the companion rows. The Gaussian energy in those coordinates is quadratic, which permits the same bound and an exact fixed-state comparison of available axes and scalar slope budget.

## Gaussian score in the anchor coordinates

Fix one Gaussian-base last-chart input, its gates, and its orthogonal frame. The pair transform first applies an orthogonal Haar matrix across token rows. The four-row transform uses an orthogonal four-row token basis. In each band \(A\) is the anchor row, \(d_b\) is the band dimension, and \(a=\log(\|A\|/\sqrt{d_b})\). Let \(v_j\) be any signed coordinate of an orthogonally aligned companion row. Orthogonality ensures that the squared state norm is the sum of the squared anchor norm and squares of the companion coordinates. Let \(f\) be the outer chart input rescale. The physical Gaussian contribution of a radial change \(\Delta a\) is \(-d_b e^{2a}\operatorname{expm1}(2\Delta a)/(2f^2)\); its polar volume contribution is \(d_b\Delta a\). A companion coordinate change \(\Delta v_j\) has Gaussian contribution \(-(v_j\Delta v_j+\Delta v_j^2/2)/f^2\) and no polar volume term. The anchor frame can depend on the input direction while these equalities hold, since the current direction is fixed by the chart and the aligned basis is orthogonal.

Let \(w=(\tanh L_i)_i\) denote the independent response entries of one scalar table. For each fixed input scalar and gate, the scalar displacement \(\Delta\) and slope change \(s=g'(t)-1\) are linear in \(w\). The coefficients are respectively the integrated and unintegrated centered knot hats, multiplied by the declared taper and slope constants. The final Gaussian score gains for the radial and companion coordinates are

\[
 L_a(w)=d_b\Delta a-\frac{d_b e^{2a}\operatorname{expm1}(2\Delta a)}{2f^2}+\log(1+s),
 \qquad
 L_{v_j}(w)=-\frac{v_j\Delta v_j+\Delta v_j^2/2}{f^2}+\log(1+s).
\]

Both functions are concave on the closed response box \([-1,1]^{K-1}\), since the slopes are uniformly positive on that box, the radial energy uses a negative exponential, and the companion energy is negative quadratic. Outer faces of the response box are the closure of finite-logit responses. The maximum over this closure is a valid upper bound on the trained architecture, which shares controller weights and has bounded readout projections. For any feasible \(w_0\),

\[
 L(w_0)\ \le\ \max_w L(w)\ \le\
 L(w_0)+\|\nabla L(w_0)\|_1-\langle\nabla L(w_0),w_0\rangle .
\]

The upper value follows from the supporting hyperplane inequality for a differentiable concave function and maximization of a linear form over the box. Evaluate all scalars independently and sum the resulting lower and upper values. Each inactive scalar and each unpaired token contributes zero. The tangent bound is exact in real arithmetic. The archived evaluation uses FP64 arithmetic and does not use interval rounding.

The lower ends certify the more flexible per-input table problem, with no assertion that one shared controller can attain those lower values on every example. In the fixed-path ablation the natural masks keep the anchor radius and the first two of four companion axes per row in the pair chart, or the first three of four axes per row in the group chart. The companion score is additive in the fixed orthogonal basis. Removing an axis on that same input simply removes its score, so no refitted feature shell or change of gate is necessary for the comparison. The archived masked fits have other independently trained upstream states.

Three scalar relaxations provide distinct information. Increasing the slope deviation to 0.98 at fixed gates measures additional response available within the same scalar family. Setting the gates of currently active coordinates to one further removes their taper without restoring inactive coordinates. Both are pointwise relaxations, with no need for the altered unit gates to form a smooth global model. As a diagnostic bound decouple displacement and slope: optimize state-plus-polar-volume using either the actual free-table displacement interval or the entire active movement interval, then add the independently maximal \(\log(1+s)\). The scalar optima of the state-plus-polar-volume part lie at \(a'=\log f\) for the radial coordinate and \(v_j'=0\) for a companion coordinate, clipped to their respective intervals. The decoupled model is a pointwise upper bound and generally cannot be achieved by one normalized flow.

## Archived checkpoint audit

The [runner](../../experiments/anchor_likelihood_ceiling.py) uses the seeded, disjoint-held diagnostic panel of 768 images from the existing Fashion-MNIST training portion and the existing dequantization draw, with the three pair anchor and three group checkpoints trained for ten seconds. It computes the direct and the relaxed score bounds on exactly the same pre-final-mixer inputs for each checkpoint. Frozen dense coupling is scored on its own complete path from the same raw preprocessed images, as a reference for the held gap. No development or official test examples enter the audit.

The analytic decomposition agreed with the native final-mixer scores within \(2.49\times10^{-14}\) nats, and the explicit table-response derivative agreed with autodiff within \(5.56\times10^{-17}\). At the fitted slope budget, the largest mean numerical certificate interval width was \(1.33\times10^{-5}\) bits per dimension.

- **Pair anchor.** The fitted final mixer gained 0.01876 bits per dimension on average. The full free-table interval for the mean score was 0.498948–0.498961, and the fixed-path two-companion-axis mask reduced the upper bound to 0.306008. In the actual fitted tables the extra axes contributed 0.00648. Increasing the slope deviation to 0.98 at the same gates moved the free-table ceiling to 0.582441, and setting the gates of active coordinates to one moved it to 0.588376. Active axes covered approximately 60 percent of the Cartesian dimensions before masking and 36 percent after the mask.
- **Four-row group anchor.** The fitted final mixer gained 0.01558 bits per dimension. The full free-table interval was 0.5928128–0.5928133, and keeping three of four companion axes per row reduced its upper bound to 0.458199. The learned extra axes accounted for 0.00311. Increasing slope deviation to 0.98 at the same gates gave a ceiling of 0.694005, rising to 0.699536 with unit active gates. Active axes covered approximately 78.5 percent of the Cartesian dimensions before masking and 60.3 percent after masking.

The axis additions widen this particular pointwise ceiling more than increasing the slope budget from 0.8 to 0.98. Gate attenuation is the smallest of these three effects on the measured frozen last-stage inputs. Decoupling slope from the actual displacement envelope increased the ceilings to 0.5300 and 0.6229 for pair and group, respectively. Then allowing displacement across the entire active interval raised them to 0.7233 and 0.8741. Both are further pointwise relaxations, so they cannot be interpreted as attainable density improvements.

The held full-model gaps to their archived dense references were 0.1169 and 0.1856 bits per dimension on this training-only panel. Free tables in both masked geometries have pointwise ceilings above those differences, unlike the more restrictive triangular last mixer on its separately fitted upstream path. In the free-table calculation the response at each held state may be chosen using its active scalar value. A recoverable controller has access to the invariant signature. This information discrepancy is substantial even when movement and slope intervals are generous. The large ceiling therefore does not prove that the fixed chart can close its likelihood gap with a better learned controller, and the modest actual effect of the additional coordinates does not prove that those coordinates are intrinsically useless. [Raw ceilings, checks, and checkpoint hashes](../../experiments/results/anchor_likelihood_ceiling.json)

## Held check with permissible table selection

The [static table follow-up](../../experiments/anchor_likelihood_ceiling_shared.py) optimizes one constant response vector for every known lattice slot, band, and scalar axis. Its optimization averages the concave score over 384 separate training-calibration images before choosing any table. The realized test-point responses use those same tables, so selection is independent of every held active coordinate. This is a feasible final chart with the original gates and slope budget. The direct position lookup changes the parameterization compared with the checkpoint controller.

The held improvements over the fitted final mixer were 0.00469–0.00562 bits per dimension for pair anchors and 0.00221–0.00334 for four-row anchors. Paired held sampling standard errors were 0.00040–0.00052 bits per dimension. In every seed the constant position tables improved the frozen checkpoint on this panel. These improvements are far smaller than the free-table gaps. This comparison supports a limited recalibration gain and leaves generalization of richer invariant-dependent controllers open. [Raw static-table comparison](../../experiments/results/anchor_likelihood_ceiling_shared.json)

Run the two audit modules in the project environment with `python -m experiments.anchor_likelihood_ceiling` and `python -m experiments.anchor_likelihood_ceiling_shared`. Both preserve existing archives.
