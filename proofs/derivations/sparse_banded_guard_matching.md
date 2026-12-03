# Training-only guard matching for sparse banded image flows

## Frozen calibration

For each depth and band count, form the existing two-row pair matrices after the common lattice permutation, pair shift and square-root band rescaling. Write the three polar coordinates as `a=log‖x₁‖`, `b=log‖x₂‖`, and `c=atanh(corr(x₁,x₂))`. The unmodified outer box determines regular support. Retain the same outer box in every comparison. Treat the two row-norm coordinates symmetrically and let the correlation threshold vary independently.

On a calibration sample, choose the smallest original occupancy for each of the pooled radial and correlation coordinates among the one-, two- and four-band alternatives. Cap the target by what every alternative can attain inside an outer-minus-margin movement box. For each alternative, take the empirical quantile of `|a|,|b|` pooled over regular bands and of `|c|` separately. Divide the desired unconditional occupancy by the regular-band fraction when selecting the conditional quantiles. The fit enforces a positive inner threshold and a gap of at least `0.15` between inner and outer thresholds. Record the achieved occupancies when clipping or tied values prevent exact empirical matching.

With these thresholds, write `γ` for the resulting guard and `m_b` for its calibration mean at band count `b`. Multiply the guard by the frozen scalar `γ̃=(min_b m_b/m_b)γ`. This exactly matches calibration mean guard and leaves both zero-guard support and movement intervals fixed. It is an attenuation, since every selected multiplier is at most one. Freeze the same thresholds and gain in both directions. This is a whole-signature calibration. The gain multiplies both the descriptor and the spline gate. Gains and thresholds are architecture settings that must accompany saved weights.

## Inverse, spectral safety and remote-rank consequences

The base proof preserves `γ` because each coordinate moves inside its own interval on which its one-dimensional cutoff is constant, or stays fixed outside the interval. Therefore a fixed gain also preserves `γ̃`. The same recovered polar frame and scaled guard recompute the full attention signature and the bounded spline tables. The monotone quadratic inverses and triangular determinant argument remain valid. Attenuation cannot enlarge the spline slope deviation. The cutoff derivative in each coordinate is bounded by `3/(2m)` for a transition width at least `m`, using the maximum derivative of the cubic smoothstep on `[0,1]`.

The guard cut retains the original spectral margin. On regular support write the row Gram as `diag(eᵃ,eᵇ) R diag(eᵃ,eᵇ)`, where the two-by-two correlation matrix `R` has eigenvalues `1±tanh(c)`. For `|a|,|b|<L` and `|c|<C`,

```text
σ_min ≥ e^(−L) sqrt(1−tanh C)
σ_max ≤ e^L sqrt(1+tanh C)
σ_min / σ_max ≥ e^(−2L−C).
```

Changing the inner intervals leaves this outer-box claim and zero-guard neighborhood intact. It can change which spectra are represented among the active coordinates. A matched scalar mean of the guard places no constraint on the joint singular-value distribution or the distribution of taper derivatives.

At receiver pair `i`, let `r_i` be the count of active chart coordinates. At donor pair `j`, add `2d_b−3` for each positive-guard band of feature width `d_b`, plus one when that band's guard is on a differentiable transition. This gives a bound `s_j` on signature rank. A distant Jacobian block has rank at most `min(r_i,s_j,Hw)` for `H` heads of width `w`. Positive frozen attenuation leaves that structural donor contribution at a fixed point unchanged when intervals are held fixed. Changing intervals can change the transition contribution and the number of active receiver coordinates. Mean guard and average per-coordinate activity therefore need not fix the remote rank distribution.

There is a separate movement effect. For a fixed spline table the normalized forward displacement is proportional to the gate at a fixed normalized input. Changing an inner interval changes both the normalized coordinate position and the width by which it is mapped back. The two-by-two polar-root difference and the Cartesian displacement depend on the complete local Gram matrix. Equal mean guard and equal marginal occupancy do not establish equal displacement, even with exactly identical normalized scalar tables.

## Fashion-MNIST training-only diagnostic

Use the already cached, checksum-verified official training archive. Reproduce the historical 60,000-element split permutation, omit its 6,000 development indices, and select two disjoint 512-image slices inside the training portion. No official test images are accessed. Historical `position_band2` checkpoint 227 was fixed as the common reference. Its feature and pair maps produce the same pre-pair inputs for all prospective band allocations. The historical image runner uses the forward map for its data-to-base likelihood, so depths are reported in that convention. The reference checkpoint was the final fixed-update fit, and the normalization is its stored training normalization. No image likelihood is fitted or evaluated here.

At depths 1 and 3, with zero-based indexing, the cross-band mean-guard range on the disjoint diagnostic slice shrank from `0.1560` to `0.0026` and from `0.0754` to `0.00085`; the correlation occupancy ranges fell from `0.1668` to `0.0017` and from `0.1456` to `0.0046`. At depth 3 the one-, two- and four-band distributions still have raw fifth-percentile singular-value ratios `0.324,0.258,0.151`. After matching, the corresponding fifth percentiles among fully active bands are `0.503,0.417,0.291`. The fixed outer bound permits those narrower bands but does not homogenize their conditioning.

At the same depth, a common nonzero normalized scalar table with zero contextual readout originally produced relative Cartesian displacement `0.00971,0.00925,0.00869` for one, two and four bands. After matching, the order reverses with values `0.00519,0.00653,0.00869`. This demonstrates a residual movement confound despite matching guard and occupancy. The estimated mean structural remote rank bounds after matching were `2.35,4.70,9.42`. Three fixed, randomly activated width-ten readout probes on the same training inputs gave relative numerical rank `3,2,2` for one band, `5,4,3` for two bands and `11,8,7` for four bands. These are local Jacobians under controlled parameters rather than effective rank measurements from newly trained models.

The profile transfers imperfectly across activation regimes. Applying the same late-depth settings to normalized input windows at an identity initialization gives mean guards `0.507,0.450,0.411`, a spread of `0.0966`. The unmodified initialization spread is `0.2325`. The improvement does not reproduce the `0.00085` spread on the frozen trained path.

The audit checks both inverse directions with train-only states, agrees with the independent guard calculations, and compares two 64-dimensional ambient FP64 Jacobian determinants against the layer formula within `2.61×10⁻¹⁵`. It also installs the profile on all five four-block sparse schedules and checks that each remains at 15,144 parameters. Whole-stack state and log-determinant closure errors are below `9.33×10⁻¹⁵` and `2.31×10⁻¹⁴`. The narrower-band rank advantage survives this specific control, but changes in future trained activations can move the guard distributions again. Treat guard matching as its own prespecified experimental factor and report actual guard occupancy, displacement and ranks on trained paths before interpreting any likelihood difference.

Run `python -m experiments.sparse_banded_guard_matching` in the repository's `python311` environment with the cached training file and historical checkpoint. The optional installer `apply_schedule_guard(model, evidence)` uses the JSON profile and must be applied before constructing an optimizer. [Runner and installer](../../experiments/sparse_banded_guard_matching.py) · [Results and profiles](../../experiments/results/sparse_banded_guard_matching.json) · [Base determinant and rank proof](banded_pair_polar_transport.md)
