# Exact circular hybrid and the remaining temporal gap

The original recoverable mean–detail flow can learn useful signed angle changes, but a fixed-matching stack with uniform conditional base detail angles is trapped in a single Poisson kernel. The circular hybrid composes that original angular action with a guarded second-harmonic lift. Mean and detail-energy quotients remain angle-independent, and both pair endpoints move. Inverse computation reverses the angular lifts and the analytic radial change. The radial variant also changes detail radius through opposed signed component-energy warps. [Original conditional limit](../proofs/derivations/coherent_phase_anisotropy.md) · [Hybrid algorithms and exact determinant](../proofs/derivations/coherent_phase_hybrid.md)

The circular layer has a conditional density equal to a mixture of two Poisson kernels with centers \(M_c(\sqrt b)\) and \(M_c(-\sqrt b)\), where \(b\) and \(c\) are the effective even and first-order centers. The resulting gap is

\[
m_2-m_1^2=\frac{(1-|c|^2)^2b}{(1-\bar c^2 b)^2}.
\]

With \(c=0\) the odd moments vanish. Varying \(c\) near zero still controls both real first-moment components. With the quotient marginal of the elliptical Gaussian witness held fixed, the circular hybrid lowers the conditional angular KL from 0.21007 to 0.13463 nats per detail. The independent audit finds FP64 Cartesian inverse error below \(6.7\times10^{-16}\), full logdet disagreement below \(1.4\times10^{-15}\), and parameter derivative discrepancy below \(9.1\times10^{-11}\) on its fixtures. [Independent numerical audit](../experiments/results/coherent_phase_hybrid_checks.json)

## What survives composition

Two natural damping factors in the planar layers have squares whose ratio is \(r^2/(1+r^2)\). Their Lie brackets generate an algebra that separates radius throughout any compact annulus away from zero. Shared constant biases suffice to approximate every smooth orientation-preserving, radius-preserving map of that annulus in \(C^s\) at each finite derivative order. First-order-only stacks preserve circular cross-ratios. Even-only stacks commute with the antipodal flip. The closure uses unbounded depth and controls a single detail plane, or copies of the same transport on several planes. The result gives no approximation rate or arbitrary simultaneous coupling between receivers. [Annular closure and prior art](../proofs/derivations/harmonic_annulus_closure.md)

## Development diagnosis of the temporal gap

Freeze the archived 600-update raw phase-wide and raw temporal checkpoints and compare normalized conditional slices around 48 development windows from 12 trials. The bivariate temporal model improves detail-angle NLL by **0.11732 [0.02311, 0.21429] nats per modeled angle** when the pair mean, detail radius and other 14 tokens are fixed. The pair-energy and detail-energy-share intervals span zero. All refined normalizers agree within the registered 0.005 log-unit numerical tolerance.

Randomly permuting intact adjacent pairs within a window raises the phase and temporal score by **0.79785** and **0.91688** nats per vector. The paired difference in penalties is −0.11903 [−0.17273, −0.06355]. Reordering the batch of independent windows leaves their individual scores identical. These are exploratory conditional and perturbation comparisons. The slices do not decompose the whole-window likelihood, and pair permutations alter the features seen by both correction and frozen base. [Diagnostic code](../experiments/zebrafish_temporal_shape_diagnostic.py) · [Refined results](../experiments/results/zebrafish_temporal_shape_diagnostic_refined.json)

## Development fits of the hybrid

Twelve initial fits cover two mechanisms and two readout designs using the same six-cell 600-update comparison. The tied circular arm has 2,176 parameters and a loss increase of 0.00175 nats per vector against the earlier 2,176-parameter phase model. Independent circular has 2,280 parameters and improves by **0.02192 [0.02060, 0.02322]**. Its mean still trails raw temporal by 0.05463. [Initial screen](../experiments/results/stage_e_zebrafish_hybrid_v1/summary.json)

A separate nine-fit screen compares exactly 2,176 parameters for the circular and radial independent hybrids against the 2,176-parameter phase and a 2,272-parameter phase headroom control. Circular improves over equal-size phase by **0.02188 [0.02067, 0.02308]** nats per vector with favorable differences in all six cells. It improves over the larger phase model by 0.02200 [0.02075, 0.02324] and over radial by 0.01575 [0.01499, 0.01649]. Raw temporal still leads by **0.05467 [0.03763, 0.07173]**. The first screen's additional parameters therefore explain little of its circular advantage. Removing the second-harmonic action at fixed weights and unchanged six readouts increases loss by **0.02204 [0.02034, 0.02374]**. Independent loss replay agrees within \(2.66\times10^{-15}\) nats per vector. All revised candidate comparisons use development data. [Exact-capacity controls and bypass](../experiments/results/stage_e_zebrafish_hybrid_capacity_v1/summary.json)

The portable supplement includes the 21 fitted corrections and both screen configurations. Each weight digest matches its ledger and each checkpoint loaded in CPU weights-only mode. The shared whiteners, priors and original control fits are in the primary supplement. [Hybrid numerical supplement](../experiments/results/stage_e_zebrafish_hybrid_capacity_v1/portable_hybrid_development_fits.zip) · [Primary numerical supplement](../experiments/results/stage_e_zebrafish_motion_v1/portable_fits.zip)

A subsequent frozen external comparison confirms the independent circular arm's advantage on 12 additional trials. It also tests directional context while retaining the original calibration and learned weights. [External transfer](ordered_coherent_transfer_results.md)
