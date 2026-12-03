# Independent adversarial review

## Scope and verdict

Reviewed the current positional seed approximation and density arguments, the balanced Cartesian relative-phase transport, content-sorted routing, and the 15 raw runs in the fixed-graph relative-phase experiment. The conventional proofs of E1, E2, the balanced layer's elementary Jacobian, and equal-law oracle survived the audit at their stated scope. The sorted prototype has a genuine length-dependent conditioning obstruction even for fixed parameter scale. The best controlled density result establishes a strong matched phase-geometry inductive bias. Existing records provide insufficient evidence of generally superior Transformer attention, topology recovery on that fixed-graph experiment, or practical approximation efficiency.

## E1 and E2

The bridge from primitive maps to local smooth flows accounts for derivative convergence and incomplete intermediate fields by working on compact trajectory neighborhoods. The central difference in one selected feature annihilates the other-feature velocity terms because the latter are affine in that translated feature. Independent scalar-coordinate translations and \(\mathfrak{sp}(2N)\) on selected column pairs then suffice for the rank-one linear matrix generation. Isolating one cubic term by an anisotropic dilation and iterating the stated one-variable brackets gives polynomial coordinate generators of every degree. Polarization and \(GL^+\) conjugation give all polynomial vector fields. The dilation isotopy for an arbitrary orientation-preserving global diffeomorphism is a compact-open isotopy and is sufficient for the local result. Its endpoint derivative at the origin is positive-determinant and the parametric inverse is smooth by the inverse function theorem. The inverse convergence argument uses a compact neighborhood in addition to the queried compact, which is essential.

The E2 density proof legitimately upgrades local \(C^1\) convergence to total-variation convergence through mass normalization and the overlap identity. The triangular conditional quantile is just an existence argument for ordered smooth approximants and does not impose autoregressive computation on the layer stack. There is no KL convergence assertion. The E1/E2 result requires arbitrary layer-specific positional centers, ability to select any feature pair, and arbitrarily many layers. It therefore applies to the explicitly defined positional seed family at fixed \(N,D\geq2\). It provides no bound on depth, parameter norms, useful neighborhood sizes, or attainable likelihood at the size of the implemented pilots. Generic compact-open diffeomorphism approximation and generic density approximation already have prior art. A prospective contribution is establishing these guarantees for the specific recoverable rank-two seed plus scalar warp. [E1 and E2 derivations](../proofs/derivations/transport_expressivity.md) · [Coupling-flow universality](https://arxiv.org/abs/2006.11469) · [Control-based approximation](https://doi.org/10.1007/s10883-021-09561-2).

## Balanced lift and routing

The balanced two-ended angular lift really has the same output law as the one-sided teacher. Given all radii, input angles under the iid Gaussian are uniform. The relative coordinate acquires the same wrapped-Cauchy law in both maps. The other phase is uniform conditional on the relative phase, and the extra deterministic phase translation in the balanced lift preserves that conditional law. The matchings and feature roll agree and all complex slots in even-length sequences belong to disjoint pairs. This justifies pointwise density equality and also explains why equal densities do not establish pointwise equality of the paired transformations. When the base phase law is nonuniform, the equal-law argument requires new assumptions. A real-arithmetic inverse and full positive Jacobian follow from preserved radii, the Möbius inverse, and triangularity in the local angular and radial coordinates. Holding a fixed matching, the radius-balanced split blocks the large-partner amplification mechanism in the undamped symmetric action. [Balanced proof and envelopes](../proofs/derivations/edge.md).

The smooth sorted-routing proof withstands scrutiny because the implementation multiplies every pairing-dependent descriptor by its route gate before cross-edge attention, and gates its resulting action again. In a neighborhood of a key tie, colliding clusters retain zero scores for their incident pair actions. Those pairs also contribute invariant zero descriptors, so even their changing partner assignments cannot make another active edge's conditioner discontinuous. The fixed rank positions of unaffected pairs are stable in that neighborhood. This is stronger than gating the outgoing action alone, which fails if another edge attends to a discontinuously changed descriptor. Ties in multiple heads are covered head by head. The sorted path drops an odd-length unmatched slot from the descriptor tensor, while the static routes can include its normalized radius. The path's smoothness is a real-arithmetic claim, and reconstruction quantization can still perturb keys and effective gate strengths.

The derivative bound for the readout in the last paragraph of P3 applies to fixed matching. Its length independence does not transfer to the content-sorted setting with an \(O(1/N)\) cutoff. The following explicit stress family establishes this for the actual sorted oracle, even without any learned conditioner.

Let \(N\geq4\), \(\delta=0.25/N\), \(z=i\), \(w>0\) with normalized squared radius \(s^2/(1+s^2)=1/2+1.5\delta\), and all other tokens equal to the real number \(3\). Use one group of two features, fixed oracle strength \(K=1.65\), sorted balanced mode, and no extra right damping. The selected pair occupies the first two ranks and its gate \(g=\psi_\delta(d_{\rm key})^2=1/4\). The other tokens tie at normalized energy \(0.9\) and their edges remain inactive. On the unit radial derivative of \(z\), \(\partial_r d_{\rm key}=-1/2\) at \(r=1\), so \(\partial_r g=-1/\delta\). Here the complex Möbius offset is \(-i t\) with \(t=K g r s/[(1+r^2)\sqrt{1+s^2}]\). The direct derivative of \(r/(1+r^2)\) vanishes at \(1\), so \(\partial_r t\sim-K/(2\sqrt{2}\delta)\). The argument derivative has magnitude asymptotic to \(K/[2\sqrt{2}\delta(1+K^2/128)]\). The two balanced rates both tend to \(1/2\), their derivatives stay bounded, and both endpoint radii tend to one. The norm of the resulting Cartesian Jacobian-vector product divided by \(N\) thus tends to

\[
\frac{2K}{1+K^2/128}\approx3.231 .
\]

Background coordinates act as identity in a neighborhood for each \(N\), so the condition number is bounded below by the same growth order. The CPU FP64 JVP norms were \(41.20,79.95,209.18,829.58,3311.20\) at \(N=12,24,64,256,1024\), with reconstruction max absolute errors below \(7\times10^{-14}\) for these unperturbed points. The resulting stress diagnosis concerns full derivatives, even though sampled roundtrips can look excellent. The fixed-cutoff alternative has an activation packing limit. Its stated \([0,1]\) bound applies to normalized unit-interval keys; the learned weighted radial score instead has range width at most the \(\ell_1\) norm of the weight row. [Routing proof and implementation](../proofs/derivations/sorted_routing.md) · [Sorted layer](../src/candidates/edge.py).

The JVP witness is reproducible with the repository's configured Python and this entry point.

~~~python
import torch

from src.candidates.edge import RelativePhaseOracle

torch.set_num_threads(2)
for n in (12, 24, 64, 256, 1024):
    cutoff = 0.25 / n
    key = 0.5 + 1.5 * cutoff
    s = (key / (1 - key)) ** 0.5
    x = torch.zeros(n, 2, dtype=torch.float64)
    x[2:, 0] = 3
    x[0, 1] = 1
    x[1, 0] = s
    v = torch.zeros_like(x)
    v[0, 1] = 1
    model = RelativePhaseOracle(2, strength=1.65, balanced=True, topology="sorted", route_cutoff=0.25).double()
    y, derivative = torch.autograd.functional.jvp(lambda xx: model(xx)[0], x, v)
    print(n, float(derivative.norm()), float(derivative.norm() / n),
          float((model.inverse(y)[0] - x).abs().max()))
~~~

## Relative-phase experiment interpretation

The raw fixed-graph experiment has three seeds and independent train, test and double-length draws. The model receives the true bipartite phase partner graph and the true one-plane roll in the matched arm. The matched balanced test mean excess NLL was \(0.00031849\) nats per coordinate at length 12, with sample standard deviation \(0.00007738\), and \(0.00033487\) at length 24. The exact no-attention oracle shows that a single scalar strength with the correct known routing and phase geometry represents this entire data-generating density. A learned per-edge global readout is therefore unnecessary for representability on this fixture. Doubling length rebuilds the same hardcoded bipartite rule for the teacher and model, so this measures transfer within the same graph family. [Run configuration](../experiments/results/stage_e_relative_v1/config.json) · [Raw runs](../experiments/results/stage_e_relative_v1/runs.jsonl) · [Experiment code](../experiments/stage_e_relative.py).

The wrong-route and wrong-head results have a structural baseline. Conditional on the radii, two complex phase slots from different true edges are independent uniform. On each wrong matching the candidate factorizes its angular density across its own edges conditional on radii, regardless of contextual conditioning on those radii. All of its wrong edges connect two independent true-edge components at the evaluated even lengths. Its expected log density cannot beat the independent uniform result at any wrong edge by the nonnegativity of KL, and the identity realizes that floor. The Gaussian excess approaches the oracle entropy advantage, \(0.08878988\) nats per coordinate from quadrature. This explains the measured wrong-arm gaps near \(0.0884\). These arms establish necessity of the selected routing *within this layer family*.

The parameter-matched GraphAffine model has 392 parameters to the balanced model's 378, but is a single teacher-graph-aligned affine coupling. Its conditional output law is diagonal Gaussian, so it is intrinsically unable to attain the teacher's conditional wrapped angular law. The best possible diagonal Gaussian conditional with unrestricted functions of the source has excess \(0.02705364\) nats per coordinate from population quadrature. The observed \(0.03175193\) is roughly \(0.0047\) above that lower bound. Much of its contrast to the balanced model is therefore predictable from the geometry of the chosen likelihood family. This comparison supports the matched phase mechanism and cannot by itself isolate an advantage of attention over stronger coupling conditioners.

For the population calculation let \(r,s\) be independent Rayleigh radii for active and source variables from two standard-normal Cartesian coordinates. Given them, the relative phase has wrapped-Cauchy parameter \(\alpha=Krs/[(1+r^2)\sqrt{1+s^2}]\) and its \(j\)-th circular moment is \(\alpha^j\). Therefore the teacher advantage over the Gaussian is \(E[-\log(1-\alpha^2)]/4\) nats per coordinate. Given the source angle \(\theta\) and radius \(s\), the mean of the complex active variable is \(A e^{i\theta}\), with \(A=K sE_r[r^2/(1+r^2)]/\sqrt{1+s^2}\). The second complex moment is \(B e^{2i\theta}\), with \(B=K^2s^2 E_r[(r^2/(1+r^2))^2]/(1+s^2)\); its conditional squared norm still has mean \(2\). The two optimal Cartesian variances are

\[
\sigma_{x,y}^2=1-A^2/2 \ \pm\ (B-A^2)\cos(2\theta)/2.
\]

The diagonal Gaussian improvement over the Gaussian is \(-E[\log(\sigma_x^2\sigma_y^2)]/8\) nats per coordinate. The repo's NumPy/SciPy environment gives the quoted quadrature using the following calculation.

~~~python
import numpy as np
from scipy.special import roots_laguerre

nodes, weights = roots_laguerre(128)
r2 = 2 * nodes
strength = 1.65
source = np.sqrt(r2 / (1 + r2))
active = np.sqrt(r2) / (1 + r2)
alpha = strength * active[:, None] * source[None, :]
teacher = -(weights[:, None] * weights[None, :] * np.log1p(-alpha ** 2)).sum() / 4
mean = strength * source * np.dot(weights, r2 / (1 + r2))
moment = (strength * source) ** 2 * np.dot(weights, (r2 / (1 + r2)) ** 2)
theta = 2 * np.pi * np.arange(4096) / 4096
diagonal = (1 - mean[:, None] ** 2 / 2) ** 2 - (moment[:, None] - mean[:, None] ** 2) ** 2 * np.cos(2 * theta)[None, :] ** 2 / 4
gaussian = -np.dot(weights, np.log(diagonal).mean(axis=-1)) / 8
print(teacher, gaussian, teacher - gaussian)
~~~

## Defensible narrative

The strongest supported result is a family of direct, contextual invertible transports with full Euclidean Jacobians and explicit mechanism-dependent limits. In particular, balanced angle redistribution achieves what the symmetric lift's scalar slopes cannot certify, an ambient conditioning bound at fixed matching. Recomputed smooth matching provides a separate content-adaptive primitive, alongside a mathematically real conditioning–activation tension. The fixed-graph teacher demonstrates a controlled benefit of matching phase geometry when the relational structure is supplied in advance. Priority of the specific combinations remains open, and conclusions about topology learning or broad model superiority need separate experiments whose teacher depends on contextual information outside each matched pair and controls with comparably expressive conditional transformers. [Prior work assessment](novelty_assessment.md).

## Latest scope check

The strongest general result is the separation between direct recoverability, communication rank and derivative control. The joint banded chart raises a provable remote rank ceiling and defeats a row-span lower bound on a controlled teacher. Extra bands increased compute and worsened likelihood on the repeated Fashion-MNIST development data. Coupling retained a substantial advantage under a common execution mode and matched time on both Fashion-MNIST development and the official Kuzushiji-MNIST test. The scope of the long-sequence timing crossover is random-state arithmetic at one feature width, while useful learned topology remains a separate requirement. [Banded proof](../proofs/derivations/banded_pair_polar_transport.md) · [Independent test](../experiments/results/stage_d_kmnist_v1/summary.json) · [Long-length timing](../experiments/results/benchmark_pair_polar_stacks_cuda_20261202T201559Z.json)

The sign-chamber example gives a full-rank content-dependent routing witness under restricted labels. Its activation and conditioning failures are part of the mathematical result. The guarded additive-radius layer supplies oversized-donor directional influence under a uniform Lipschitz bound, and its experiment uses uniform attention with increasing Cartesian perturbation distance. Together these results locate concrete design options and obstructions. They do not establish priority, useful learned routing under arbitrary labels or a complete competitive FIT. [Chamber proof](../proofs/derivations/discrete_chamber_matching.md) · [Tail-sensitive radius proof](../proofs/derivations/guarded_additive_radius.md)

## Joint phase and density controls

The connected-graph proof relies on fixed positive radii and individually addressable local amplitudes. The independent algebra review removed the need for individually addressable edge gains and second-harmonic local primitives. A local bracket isolates an edge from a shared disjoint matching, and incident edges generate the missing local harmonic. Exact rational brackets and a separate ambient autograd audit cover these claims at small graph sizes. The conclusion concerns compositional closure, with no constructive depth bound or shared-parameter guarantee over the radial law. Isolated vertices, disconnected graphs and zero-radius strata expose the assumptions. Classical controllability and higher-harmonic Möbius maps have identified primary precedents. [Graph proof](../proofs/derivations/joint_phase_controllability.md) · [Module audit](../experiments/results/joint_phase_module_checks.json) · [Novelty check](novelty_assessment.md)

The matched harmonic fit exploits a teacher with public phase planes and conditional independence at fixed radii. Its gain against the first-order and static controls establishes the value of the second harmonic and recoverable radial context for that teacher. The feature-rich image stack falls outside the fixed-radius likelihood bound. At equal training time it favored first over mixed on two of three seeds, and dense coupling led both. The fixed-weight query perturbation also overstated the mean gap after retraining the query control. Both checks argue for isolating joint phase dependencies before claiming a practical advantage for the richer geometry. [Harmonic teacher study](periodic_phase_protocol.md) · [Matched image arms](periodic_phase_image_protocol.md) · [Retrained query controls](compact_radial_query_protocol.md)

## Scope of the new ambient and head results

The ambient density proof avoids the coordinate-zero strata using absolute continuity and constructs maps only on smooth positive-radius tubes. It needs independently addressable controls and allows the bin support to depend on the tube. Its convergent compositions give no useful general depth rate, and the one numerical bracket fixture does not establish such a rate. Global likelihood tails remain uncontrolled.

The graph and high-order targets have known radial score families. The graph-switch neural fit searches a supplied bank, and the bank-free circular diagnostic uses the specific pair moment law and supplied tiling for length transfer. The overlapping head construction supplies its integer characters. Large scale conditional specialization and learning the character geometry remain open. The positive structured fits coexist with an image loss gap, and the long CUDA crossover is an eager arithmetic result on random states at fixed feature width. [Ambient proof](../proofs/derivations/annular_ambient_control.md) · [Graph protocol](radial_topology_learning_protocol.md) · [Two-head study](overlapping_phase_heads_protocol.md) · [Image comparison](harmonic_feature_image_protocol.md)

## Pressure tests after extensive overlap

The fourth-moment calibration recovers arbitrary second-bank permutations only under the known first-bank contrast geometry. Changing the arrangement without new calibration breaks frozen transfer. Joint cycle and dyadic likelihood gains test the usefulness of their controller and basis under known geometric structures. The fixed balanced dyadic lift cannot maintain both a uniform derivative bound and constant full-order angular strength on Gaussian radii. The guards with exponent above one half approach the necessary power, and the one-half endpoint fails at highly uneven radii and at simultaneous zeros. The critical assumptions are a fixed balanced lift and an independently activatable head. [Permutation controls](../proofs/derivations/extensive_phase_cycle_teacher.md) · [Guard obstructions](../proofs/derivations/high_order_phase_strength.md)

The localized entropy result concerns a different primitive set and a finite base-entropy class. Its compact support sidesteps the original uncontrolled tails at the price of target-specific support and potentially large depth. The chart provides no uniform multi-depth distortion budget across all target densities. At fixed finite support the target-model likelihood ratio behaves differently from exact support matching, as the disconnected example demonstrates. [Localized theorem](../proofs/derivations/localized_forward_kl.md)

Neither the eager real-wind comparison nor the contextual RMS development follow-up meets the quality criterion. Captured GPU training reduces dispatch overhead, yet captured linear coupling remains faster at long shape and was also better on the earlier held wind likelihood. The capture time experiments do not establish matched trained likelihood in replay mode or a gain across GPUs. Follow-up selection must continue to separate geometry, feature capacity and training throughput. [Held wind](jena_wind_protocol.md) · [Radial development](jena_radial_protocol.md) · [Capture constraints](../proofs/derivations/overlap_cycle_cuda_capture.md)

## Adaptive phase and odds controls

The adaptive allocation advantage on paired states is compatible with exact equality of one-layer conditional densities. At fixed radius a Haar base removes the conditional dependence on the phase lift. Comparing fixed and adaptive likelihood at one common layout would therefore miss the hypothesized effect. A second layout supplies a two-layer separation witness. The supervised controls vary depth and layout at matched parameter count, with public geometry. The witness does not bound the best arbitrary fixed multilayout stack. The eager timing also exposes a substantial solve cost despite identical asymptotic work. [Proof](../proofs/derivations/adaptive_overlap_cycle.md) · [Matched fits and eager timings](adaptive_cycle_stage_b_results.md)

The exact odds prefix drives most of the improved real development score. Omitting that prefix from dense and linear controls would misattribute the gain. At the same eight-second captured budget, linear and dense-spline residuals with the frozen prefix score 0.70011 and 0.70268 versus 0.70488 for joint direct attention. The joint-local difference is indistinguishable from zero in the paired monthly bootstrap. The repeated 2014 development period supports diagnosis and selection. Its confidence intervals do not account for the full program's earlier model search, and the fresh test gate failed. [Odds protocol](jena_odds_transformer_protocol.md)

Summation concentrates edge signal onto one matrix and raises noise relative to the original per-anchor statistic. The complete-contrast extension recovers both orders under known bank membership, alternating chirality and radial visibility. This further increases the variance bound. At 64 planes, the largest exploratory budget required 409,600 samples per layout. The three budgets reuse the hidden layouts with independent calibration draws, and the largest budget was selected after examining the smaller ones. These samples and symmetry assumptions leave practical recovery of arbitrary unlabelled graphs open. [Anchored estimator](../proofs/derivations/projected_cycle_recovery.md) · [Both cycles](../proofs/derivations/unanchored_cycle_recovery.md)

## Complementary layouts and shared Haar controls

The synthetic fixed-lift KL obstruction uses two known complementary layouts, any radius-only centers and a common conditional-Haar base. Other layout families or a Cartesian flow can escape the factorization. The matched fixed arm closely approximates the teacher's fixed-allocation control. The parameter-matched thin Cartesian coupling comparison performs worse than the unchanged base, so it supplies weak evidence about competitive coupling in general. At eight seconds, local adaptive attention retains most of the synthetic gain. Pair allocation drives the main effect. [Conditional proof](../proofs/derivations/changed_layout_cycle_density.md) · [Controls and held results](pair_metric_density_protocol.md)

The Jena result again changes under stronger shared calibration. The seven-strength Haar correction nearly matches the earlier linear flow only when that earlier flow lacked the Haar prefix. The newly retrained linear flow with the same prefix improves to 0.69412. Optimization budgets and month pairing were matched within the new study. The reused development cohort and failed gate leave independent real advantage unknown. [Haar residual protocol](jena_haar_residual_protocol.md)

All three adaptive runtime comparisons also require a numerical scope. The native general cyclic method and stable reverse tape match in the declared input and gradient probes, while an implicit adjoint with an equally accurate forward fails badly at extreme dynamic range. Separately, Haar's pre-scaling addition can overflow when the computed coefficient is representable. Neither defect disproves real-arithmetic bijectivity. [Fused numerical audit](../experiments/results/fused_cycle_vjp_local_checks.json) · [Haar boundary audit](../experiments/results/haar_post_odds_radial_refit_checks.json)

## Learned metrics and stronger real controls

The role-aware metric study changes two variables together after observing the generic transfer failure. It separates donor summaries and removes within-quarter clocks. Fresh draws belong to the same teacher family. The exchange ablation has fewer observable donor distinctions by design, and the labeled pooled arm retains both. Its performance is close to the joint arm, with a much smaller difference than the effect of donor identity. The matched-center exchange oracle still beats all trained fits in absolute NLL. [Generic failure](query_metric_density_protocol.md) · [Role transfer and oracle](role_metric_density_protocol.md)

The geometry recovery proof assumes a complementary fixed-layout row lattice and positive observable moments. A non-Haar example with one active row admits multiple pair assignments. Two different layout shifts can give spurious true moments on nonpairs. The Givens stress uses known rotation groups and sign of a nonzero fourth-order statistic. The fitted chart is an exact model parameterization under those assumptions. [Discovery proof and counterexamples](../proofs/derivations/complementary_pair_recovery.md)

The optimized signed direct arm sees the same shared Haar prefix and nearly matches linear coupling on reused Jena. Native signed and fused signed are equal in real arithmetic, with distinct FP32 accumulation and convergence traces. The direct gain relative to sign-blind and pooled controls is tied to this dataset, architecture and budgets. The fused comparison isolates a useful execution effect with the same model family. Equal-time likelihood relative to the strongest coupling comes with an interval spanning zero. The real comparison has no new held time period. [Signed controls](jena_signed_radial_protocol.md) · [Optimized comparison](jena_fused_radial_protocol.md)
## Held-period scope and additional exact counterexamples

The NOAA experiment passes the registered noninferiority criterion. Its event is density on eligible, jittered complete windows at previously observed buoy sites. The equal-update dense contrast crosses zero and its point estimate can change sign under one month deletion. Existing uncertainty conditions on trained models and treats start months as clusters. The two-month and leave-one-month-out checks give a supplemental stability check. Comparative training time is measured on one device and excludes graph setup. [Conclusion and independent replay](noaa_ndbc_wind_results.md)

The unguarded metric shear is exactly invertible and volume preserving, yet its off-support Cartesian derivative grows with a large receiving radius. The guarded version controls that derivative. Its rank separation applies to a known information cut and a bounded transcript. Including all shared attention moments yields exact equality, and the witness does not establish that the readout learns tags from data. The signed curved fibre chart retains a regular nonlinear invariant in each layer, and its teacher-aligned advantage reverses on the raw-channel control. [Guard and cut proof](../proofs/derivations/recoverable_metric_receiver.md) · [Curved chart](../proofs/derivations/signed_fibre_transport.md)

## Electricity panel, statistical scope and physical precision

The registered electricity decision replicates the NOAA comparison in a new measurement domain. Both studies fit and evaluate different temporal periods of an observed panel. The electricity study has 12 occupied months and 65 distinct start times despite 4,160 windows. Resampling includes every meter pair jointly within its month. Per-pair means include reversals, and training-scale quartile means are nonmonotone at length 128. All primary sensitivity bounds remain below zero. This supports the pooled criterion and leaves geographic and customer transfer open. The FP32 inverse exceeds the relative reconstruction tolerance in seven checkpoints on the fixed length-128 fixture. The FP64 replay repairs those sampled inverse checks and adds no throughput evidence. [Score replay and precision](uci_electricity_results.md)

The full receiver likelihood arm fits effective weights through a supplied phase law with known local tags. The synthetic fit gap is specific to its restricted pooled controls and persists with a quadratic control matched in parameter count, which reaches its optimization cap. Smooth scalar quantization refutes a rank-only population claim. Conditioning on radius can act as an information path even when a phase-only dependency graph omits the donor. An architectural likelihood claim must prove the conditional receiver-law restriction. [Receiver construction, proof and failure cases](../proofs/derivations/recoverable_receiver_likelihood.md)

## Effective rank, local knots and extrapolation

Exact moment rank counts nonzero derivative directions without setting their scale. On the declared image donor rotations, the learned symmetric and triangular layers concentrate almost all sensitivity in one direction. The centered control changes ratios between singular values and loses held-development likelihood on average. Band occupancy, pathway strength and joint multivariate shape remain distinct measurements. The paired image intervals treat checkpoints as fixed and seed effects are reported separately. [Image ablations](sparse_banded_image_results.md)

The rounded-knot defect changes historical eager inverse derivatives while leaving real-arithmetic invertibility intact. The original captured image fits use the independent fused backward. Their scalar CUDA boundary probe passes. Results from other prior native runs would need targeted reassessment if their objectives are sensitive to exact output knots. The selective precision correction on electricity fits the declared reconstruction tolerance for the original 24 windows and does not establish a general distribution guarantee. [Knot regression](../proofs/derivations/quadratic_inverse_knot_rounding.md) · [Precision replay](uci_electricity_rounding_attribution.md)

## Stable capacity and coverage gates

The broad fitted spectrum follows mainly from a fixed positional carrier. Reject claims that the learned query and key gates generated the extensive response or that the architecture learns arbitrary token matching. At equal time removing only modulation slightly worsens the score and can increase the fourth singular value. The rotating carrier switches channels within a positional block of fixed unguarded strength. Direct dense attention modestly improves the image likelihood at equal time and loses at equal updates. The chart, training regime and coupling reference remain quantitatively distinct. [Carrier controls](signed_carrier_image_results.md)

The locked Beijing trial misses its per-site complete-window minimum even though every numeric score bound lies below the likelihood margin. Use the fixed-site comparisons descriptively. The pooled radial control leads the joint model at equal time in all three future sites. The arm-level coupling advantage therefore does not identify a query-specific benefit. The city-level generalization estimand remains outside the experiment. [Held coverage and controls](cross_site_prsa_results.md)

## Wider charts and covered Canadian transfer

The quaternion pair improves both narrower controls in 84 total chart and scalar-reach fits. Increasing group size changes the geometry and attention length and worsens measured throughput. Doubling peak attainable single-gain motion yields mixed seed-level likelihood effects. The relaxed final-mixer scores permit inputs unavailable to a recoverable controller. Position-only recalibration on a separate training split gives much smaller gains. [Image experiments](anchor_capacity_image_results.md) · [Permissible and relaxed readouts](../proofs/derivations/anchor_likelihood_ceiling.md)

Canadian station coverage passes under the committed FP64 evaluation. FP32 lost its original independent development gate, and the reproducible FP64 experiment uses a distinct lock and identical checkpoints and tolerances. Five covered stations in two provinces support a fixed-panel result with temporal and airshed dependence. Joint and pooled signed radial means are close at equal time. The primary coupling advantages alone cannot establish that query specialization causes the gain. [Held results and precision gates](cross_site_naps_results.md)
