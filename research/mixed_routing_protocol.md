# Unsupervised recovery of a mixed sorted key

## Teacher and controls

The teacher uses six real features per token, grouped into three complex planes. Let \(r_{ic}\) be the radius of plane \(c\) at token \(i\). The scalar sort key is

\[
k_i=\sum_{c=1}^3 w_c\frac{r_{ic}^2}{1+r_{ic}^2},\qquad
w=\frac{(0.71,-0.52,0.46)}{\|(0.71,-0.52,0.46)\|_2}.
\]

The direction has a negative component and lies \(44.36^\circ\) from its closest positive axis. It is absent from the previous one-hot bank and the unit-sphere search does not append it. Adjacent sorted tokens form pairs and the dense teacher isolation gate uses cutoff \(0.25/N\). The teacher holds each source phase fixed and drives the relative phase of all three planes by a one-sided Möbius map of strength \(1.65\). Given all original radii, the active relative angle has the same output law under the balanced two-sided update with the true key and strength. The source angle is uniform and independent of the transformed relative angle in both cases. This gives an exact synthetic density with independent dense routing and a jointly invertible balanced fit. [Relative-phase density identity](../proofs/derivations/edge.md#p4-exactly-representing-the-controlled-phase-density)

The exact oracle and known-key control read the true coefficient. Every other control receives only observations. The one-hot bank scores the three positive axes and freezes its winner. The cold gradient model starts with three equal positive coefficients and optimizes on the unit sphere. Two continuous search arms score 192 signed Fibonacci directions and six signed coordinate axes, then add eight geodesic directions around each of the best three centers at five successively smaller radii. One freezes the best key and one fine-tunes it on the unit sphere. Unit norms hold the cutoff scale fixed across controls and focus key recovery on direction. This experiment extends the earlier unconstrained-gradient control to a new setting with an explicit scale constraint.

The search uses 768 training observations and an inverse probe at fixed strength \(1.35\). All pair actions preserve every slot radius, so the Gaussian term is the same at the input and output and the exact normalized probe log likelihood is computed from compensated log-Jacobian terms alone. The code reevaluates the matching and its gates for each direction. For a route with its inverse signed complex coefficient, this uses

\[
\ell(d)=\log(1-|d|^2)-\log(1+2\operatorname{Re}d+|d|^2).
\]

The candidate-dependent terms are evaluated in FP64 with the production gate and no teacher matches. A separate dense-asymmetric inverse supplies each held-out oracle likelihood. On an odd-length FP64 fixture with zero coordinates and exact ties, the vectorized probe agreed with the production balanced layer and the oracle's pointwise density agreed with the true-key balanced layer to \(1.42\cdot10^{-14}\). Full Jacobian checks also used an active odd-length fixture with forward log determinant \(6.08\). Both determinant errors were below \(10^{-15}\). [Teacher and audit](../experiments/results/stage_e_mixed_routing_v1/teacher_signal.json)

All learned fits use the same controller, minibatch budget and optimizer. We evaluate three seeds with 4,096 length-12 training examples, 1,024 separate length-12 test examples, 1,024 separate length-24 test examples, and 240 optimization steps. Length 24 is excluded from selection and training. Directed recall requires the right partner in the right role and both gates above \(10^{-3}\). Reversing an even-length sequence's key direction preserves its unordered pairs and isolation gate but reverses their orientation. Accordingly both oriented and projective angular error and both recalls are tracked. The target's conditional amplitude can distinguish the roles because the two radial factors differ.

## Results

Frozen continuous search recovered directed recall \(0.9951\) at length 12 and \(0.9913\) at length 24, with mean oriented key error \(0.0572^\circ\). It left \(0.000131\pm0.000047\) excess nats per coordinate at length 12 and \(0.000130\pm0.000085\) at length 24. The known-key fit gave \(0.000135\) and \(0.000093\). The one-hot control was at \(0.024975\) and \(0.023479\) with recall \(0.0578\) and \(0.0247\). The cold gradient control was at \(0.025193\) and \(0.023523\) with recall \(0.0291\) and \(0.0164\). Fine-tuning after search reduced recall to \(0.9734\) and \(0.9479\), with mean key angle \(0.331^\circ\), and left \(0.000385\) and \(0.001015\) excess nats. The spreads denote sample standard deviations across three seeds.

The frozen arm used 318 probe directions and \(0.98\pm0.09\) additional CPU seconds. The one-hot bank used three directions and \(0.014\pm0.002\) seconds. These timings use two software threads and were measured during the training study. They do not measure accelerator latency. Once selected, the frozen key adds no candidates or iterations to the forward or inverse. Dense sphere coverage grows quickly with key dimension. The experiment demonstrates a three-dimensional unsupervised initialization with an exact family-matched probe. It does not show high-dimensional search efficiency or target-independent route discovery.

## Gate activity and density information

The tilted direction did not make the teacher unusually sparse in this experiment. At lengths 12 and 24, the active fractions were \(41.36\%\) and \(39.46\%\) with mean gates \(0.313\) and \(0.302\). A pure first-axis direction applied to the same radii gave \(38.61\%\) and \(37.18\%\) with mean gates \(0.286\) and \(0.277\). The exact conditional phase information of the mixed teacher was \(0.02509\) and \(0.02373\) nats per coordinate, versus \(0.02257\) and \(0.02118\) for the first-axis comparison. These quantities isolate support and information loss from route-key recovery.

To compute the information term, condition on the radii. Each true edge and plane has a relative-phase shape \(b\), and its mutual information is \(-\log(1-|b|^2)\). Both marginal angles are uniform. The balanced learned model factorizes over its matched planes at fixed radii, even if its controller reads all radii. Summing true edge mutual information over edges whose unordered partners are absent from this factorization gives a conservative conditional KL lower bound. At length 12 it accounts for \(0.02220\) of the axis control's \(0.02497\) excess and \(0.02375\) of cold gradient's \(0.02519\). Reversed orientation is deliberately not penalized by this bound. The \(10^{-3}\) reporting threshold is also separate from the positive support used for the bound.

The cold-start result is consistent with the key affecting the objective only through the gates in fixed-order regions. When all relevant distances avoid the gate transition intervals, a small key-direction change leaves that observation's routing and loss fixed. The observed depletion of gradient information is a mechanism compatible with the result, not a proof of optimization failure for every data law. Cold-start failures and the deterioration under post-selection gradient fitting were preserved in the same seeded runs.

Run from the repository root with the Python 3.11 environment using python -m experiments.stage_e_mixed_routing. This run uses CPU only. [Settings](../experiments/results/stage_e_mixed_routing_v1/config.json) · [Run-level logs](../experiments/results/stage_e_mixed_routing_v1/runs.jsonl) · [Summary](../experiments/results/stage_e_mixed_routing_v1/summary.json)
