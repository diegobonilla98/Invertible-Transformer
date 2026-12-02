# Receiver-specific chamber intervention with a pooled error floor

## Independent teacher

The paired intervention holds the local chart rows of each receiver fixed, then changes only the far groups' invariant energies. There are four tokens per group and four Cartesian features. Each group has two tokens of each sign and pairs within sign queues. Randomize a group's token order, global sign and location in the sequence. Use the same supplied off-axis projection in every fit. Chart coordinates and exact determinant use the signed-softplus convention of the [independent grouped teacher](grouped_chamber_teacher_protocol.md). All groups in this experiment lie on the collar plateau. The constructive reference independently enumerates the sign queues and evaluates an explicit dense contextual angle.

Let \(e_{if}\) be the total latent energy of feature \(f\) in the pair of token slot \(i\). The recoverable normalized descriptors are \(t_{if}=\chi(E_{g(i)})e_{if}/(1+\sum_f e_{if})\). The teacher uses

\[
q_i=\tanh(7(t_{i1}-t_{i2})),\quad
k_i=\tanh(6(t_{i1}-t_{i2})),\quad
v_i=\tanh(7(t_{i3}-t_{i0})).
\]

The shared pair angle is

\[
\theta_i=\chi(E_{g(i)})\left(1+1.45\,
\frac{\sum_j(1+0.88q_i k_j)v_j}{\sum_j(1+0.88 q_i k_j)}\right).
\]

Both endpoints use this common angle because their descriptors coincide. Pair rotations preserve every \(e_{if}\), and every group energy and sign is fixed. Reconstruct the controller from the output and negate all angles. The full logdet is the signed-softplus chart volume ratio, since the latent contextual rotation has unit determinant by the invariant-angle shear identity. For comparison with the production student's fixed key, the independent teacher writes the same orthogonal basis by an explicit block formula in the direction \(u\) and its tail \(u_\perp\).

Receiver groups have equal feature-0 and feature-3 energies and oppositely exchanged feature-1 and feature-2 energies. Their two values are zero and their queries and keys are opposite. Source groups have opposite keys and opposite values. The remote switch exchanges feature-0 and feature-3 energy at every source pair, negating their values while leaving their keys, energies, receiver pairs and matching unchanged. All groups have zero mean key and zero mean value. Across the two conditions, the invariant key-value covariance changes sign. Therefore the attention readout on the constructed samples is exactly \(0.88q_i\overline{kv}\), and every two-receiver angle increment is \((d,-d)\). Positive source covariances and the chosen feature-energy ranges imply \(0<d<\pi/2\). In the 50% source design, the general upper bound is \(1.45\cdot0.88<\pi/2\).

## Structural lower bound for mean-query response

For fixed projection, receiver inputs and collar one in both conditions, a mean-query layer broadcasts the same attended offset to every receiver. Any local angle term cancels under the remote-only switch. Thus its two receiver increments have one common unit phasor \(p\), even if absolute angles differ across receivers. The targets are \(u_\pm=\cos d\pm i\sin d\). Their average squared chord error is

\[
\frac{\lvert p-u_+\rvert^2+\lvert p-u_-\rvert^2}{2}
=2-2\cos(d)\operatorname{Re}(p)
\ge 2(1-\cos d).
\]

The right side equals the error of predicting zero response. Summing this bound across groups and samples gives a normalized floor of one regardless of how the pooled network is trained. The ideal minimum is attainable on this response metric by a model with zero remote response; that model may still have error on the individual maps. The bound is for one layer with this projection and equal collars. It does not constrain a stack that changes the local inputs before the measured layer.

The evaluator measures the phasor from ambient output pairs after projecting out the nonlinear first coordinate. Use the residual rows after each condition, their dot product for cosine, and the dot product against a quarter-turn of the second output for sine, divided by the product of residual norms. All receiver residual norms stay nonzero and the controlled transformation preserves them. This avoids inferring the angle through branch-dependent softplus inversion. Paired samples with the target relative phase reset to one provide the explicit zero-response denominator.

## Controlled supervised comparison

Compare positive-kernel mean-query, positive-kernel full queries, and signed-normalized full queries from `GroupedChamberTransport`. All use two heads of width 12, the same fixed off-axis projection, no positional input, shared initial base angle, and the same context amplitude limit. Train each of three seeds for 520 AdamW updates with equal initialization seed, batch order and data. Each training example includes both remote conditions and supervised target maps. The objective combines normalized Cartesian contextual displacement error, receiver phasor loss and exact logdet error. The phasor term uses the experiment's receiver-pair metadata. No route discovery is being tested in this comparison.

Evaluate fresh length-16 pairs, independently sampled inverse targets, and length-32 transfer with the same model parameters. The main transfer preserves the 50% source fraction. A second length-32 probe reduces it to 25% while leaving the remote switch and balanced signs intact. Evaluate absolute contextual map error, both directions, the phasor floor-relative error, the mean mixed angle contrast and the rate of getting its signs right with an 0.08-radian margin. The training distribution imposes exact equalities among feature energies, so this is a supervised intervention benchmark. It does not represent an ambient density benchmark, although every teacher and student map has a full exact determinant.

## Results

All nine runs completed with 601 trainable parameters apiece. At length 16, mean receiver phasor risk relative to zero response was 1.00000 for positive mean-query, \(1.00061\pm0.00040\) for full positive queries, and \(0.60381\pm0.12912\) for full signed queries. The signed variant beat the structural floor in all three seeds. Its independently sampled inverse risk was \(0.60287\pm0.14109\). At length 32, the signed forward and inverse risks were \(0.58466\pm0.13449\) and \(0.58641\pm0.12979\). Changing the source fraction to 25% gave \(0.60250\pm0.15872\). Spreads are sample standard deviations across seeds.

Signed queries learned the response sign at an 0.08-radian margin on 75.5% of receivers at length 16 and 85.9% at length 32. The mean signed difference between the two receiver angles was 26.9% of the teacher's value at either length. Thus the learned response underestimates the required amplitude substantially. In the 25% source shift, correct response directions fell to 72.1%. The positive-kernel full-query model reduced length-16 aggregate contextual Cartesian error from 0.99245 to 0.93946 against mean query while producing no thresholded receiver-specific responses. These fits isolate a practical failure of that kernel and training configuration. They establish no architectural impossibility for all full positive-query models.

The teacher's FP64 angle antisymmetry deviation was at most \(6.66\cdot10^{-16}\) on the audited intervention batch. The maximum full-Jacobian logdet discrepancy across teacher and student preflight cases was \(5.22\cdot10^{-15}\). The worst trained FP32 relative round-trip error across both directions and all tested lengths and source fractions was \(3.68\cdot10^{-7}\). Timing on two CPU threads averaged 4.81 seconds for mean query, 4.84 seconds for full positive queries and 5.90 seconds for full signed queries. This comparison tests a supplied route and supervised remote covariance switches in one layer.

Run with the workspace Python 3.11 interpreter using `python -m experiments.stage_e_grouped_chamber_intervention`. [Reference teacher](../src/evaluators/grouped_chamber_intervention_teacher.py) · [Settings](../experiments/results/stage_e_grouped_chamber_intervention_v1/config.json) · [Full-Jacobian preflight](../experiments/results/stage_e_grouped_chamber_intervention_v1/checks.json) · [Raw rows](../experiments/results/stage_e_grouped_chamber_intervention_v1/runs.jsonl) · [Summary](../experiments/results/stage_e_grouped_chamber_intervention_v1/summary.json)

## Signed-kernel mean-query controls

Fit signed mean-query with the same three seeds, 601 trainable parameters, 520 update budget, and identical training and test samples. Recreate each full signed model by replaying the original fit, then switch its query pooling on for inference with all learned weights fixed. Replay reproduced all 195 saved signed full-query evaluation scalars exactly. The supplement records SHA-256 hashes for the four original artifacts and verifies they remain identical after replay.

At length 16, trained signed mean-query gave phasor risk 1.00000012, signed full query gave \(0.60381\pm0.12912\), and the same full-query weights evaluated with mean query gave \(1.00000064\pm0.00000025\). Length-32 forward transfer gave 1.00000000, \(0.58466\pm0.13449\), and 1.00000052, respectively. Both mean-query versions produced zero responses with the correct sign and the required 0.08-radian margin in all five test sets. For test-time pooling the largest paired receiver angle difference was below \(4\cdot10^{-7}\) radians across the three seeds. Length-16 normalized contextual Cartesian MSE was 0.99245, 0.29070, and 0.99895 for the three conditions. The reported spreads are sample standard deviations across seeds.

Holding the signed kernel fixed, full queries were necessary for the observed receiver-specific response on this intervention distribution. The separately trained control rules out loss from test-time architectural switching as the sole explanation for the pooled result. The control continues to assume supplied fixed projection and supervised paired interventions in a single layer.

Run with `python -m experiments.grouped_chamber_signed_ablation`. [Runner](../experiments/grouped_chamber_signed_ablation.py) · [Raw and summarized results](../experiments/results/grouped_chamber_signed_ablation.json)
