# Fixed distortion budgets in supervised reversible map recovery

## Independent teacher

The length-eight teacher first applies an asymmetric per-feature amplitude map. Write \(z_f=e^{s_f}x_f\), where \(s=(0.72,-0.36,0.54,0.18)\). Then set \(w_f=z_f\sqrt{1+\gamma_f e_f}\), with \(e_f=z_f^2/(1+z_f^2)\) and \(1+\gamma=(1.32,0.82,1.30,1.15)\). Its positive derivative with respect to \(x_f\) is

\[
e^{s_f}\sqrt{1+\gamma_f e_f}
\left(1+\frac{\gamma_f e_f(1-e_f)}{1+\gamma_f e_f}\right).
\]

The scalar inverse computes \(e'_f=w_f^2/(1+w_f^2)\) and recovers \(d_f=\gamma_f e_f\) by the stable quadratic branch \(2\gamma_f e'_f/[1+\sqrt{1+4\gamma_f e'_f(1-e'_f)}]\). It divides by \(e^{s_f}\sqrt{1+d_f}\). The teacher then applies explicit Cartesian rotations to the two feature heads of each antipodal pair. Each pair's normalized diagonal Gram provides signed queries, keys and values. The controller mixes every pair's values with signed bilinear softmax, subtracts a fraction of the global mean, and adds a damped head-specific angle to a constant rotation. All input statistics of the rotation are recoverable from its output, since each pair/head Gram is invariant. The inverse undoes rotations before amplitudes. Rotation contributes zero to the nonlinear logdet, which sums the scalar log derivatives. This teacher directly implements the scalar and Cartesian formulas without student attention, matching, or warp code.

At the origin the teacher's full Jacobian is an orthogonal rotation times the positive affine scaling. Its largest singular value is \(e^{0.72}\) and its logdet per coordinate is 0.27. Thus a student with total log budget 0.18 cannot represent this teacher exactly under the proven global singular value interval. Its pointwise absolute logdet per coordinate is bounded by the total log budget. The architecture's equal allocation gives a stronger volume bound because paired rotations preserve volume. At depth \(L\), let \(\delta=b/(3L)\) for total budget \(b\). The affine component's log slope is in \([-\delta,\delta]\), and each quadratic spline slope is in \([e^{-\delta},2-e^{-\delta}]\). The full normalized logdet is therefore in \([-2L\delta,L(\delta+\log(2-e^{-\delta}))]\). Clipping the target logdet to this interval gives a lower bound on logdet RMSE on the actual held-out inputs.

For state error there is a second finite-sample lower bound. Pair held-out examples using a cyclic shift. If the teacher outputs for two examples are farther apart by at least \(d=[\|T(x)-T(x')\|-e^b\|x-x'\|]_+\), then the sum of the two state error norms is at least \(d\). Their sum of squared errors is at least \(d^2/2\). Each example appears twice over the cyclic pairs, giving a mean squared error floor of \(\operatorname{mean}(d^2)/4\). Normalize by the mean squared teacher displacement from identity for direct comparison to the primary state metric.

## Controls and metrics

Train three levels of the production BudgetedSequenceFlow with 0.18, 2.1 or 9.0 total log budget. Each model has three blocks, two attention heads, width five, six spline bins, and no positional inputs. All stages have the same supplied XOR placement. The teacher uses the long pair level within this stage schedule. Across each of three seeds use the same initialization, minibatch order, 2,400 anisotropic training examples, 280 AdamW steps, and batch size 64. Minimize forward map MSE normalized by the teacher's departure from identity, plus 0.15 times normalized forward logdet MSE.

For each seed evaluate 512 independently sampled input and output examples. Compare the candidate inverse with the teacher inverse on those independently drawn outputs. Report both round-trip errors, supervised map and logdet errors, and explicit full FP64 Jacobian singular values at the origin and three held-out samples per fitted model. The isolated remote intervention modifies the last pair while holding the first antipodal pair fixed and compares teacher and learner response vectors there. It distinguishes recovering the teacher's remote component from fitting its dominant state transformation. This is a fixed-width, graph-matched supervised study.

## Results

Each arm used 654 parameters. At budgets 0.18, 2.1 and 9.0, forward relative state MSE was \(0.45950\pm0.00187\), \(0.04578\pm0.00072\) and \(0.00944\pm0.00060\) across the three seeds. Independently sampled inverse MSE was \(0.38657\pm0.00170\), \(0.05907\pm0.00195\) and \(0.04691\pm0.00315\). Forward logdet RMSE per coordinate was 0.26500, 0.02691 and 0.00314, while inverse logdet RMSE was 0.24704, 0.04151 and 0.00646.

At budget 0.18, the architectural volume interval was \([-0.12000,0.11882]\) per coordinate, and the resulting mean test logdet RMSE floor was 0.21271. The two-point forward state MSE floor was 0.12252. Both floors were zero on these samples for the other budgets. The mean maximum condition numbers over four FP64 probes per run were 1.05, 2.82 and 3.94. Every sampled singular value lay within its proved global interval. These pointwise conditions are measurements on four states per run. The maximum FP32 relative round-trip error was \(6.97\cdot10^{-7}\) across both directions and all nine runs. Mean training times were between 6.34 and 8.38 seconds on two CPU threads.

Broadening the budget improved aggregate map and volume fit but failed to recover the tested remote mechanism. After the last-pair intervention, the teacher's receiver RMS displacement was 0.48011, compared with 0.00292 at budget 9.0. That model's squared response error was 0.99850 times the error of predicting zero response. The intervention deliberately perturbs feature scales away from their natural sample distribution. The result limits what the successful aggregate score establishes about contextual learning under this optimizer, architecture width and training budget.

The independent teacher audit gave worst complete FP64 logdet disagreement \(1.78\cdot10^{-15}\). Its origin singular-value maximum was 2.05443 and its origin logdet per coordinate was 0.27, matching the analytical values.

Run with the workspace Python 3.11 interpreter using `python -m experiments.stage_b_budgeted_flow`. [Settings](../experiments/results/stage_b_budgeted_flow_v1/config.json) · [Raw rows](../experiments/results/stage_b_budgeted_flow_v1/runs.jsonl) · [Aggregate results](../experiments/results/stage_b_budgeted_flow_v1/summary.json) · [Teacher audit](../experiments/results/stage_b_budgeted_flow_v1/checks.json) · [Volume allocation floors](../experiments/results/stage_b_budgeted_flow_v1/allocation_logdet_floors.json)
