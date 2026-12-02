# A second signed contextual phase teacher

This study tests whether the pair-specific attention advantage on the original bilinear-softmax teacher transfers to a teacher with a different context kernel. The teacher and students share the graph and radial invariants. The teacher's gain uses normalized inverse-quadratic distances between two distinct invariant probes.

## Teacher and analytic density

Split \(N\ge2\) into \(\lceil N/2\rceil\) frozen tokens and \(\lfloor N/2\rfloor\) active tokens. Pair the ordered active tokens with the corresponding frozen tokens and roll their complex feature planes by one to match the original graph. For every edge \(i\), let \(r_i^a,r_i^s\) denote the vectors of normalized squared radii \(|z|^2/(1+|z|^2)\) for its active and rolled source features.

Use the first two planes as probes, wrapping onto the first when only one exists. Put

\[
q_i=\tanh\!\begin{pmatrix}5.2(r^a_{i,1}-.50)\\3.9(r^a_{i,2}-.48)\end{pmatrix},
\qquad
k_i=\tanh\!\begin{pmatrix}4.8(r^s_{i,1}-.54)\\4.3(r^s_{i,2}-.51)\end{pmatrix}.
\]

Exclude self edges. For distinct edges use

\[
W_{ij}=\frac{(1+\|\operatorname{diag}(.37,.73)^{-1}(q_i-k_j)\|^2)^{-1}}
{\sum_{\ell\ne i}(1+\|\operatorname{diag}(.37,.73)^{-1}(q_i-k_\ell)\|^2)^{-1}}.
\]

Each feature reads a signed value from the previous active plane, \(v_{j,h}=\tanh(4.5(r^a_{j,h-1}-.545))\) with cyclic indexing. The edge gain is \(g_{ih}=1.85\,\tanh(2.6\sum_{j\ne i}W_{ij}v_{j,h})\). The one-edge case uses zero gain.

For an active complex value \(z\) and its frozen source \(w\), set \(c=g_{ih}w/\sqrt{1+|w|^2}\). The teacher maps \(z\) to \((z+c|z|^2/(1+|z|^2))/(1+\overline c z/(1+|z|^2))\). It preserves all radii and frozen source coordinates, so all gains and source coefficients can be recomputed and negated for inversion. The bound \(|c||z|/(1+|z|^2)<1\) ensures the denominator stays nonzero. On each circle it is a Möbius map with positive angular derivative

\[
\frac{1-|c|^2|z|^2/(1+|z|^2)^2}
{|1+\bar c z/(1+|z|^2)|^2}.
\]

Because all radii and the frozen coordinates are preserved, the full Jacobian in polar coordinates is triangular with this angular derivative for each active plane. The polar volume factors cancel. The smooth Cartesian form extends the identity across zero radii. Standard Gaussian latent samples therefore have exact test log density by the analytic inverse. [Previous circular transport derivations](../proofs/derivations/phase_teacher.md)

## Held-fixed controls

Use length 12 for fitting and held-out testing, and length 24 for transfer without retraining. The three seeds are 113, 227 and 349. Use 4,096 training samples, 1,536 held-out samples at each length, 360 AdamW steps, batch size 96, learning rate 0.006, and two CPU threads. Each controlled learner uses the same balanced relative edge transport, one head, projection width 12, feature width six, graph, initialization procedure and 366 trainable parameters. Only the local, pooled, linear or softmax conditioner changes. The zero-parameter oracle is a separate numerical control.

The primary comparison is excess nats per coordinate against exact test density, with seed-level paired differences. Report length-24 transfer separately along with generated phase alignment and numerical reconstruction. The comparison evaluates this controlled synthetic law and the implemented conditioner classes. It makes no claim about general sequence tasks. A deterministic teacher intervention holds the local pair fixed while changing a remote value, then holds all remote inputs fixed while changing the local query. CPU FP64 verification includes full Jacobian and inverse Jacobian checks, zero radii, odd lengths and batched reconstruction.

Run the modules with the workspace Python 3.11 interpreter.

~~~powershell
python -m experiments.inverse_quadratic_phase_teacher_checks
python -m experiments.stage_e_inverse_quadratic_context
~~~

[Teacher checks](../experiments/results/inverse_quadratic_phase_teacher_checks.json) · [Raw seeded fits](../experiments/results/stage_e_inverse_quadratic_context_v1/runs.jsonl) · [Study summary](../experiments/results/stage_e_inverse_quadratic_context_v1/summary.json)

## Results

The fixed-pair intervention changed the teacher gain from \(-1.80505\) to \(+1.81189\) and its selected active output by \(0.67096\) in Euclidean norm. Keeping remote edges fixed and changing the query instead gave \(+1.78663\). Changing only the excluded self key and value left the selected gain unchanged. The largest FP64 discrepancy between the analytical and the autograd full Jacobian logdet was \(6.67\times10^{-16}\), and the largest relative inverse-Jacobian product error was \(2.32\times10^{-15}\). All checked source entries were copied exactly, including at the zero-radius and odd-length fixtures.

All 15 model-seed rows completed with two CPU threads. At length 12, mean excess nats per coordinate were 0.04522 for local, 0.02320 for pooling, 0.01862 for linear attention, and 0.01041 for softmax attention. At length 24, evaluated without retraining, the respective means were 0.03058, 0.01748, 0.01411 and 0.00826. Softmax beat both pooling and linear attention in every paired seed at both lengths. The mean paired pooling-minus-softmax excess was \(0.01278\pm0.00019\) at length 12 and \(0.00921\pm0.00053\) at length 24, where uncertainty is the sample standard deviation over the three paired seeds.

The independent Gaussian gap was approximately 0.04717 at length 12 and 0.03049 at length 24 in a separate Monte Carlo teacher audit. The teacher gets closer to Gaussian as sequence length increases, so an absolute decrease in residual excess across lengths is insufficient evidence of better approximation. The paired comparisons at each length show that the learned relative advantage survived the change in teacher kernel and length. They establish the effect for the fixed graph, width and signed circular teacher, leaving kernel breadth and real-sequence performance open.
