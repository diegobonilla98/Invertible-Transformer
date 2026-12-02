# Two-head routing specialization

This Stage E control tests whether two invertible heads need distinct routing rules to fit two contextual sequence dependencies. The sequence has eight real features, divided into two independent four-feature groups. Each group consists of two complex planes. Head zero's teacher sorts on the normalized squared radius of its first plane. Head one's teacher sorts on its second plane, using a roll of the pair of feature planes before the independent dense teacher call and undoing the roll afterward. Both teachers use the same gate cutoff \(0.25/N\), source feature roll of one plane and strength \(1.65\). Given all radii, their matched angle pairs are disjoint.

## Controls and measurements

The learned configurations all use one shared H=2 EdgeAttention module with width eight, the linear kernel, the balanced relative-angle action, identical two-plane head layout and no original-position features. Its controller may jointly read the invariant radial observations from both heads. Every forward and inverse recomputes both ordered matchings from the unchanged per-plane radii. Thus the learned parameters may specialize by head while the layer remains a single globally invertible transformation.

- **Known specialized** fixes the router to the two distinct true one-hot coefficient rows.
- **Tied key** fixes equality of the coefficient rows. It selects the better of the two tied one-hot settings by training likelihood alone. The projected scalar keys still differ numerically across the two heads because their inputs are distinct.
- **Gradient tied** learns one common two-component row, initialized uniformly across both feature planes.
- **Gradient key** learns two independent two-component rows from the same uniform initialization. The fitted routes receive no route-label supervision.
- **Selected key** evaluates all four independent one-hot combinations on the training prefix and freezes the winner before the main gradient fit.
- **Exact oracle** evaluates the independent dense teacher inverse. It has zero trainable parameters.

The banks use the first 768 training examples with a common constant inverse strength \(1.35\). They use neither held-out likelihood nor route labels. The five learned configurations have identical projection and readout parameter counts. Only the two gradient variants learn routing weights, adding two effective parameters for the tied variant and four for the untied variant. All gradient fits use the same optimizer, minibatches, step count and seeds as encoded by the runnable protocol.

The independent metrics match labeled token pairs rather than sorted-rank indices. They measure both undirected and orientation-sensitive recall against the teacher, precision, and the number of active teacher and model pairs in each head. For these overlap counts an edge is active when its gate exceeds \(10^{-3}\). Both initialization and fitted routes are evaluated at training length on independent held-out samples. Fitted routes are also evaluated at twice the length. The primary likelihood score is held-out excess negative log likelihood over the exact teacher in nats per real coordinate. The generated alignment metric weights teacher-edge phase cosine by the teacher gate and averages over both heads.

## Exact oracle equivalence

The dense teacher in a matched feature plane keeps the source phase and transforms the relative angle by a circle Möbius map. At fixed radii the relative angle and common source angle of the Gaussian input are independent uniform coordinates on a torus. The balanced lift applies the same Möbius map while shifting the nuisance source angle by a function of the relative angle and radii. That source angle remains conditionally uniform. Using the teacher key in each head therefore gives the same density in the jointly applied balanced two-head layer, even though its point map moves both endpoints. A fixed inverse strength achieves this oracle inside the learned architecture by setting the final readout weight to zero and solving its bounded coefficient normalization for a constant real bias. See [pair lift proof](../proofs/derivations/edge.md#p4-exactly-representing-the-controlled-phase-density).

The CPU FP64 preflight compared this independent dense oracle with the frozen matched balanced layer at \(N=1,2,5,12,24\). It included exact key ties, zero coordinates and independently sampled output inputs. The largest pointwise log density discrepancy was \(1.85\times10^{-13}\). The subsequent small CPU training smoke exercised all six configurations.

## Conditional lower bound from missing edges

Condition on all original complex radii \(r\). Under both the teacher and the learned model these radii follow the same law, since every edge preserves both radii. For a teacher edge \(e\) on two feature planes with endpoint magnitudes \(R_e,S_e\), its conditional circular relative output has shape magnitude

\[
b_e= \frac{1.65\,g_e R_e S_e}{(1+R_e^2)\sqrt{1+S_e^2}} .
\]

Its two marginal angles are uniform and their mutual information is \(-\log(1-b_e^2)\). The latter follows by averaging the inverse log slope under the base uniform angle, since the average of \(\log|1+\overline b_e e^{i\theta}|\) is zero for \(|b_e|<1\). This is the same likelihood gain as in the [single sorted teacher](../proofs/derivations/sorted_routing.md#independent-density-control).

At these fixed radii the model's density factorizes over the disjoint feature-plane pairs and singletons in its matching, since its context is radial only. For any partition into model components \(C_j\), the conditional KL admits the decomposition

\[
D_{\rm KL}(P\|Q)=
\sum_j D_{\rm KL}(P_{C_j}\|Q_{C_j})
+\sum_j H(P_{C_j})-H(P).
\]

The teacher pairs are also disjoint. The entropy difference sums the mutual information across teacher edges missing from the model's partition. With two feature planes, the source roll exchanges planes and is an involution. Hence an undirected token match suffices for this conservative bound, even if a model reverses its lower and higher endpoints. The implementation sums over truly positive model gates for this bound, separate from the \(10^{-3}\) reporting threshold. It then averages over the sampled held-out radii and divides by all real coordinates. This empirical mean estimates a lower bound on head-dependent density error attributable to missing edges. The bound grants the model arbitrary conditional fitting capacity on every retained component.

A fixed wrong one-hot uses iid per-token radial keys independent of the affected head's teacher keys. Conditional on it producing \(A\) active edges, exchangeability gives any specific unordered teacher edge a match probability \(A/\binom N2\), with half that probability for its orientation. The finite-sample observed recalls can therefore be compared with the support-adjusted chance level. This argument applies to the fixed wrong one-hot, not to an arbitrary learned linear combination of the two channels.

## Completed run

The RTX 4050 Laptop GPU run completed six configurations across seeds 113, 227 and 349. Each training seed used 4,096 samples at length 12, 240 optimizer steps, and independent test sets of 1,024 samples each at lengths 12 and 24. Values below are across-seed means and sample standard deviations.

- Known specialized and train-only selected keys both had per-head recall \(1.0\) at both lengths. The bank selected keys \((0,1)\) in all three seeds. Excess NLL was \(0.00010158\pm0.00013088\) nats per coordinate at length 12 and \(0.00007959\pm0.00001894\) at length 24. The exact teacher's mean excess was \(2.56\times10^{-9}\) at length 12.
- Tied one-hot keys had a correct-head recall of \(1.0\) and a wrong-head recall of \(0.03244\pm0.00222\) at length 12. The support-adjusted chance level on those rows was \(0.03530\). Its excess NLL was \(0.01037584\pm0.00047566\). The mean missing-edge bound \(0.00968457\) accounted for about 93% of that observed excess. At length 24 the wrong-head recall was \(0.01713\), near its \(0.01595\) chance level. The paired bank improvement over tying was \(0.01027427\pm0.00059582\) at length 12 and \(0.00991788\pm0.00034748\) at length 24.
- Untied gradient routing raised the initial recalls from \((0.0777,0.0829)\) to \((0.1490,0.1622)\) at length 12. Excess NLL remained \(0.01930138\pm0.00105672\). Gradient-tied recall was \((0.0740,0.0775)\) with excess \(0.01992866\pm0.00054185\). The missing-edge bounds were \(0.01665636\) and \(0.01851373\), respectively.
- Across configurations, the largest relative reconstruction error in either direction was \(1.43\times10^{-6}\) at length 12 and \(2.52\times10^{-6}\) at length 24. The worst mean absolute logdet cancellation was \(8.15\times10^{-6}\) and \(2.47\times10^{-5}\), respectively.

The pairwise comparison establishes a density advantage for distinct routes in this controlled task when the correct routes are given or selected from a small bank. Success of the two-head construction and density fitting follows from supported per-head route recovery. End-to-end gradient discovery from a shared unknown initialization remains partial at this budget. [Run settings](../experiments/results/stage_e_heads_v1/config.json) · [Raw runs](../experiments/results/stage_e_heads_v1/runs.jsonl) · [Summary](../experiments/results/stage_e_heads_v1/summary.json)

## Reproduction and interpretation

Run with the workspace Python 3.11 environment using:

~~~powershell
python -m experiments.stage_e_heads
~~~

The run writes seeded settings and a resumable JSONL in the experiment output directory. Three seeds are fixed before the run. The bank tests constrained route selection from a known set of feature planes. Only the two gradient controls test learning continuous weighting parameters from unknown initial routes. This experiment targets route specialization in a small synthetic task whose factorized structure is known. It does not measure learned head specialization on image benchmarks or unconstrained routing discovery.

[Experiment](../experiments/stage_e_heads.py) · [Shared fitting protocol](../experiments/stage_e_relative.py) · [Independent dense teacher](../src/evaluators/sorted_teacher.py)
