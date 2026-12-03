# Exact exchange and inaccessible address directions

The compact isolated-pair rotation executed an exact signed permutation when supplied the true scalar projections. From random unit directions, ordinary paired map supervision left the learned transport close to identity at both lengths. A moment initializer using 1,024 separate training address sets recovered a region from which the same optimizer learned the map. All evaluations use 512 held examples per length. Inverse error uses separately drawn target payloads. Both errors are squared errors divided by the corresponding identity error. [Frozen protocol](isolation_learning_protocol.md) · [Run-level results](isolation_learning_results.json)

| Initialization | Seed | Forward at 4 | Forward at 8 | Inverse at 8 | Exactly zero-gradient training batches |
|---|---:|---:|---:|---:|---:|
| Random unit | 31 | 0.98661 | 0.99338 | 0.99320 | 0/240 |
| Random unit | 47 | 0.98468 | 0.99468 | 0.99610 | 0/240 |
| Random unit | 59 | 0.98901 | 0.99635 | 0.99700 | 0/240 |
| Bank-mean moments | 31 | 3.85e−8 | 2.30e−8 | 2.22e−8 | 2/240 |
| Bank-mean moments | 47 | 8.38e−8 | 7.83e−8 | 8.69e−8 | 1/240 |
| Bank-mean moments | 59 | 1.39e−7 | 7.70e−8 | 7.47e−8 | 0/240 |
| Random scaled to 0.001 | 31, 47, 59 separately | 1.00000 | 1.00000 | 1.00000 | 240/240 each |
| Known projections | Oracle | 0 | 0 | 0 | — |

For the true projections the matched addresses are at distance at most 0.16, less than the full-angle radius of 0.25. Incorrect pairs and distinct tokens within a bank have distance at least 5.84. Even with eight tokens the crowd mass is at most \(7\exp(-\sqrt{1+5.84^2})<0.04\), so the within-bank isolation multiplier equals one. The pair payload energy is at most \(16(0.45)^2=3.24<9\). The oracle angle is therefore exactly π/2 on the correct pair and zero on all others. The independent gather teacher and production primitive agree bit-for-bit on both test directions, including the inverse compositions. This is a bounded-input property.

The scaled-start failure holds on an open set. Every address feature has norm bounded by \(B=\sqrt{6}(21.08)\). At a readout of norm at most 0.001 any within-bank scalar difference is at most \(2B(0.001)<0.104\). One other token already contributes at least \(\exp(-\sqrt{1+0.104^2})>0.36\) to crowd mass, exceeding the hard-off boundary of 0.09. Strict slack gives an open neighborhood where each isolation weight, every output displacement and all map-supervision gradients with respect to the readouts vanish identically. Every collapsed fit had zero gradient for every minibatch. The random-unit fits exhibited a different failure. Their first gradient norms were 0.054–0.170 and every minibatch gave a nonzero gradient. At transfer they nevertheless left 91.5–92.2% of token payloads exactly unchanged.

Moment initialization exploits the shared choice of occupied centers at training length four. Only the hidden coordinates of the two bank means share a population covariance. Extracting the leading cross-covariance singular vectors estimates a direction up to a shared sign. It uses no payloads, teacher outputs or token correspondences, but does use paired banks and this specific sampling law. Initial normalized forward errors for these three warm models were 0.418–0.645. The subsequent fits used the identical paired training objective and batches as their random-start counterparts. These comparisons separate an exactly flat regime, ineffective nonzero gradients and a successful informed initialization for the same representable map. They do not determine whether natural data contain a comparable moment signal or whether the ordinary initialization would eventually recover with another optimization budget.

~~~powershell
& 'C:\Users\diego\anaconda3\envs\python311\python.exe' -m research.independent_audit.retrieval.isolation_learning
~~~
