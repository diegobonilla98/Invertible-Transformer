# Learning hidden scalar addresses in the stable slot router

All three random starts learned both hidden address projections from paired supervision. They trained on four occupied slots and identified the correct donor for every recipient on 512 new examples with all eight slots occupied. Eight-dimensional payloads and unrelated six-dimensional address bases were supplied to the model. The slot positions, feature split, bank roles, reach and sequence of shears were known. The five distractor coordinates in each address have the same marginal law as the target coordinate. [Frozen protocol](slot_learning_protocol.md) · [Raw results](slot_learning_results.json)

| Model | Forward error, four slots | Forward error, eight slots | Inverse error, eight slots | Matching, eight slots |
|---|---:|---:|---:|---:|
| Random-start projections | 0.0000125–0.0000387 | 0.0000247–0.0000734 | 0.0000254–0.0000764 | 100% |
| Moment-initialized projections | ≤4.19e−10 | ≤9.10e−10 | ≤9.18e−10 | 100% |
| Constant learned addresses | 0.74880 | 0.89093 | 0.89013 | 12.5% |
| Known projections | ≤1.28e−14 | ≤1.33e−14 | ≤1.31e−14 | 100% |

Errors are squared errors relative to identity, with held-out source states for the independent dense forward teacher and separately drawn target states for the independent inverse teacher. The unit direction estimates for the random starts had minimum absolute cosine 0.99955 with the correct pair and consistent joint sign. Reflection of both address axes simply reverses the order of the symmetric slot dictionary. A warm start uses cross-covariance between the two sample bank means across 1,024 separate training examples, revealing the unique common fluctuation in which slots are occupied. This information disappears when every slot is occupied. No example used to initialize the projections came from the transfer set. The production implementation and independent dense oracle agreed within 1.33e−14 in normalized squared error. The largest FP32 closure error over all models, lengths and both directions was below 3.58e−7.

The constant model achieved the same forward error from initialization to evaluation. An additional oracle computed after the registered fits bounds its achievable improvement. If every scalar address is constant within each bank, every row of the cross weight matrix is identical and every column is identical. Each of the three shears therefore adds the same displacement to all members of its receiving bank. For every example, the best possible common shift is the bank mean of the teacher's true per-token displacements. Even an oracle allowed to see the targets and choose such shifts separately per example has normalized forward error 0.74486 at four slots and 0.86881 at eight. This supplies a structural explanation independent of the constant model's initialization.

**Recovery of the teacher and recovery of a literal signed swap give different scores.** At eight slots the true nonlinear teacher's normalized squared distance to a literal signed swap was 0.00195, 0.02650 and 0.33270 at payload standard deviations 0.02, 0.35 and 1.5. Finite score separation softens the routing, and the smooth bounded value function increasingly shrinks large payloads. The paired test supports recovery of hidden scalar address directions for an aligned teacher and a known slot dictionary. Multiple learned heads and unpaired natural-data likelihood remain independent questions.

~~~powershell
& 'C:\Users\diego\anaconda3\envs\python311\python.exe' -m research.independent_audit.retrieval.slot_learning
~~~
