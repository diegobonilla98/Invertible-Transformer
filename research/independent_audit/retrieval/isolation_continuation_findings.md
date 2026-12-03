# Smooth supervision makes the compact routing layer trainable on the signed-swap task

With the same three random starts, examples and 240 updates per arm, 180 steps of smooth payload retrieval followed by 60 steps of training the exact rotation passed the registered criterion for every seed and both lengths. Direct training of the exact rotation left roughly 99% of identity error. The intervention changes the training computation without adding address information to the learner. Inference and the last 60 updates use the original exact isolated-pair rotation. [Frozen protocol](isolation_continuation_protocol.md) · [Run-level results](isolation_continuation_results.json)

The learner saw bank roles, raw six-dimensional token addresses, eight-dimensional payloads and paired target output vectors. The simulator used a permutation to generate the targets and withheld it from both objectives. The two arms started from identical unrestricted linear address projections. The smooth objective used row and column softmax of negative square-root distance to transport signed vectors; the compact objective used the production rotation. Adam moments carried across the switch.

| Bank length | Seed | Smooth map error at 180 | Hard forward immediately at switch | Hard forward at 240 | Hard inverse at 240 | Direct hard forward at 240 | Direct hard inverse at 240 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 31 | 0.000097 | 0.03047 | 0.000122 | 0.000139 | 0.98507 | 0.98520 |
| 4 | 47 | 0.000452 | 0.18950 | 0.000202 | 0.000185 | 0.98467 | 0.98189 |
| 4 | 59 | 0.003121 | 0.16158 | 0.000026 | 0.000027 | 0.99061 | 0.99248 |
| 8 | 31 | 0.000256 | 0.03107 | 0.000159 | 0.000157 | 0.99357 | 0.99561 |
| 8 | 47 | 0.001165 | 0.17881 | 0.000226 | 0.000248 | 0.99271 | 0.99382 |
| 8 | 59 | 0.007553 | 0.17413 | 0.000080 | 0.000088 | 0.99338 | 0.99437 |

Map errors are squared errors relative to identity. The hard inverse uses independent held target payloads. At step 180 every continuation fit achieved 100% smooth top-1 matching in both directions at both lengths. Hard inverse errors at that instant were 0.02946, 0.19180, 0.16084 at four and 0.03004, 0.17915, 0.17549 at eight, in seed order. Thus getting the donor order right already sufficed for the smooth attention surrogate but left considerable error in the angle of the compact rotation. Optimizing that rotation with the same examples and no new address labels resolved most of this error. The compact model learned to execute a known supervised permutation family on a bounded discrete-slot distribution. This does not establish smooth-to-compact transfer for unlabeled likelihood data or unstructured natural addresses.

Both arms consumed exactly 7,680 paired training examples. For seeds 31, 47, 59, continuation training took 0.707, 0.491 and 0.429 CPU wall seconds, respectively, and direct training took 1.001, 0.838 and 0.878. The results are update-matched. The preselected random order happened to run continuation first in all three pairs, making speed comparisons particularly fragile. No held score affected training, stopping or switching.

The implementation audit rewrote the quintic guard evaluation for numerical stability between the initial cold-start study and this experiment. Both arms here used the same updated guard. The original signed-swap results are preserved separately. An additional replay of its nine fits with the updated implementation checks this change across the original initializations. [Original records](isolation_learning_results.json) · [Updated guard replay](isolation_learning_stable_gate_replay.json)

The three archived final readouts can be loaded into the production moving, volume-changing flow. Replaying training recovered all previously recorded evaluation values at steps 180 and 240 exactly. With the chart, address gain and volume gain zeroed, the embedded model's FP64 held teacher errors agreed with the original FP32 errors within 2.01e−9. With these additional parameters set to reproducible nonzero values, each seed was checked in both directions on independent 56-dimensional states. Both pairs were active with partial angles on every fixture. The largest FP64 round-trip and ambient determinant discrepancies were 2.50e−15 and 2.45e−15, respectively. Raw addresses moved by at least 0.273 in maximum coordinate change on each fixture. These nonzero chart and volume parameters were assigned for the integration test. Only the stored query and key directions were optimized on the supervised transfer task. [Trained readouts](isolation_continuation_readouts.json) · [Integration checks](isolation_trained_flow_results.json)

~~~powershell
& 'C:\Users\diego\anaconda3\envs\python311\python.exe' -m research.independent_audit.retrieval.isolation_continuation
& 'C:\Users\diego\anaconda3\envs\python311\python.exe' -m research.independent_audit.retrieval.isolation_trained_flow
~~~
