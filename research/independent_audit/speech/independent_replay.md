# Sealed speech likelihood replay

The isolated-pair flow lost to attention affine coupling in every registered comparison. Across all 2,198 eligible held utterances, its three routing stages activated **zero edges** in both seeds and both budgets. At 200 updates, every tensor in each fitted isolated-pair model was identical to its independently trained bypass counterpart. The branch incurred measurable compute cost even with no routed payload. [Prespecified protocol](protocol.md) · [Independent replay and per-digit scores](independent_replay.json)

| Budget | Seed | Isolated NLL | Retrained bypass NLL | Coupling NLL | Isolated minus coupling |
|---|---:|---:|---:|---:|---:|
| 200 updates | 317 | 1.144350 | 1.144350 | 1.112041 | +0.032309 |
| 200 updates | 719 | 1.141844 | 1.141844 | 1.103689 | +0.038155 |
| Eight seconds | 317 | 1.126518 | 1.088776 | 1.056631 | +0.069887 |
| Eight seconds | 719 | 1.126200 | 1.088887 | 1.058751 | +0.067448 |

Values are nats per retained raw MFCC coefficient. A training-fitted diagonal Gaussian scored 1.256473. Coupling led on every digit for both wall-time fits and on nine of ten digits for each fixed-update fit. At fixed updates digit 4 favored the isolated flow by 0.021232 and 0.000118 in the two seeds. This study includes one central eight-frame window per qualifying recording and 22 held speakers according to the release. Individual speaker identifiers were unavailable for clustered uncertainty estimation. [Source and acquisition record](source_metadata.json) · [UCI release](https://doi.org/10.24432/C52C9Q)

## What was checked

Before opening the held coefficient file, the replay verified every checkpoint hash, the calibration hash and the six sealed source/protocol hashes. A separate byte-line parser counted 6,600 training and 2,200 held utterances. One training and two held utterances fell below eight frames, all from digit 5. The independently prepared training windows matched the sealed tensor SHA-256. Population calibration pooled all retained training windows and frames per feature. Center and scale differed from the saved values by at most \(5.56\,10^{-17}\) and \(7.55\,10^{-15}\). The raw-coordinate correction was \(-0.161421250\) nats per coefficient. [Training seal](train_seal.json)

The numerical reference used NumPy equations for the isolating gates, hyperbolic chart and volume updates, signed bilateral rotations, softmax coupling, orthogonal mixers and final affine shell. It read the saved parameters directly. The largest discrepancy from the published per-window ledger across all twelve full fit scores was \(1.56\,10^{-14}\) nats per coefficient. The fixed-weight rotation bypass also matched, giving exactly zero average NLL change on every full fit. At one and three tokens the complete FP64 Jacobian log determinants from autograd matched analytic forward and inverse values to \(3.11\,10^{-15}\). Forward/inverse and independently sampled inverse/forward state errors were below \(1.39\,10^{-15}\). These checks cover saved full-model weights, including their common shell and finite-precision mixer values. [Executable reference](independent_replay.py)

The same reference evaluated all 6,599 eligible **training** utterances at each original seed initialization and each sealed full fit. Every stage had zero positive pair rotations at all six endpoints. The four learned query/key weights per block remained bit-identical to their original values across all four full fits. Full and bypass training yield identical end states under matched updates. The endpoints establish a concrete failure to activate the specified mechanism on this representation and these seeds. An archive of every intermediate optimizer state was unavailable.

## Resource measurements

Each arm has 276 allocated scalar parameters. The bypass structurally disconnects twelve query and key coefficients, leaving 264 coefficients on active computation paths. The original eight-second runs completed 286/265 full updates, 701/598 bypass updates and 1,687/1,229 coupling updates for seeds 317/719. The compute spent evaluating the inactive full branch therefore reduces the number of likelihood updates it can take at equal elapsed time. [Original runs and checkpoint hashes](train_seal.json)

| Arm | FP32 forward ms | FP32 inverse ms | Forward peak extra bytes | Inverse peak extra bytes | Loss and backward peak extra bytes |
|---|---:|---:|---:|---:|---:|
| Isolated | 9.36–10.58 | 8.81–10.36 | 143,764 | 145,684 | 1,615,792 |
| Bypass | 3.29–4.82 | 3.57–6.26 | 127,252 | 123,156 | 747,208 |
| Coupling | 1.37–1.67 | 1.54–1.78 | 76,036 | 64,004 | 211,124 |

Timings are ranges of fit-level medians. Each direction used 4 warmups and 21 timed repetitions at 32 sequences of 8 frames on one CPU thread. The memory figures come from separate PyTorch profiler traces. Peak extra bytes measure increases in live tracked CPU tensor allocation above the start of that trace. The loss and backward comparison used the 200-update seed-317 fits on the same first 32 training windows and performed no optimizer step. Training-process peaks over the original entire wall intervals were unrecorded. Allocator caches, profiler overhead, optimizer state and native workspace may affect total process memory. [Raw timing, storage and environment record](independent_replay.json)

Run `python -m research.independent_audit.speech.independent_replay` from the repository root in the registered environment with the UCI files in the local cache, the sealed weights present and the held scorer ledger available. [Portable weights](weights.zip) · [Per-window ledger](scores.npz)
