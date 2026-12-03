# Independent replay of the archived digit fits

The attention affine coupling achieved the lowest held-out negative log likelihood in all four comparisons. Its margin over the moving-address Matérn model ranged from 0.00370 to 0.03143 nats/pixel. This conclusion survives independent reconstruction of the split and density evaluation, including a common rotation determinant correction discovered in the replay. The preregistered natural-image advancement gate failed at both budgets in both seeds. [Protocol](../protocol.md) · [Archived fits](../digit_results.json) · [Replay data](digit_replay_results.json)

| Seed | Budget | Matérn NLL | Coupling NLL | Matérn minus coupling | Completed updates, Matérn / coupling |
|---:|---|---:|---:|---:|---:|
| 317 | 160 updates | 2.320824 | 2.304383 | +0.016441 | 160 / 160 |
| 719 | 160 updates | 2.310851 | 2.296407 | +0.014444 | 160 / 160 |
| 317 | 6 seconds | 2.313695 | 2.282269 | +0.031426 | 216 / 661 |
| 719 | 6 seconds | 2.274889 | 2.271194 | +0.003696 | 444 / 1096 |

Both equal-time fits for seed 719 completed substantially more updates than the corresponding seed-317 fits. The stored wall clock budgets are approximate to the last completed update. Seed differences combine optimization variation and machine throughput. Each control uses the same held images, jitter and fixed rotations. The development sample and possible writer overlap limit any population inference.

## Independent values and inverse

For all sixteen archived fits we regenerated the train/test permutation and evaluation jitter, confirmed both stored SHA-256 digests and computed training means, variances, continuous pixel correction and Gaussian energy independently. Evaluation included 540 held images and 540 independently drawn output states. The NumPy FP64 Matérn implementation analytically eliminates the lower bank and solves an eight-by-eight positive-definite system. Its log determinant comes from the eight singular values of the normalized cross affinity. The archive uses a sixteen-by-sixteen block system and two full log determinants. The independent scorer recovered every stored mean NLL within \(4.61\times10^{-7}\) nats/pixel and every stored per-image NLL within \(3.40\times10^{-6}\) nats/pixel.

**Shared rotation correction.** The regenerated FP32 QR buffers \(Q_j\), when interpreted as stored real numbers, satisfy \(\max_j\|Q_j^\top Q_j-I\|_{\max}=3.953\times10^{-7}\). The archive treated their transposes as inverses and omitted the small determinant. The missing forward term across the eight rows and three rotations is \(8\sum_j\log|\det Q_j|=-3.69180172255\times10^{-6}\) nats/image. Adding it increases every NLL by \(5.76844\times10^{-8}\) nats/pixel and leaves pairwise differences unchanged. For one held example per fitted model, the maximum discrepancy between the full 64-by-64 autograd determinant and the independently corrected formula was \(3.51\times10^{-14}\). With the historical transposes the worst independent FP64 round-trip residual was \(4.731\times10^{-5}\) over the held states and \(4.524\times10^{-6}\) over independently sampled target states. Replacing just the transposes by actual inverses of those rounded matrices reduced both maxima to at most \(1.96\times10^{-14}\). The archive stores learned parameters, with the fixed buffers regenerated from their original Torch seed.

## Batch-32 CPU costs

One CPU thread, Windows Intel Family 6 Model 154, PyTorch 2.11.0+cu130 using CPU tensors. Each direction was warmed eight times per checkpoint, then measured 41 times under no-grad with alternating direction order. The table gives the median of the four checkpoint medians for that model. Values reflect the archived dense small-token implementation. CPU scheduling, current process load and backend can affect timings. The archive contains the original per-fit timing observations.

| Model | Stored parameters | Forward ms | Inverse ms | Peak tensor bytes | Additional step peak bytes |
|---|---:|---:|---:|---:|---:|
| Moving-address Matérn | 203 | 3.637 | 3.735 | 940,564 | 929,084 |
| Constant-address Matérn | 203 | 3.464 | 3.611 | 940,564 | 929,084 |
| Attention affine coupling | 203 | 0.924 | 0.992 | 153,148 | 141,704 |
| Affine shell | 128 | 0.112 | 0.146 | 60,052 | 49,544 |

The memory profile uses timestamps and signed bytes of individual CPU allocator events from the exact archived loss, backward and Adam step, after Adam moments are initialized and gradients cleared. Both equal-update checkpoints gave identical peaks for each arm. The total includes persistent parameters, buffers, optimizer tensors, batch and correction. The incremental peak measures additional live tensor storage above that baseline. Sampling the input minibatch, the dataset, profiler bookkeeping, Python objects and allocations outside the PyTorch CPU tensor allocator are excluded. This is a training tensor peak for one batch at eight tokens, rather than a process or accelerator memory measurement.

Storing the same parameter count does not equalize the constant-address arm's effective dimension. Its four address weights per block multiply zero and a common shift of its two address biases cancels. At fixed length the remaining difference determines just a scalar multiple of the all-ones affinity after degree normalization. Multiplying both gains by that scalar absorbs it locally. Therefore the six address parameters per block give no additional functional dimension over the two free gains at this length. Across lengths the normalization can make that final scalar distinguishable. Moving-address Matérn retains a redundant common bias shift per block. The bilinear coupling score retains a reciprocal query/key rescaling symmetry. These are upper-bound observations about effective dimension, rather than measured parameter-Jacobian ranks.

Run the following command from the repository root in the specified Python environment. The replay has a frozen copy of the historical digit wrapper so that subsequent corrections to the trainable wrapper do not silently change the reference comparison.

~~~powershell
& 'C:\Users\diego\anaconda3\envs\python311\python.exe' -m research.independent_audit.retrieval.digit_replay
~~~
