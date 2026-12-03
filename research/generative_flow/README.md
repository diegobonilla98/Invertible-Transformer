# Generative flow training

The six-block MNIST Gram flow trained by ordinary maximum likelihood and generates digit-like samples from standard Gaussian noise. Many outputs still have broken strokes and speckles. The sealed 2,000-update model scored **1.51205 bits per dimension** on 2,048 official MNIST test images. Validation improved from 1.509 at update 2,000 to 1.472 at 3,500 and **1.464 at 5,000**, while the fixed-seed grid changed only modestly. The principal CIFAR-10 runs use three 12-block flows and a common exact feature shell. They generate 32-by-32 RGB images, currently mostly textures. No stage is selected by sample appearance.

## Matched CIFAR-10 results

The CIFAR validation split consists of 2,048 examples removed from the official training file. Checkpoint scores below use the same fixed 1,024-image validation subset and one common dequantization draw.

| CIFAR-10 arm | Parameters | 1,000 updates | 2,500 updates | 5,000 updates | 5,000-update test |
|---|---:|---:|---:|---:|---:|
| Gram, 12 blocks | 206,148 | 5.107 | 4.945 | 4.825 | 4.818 |
| Directional, 12 blocks | 206,148 | 5.200 | 5.035 | 4.868 | 4.863 |
| Attention coupling, 12 blocks | 209,808 | 4.956 | 4.890 | 4.850 | 4.854 |
| Gram, three blocks | 51,825 | 5.306 | 5.238 | — | — |
| Gram, position-only, 12 blocks | 206,148 | 5.161 | 4.944 | 4.840 | — |

Coupling leads the approximately 200K-parameter comparison through 2,500 updates. Gram takes the lead at 5,000 by 0.025 validation bits per dimension and 0.037 on the fresh official test slice. The paired image-level standard error of the test difference is 0.0043 bpd. The deeper Gram model improved by 0.200 bits per dimension over the shallow version at 1,000 updates and by 0.293 at 2,500. These two capacities differ in depth and parameter count. The shallow run uses CPU FP32 and the three primary deep runs use GPU FP32. Every arm receives the same training samples and optimizer settings at equal counts. These results use one training seed per arm. All three primary runs met the predeclared validation and inverse-closure criteria for continuation to 10,000 updates. [Checkpoint records](milestones.json) · [Continuation gate](cifar_continuation_gate.json) · [Sealed test results](cifar_005000_scores.json) · [Paired test differences](cifar_paired_test.json)

Gram content routing improved mean validation NLL by 0.054 bpd at 1,000 updates and 0.015 at 5,000 versus the independently retrained position-only model. The models were within 0.002 by 2,500. The control resumed on GPU FP32 after update 2,500 on CPU FP32 and is outside the three-arm official test seal. On 256 held validation examples, mismatching the learned Gram routing context worsened the fixed-weight score by 0.257 bpd at 1,000 updates, 0.171 at 2,500, and 0.112 at 5,000. At update 5,000 the median largest singular value for the first-block signed payload probe from the far corner to the top half of the tokens was 0.0017 for Gram and 0.0031 for directional. Neither had any modes above 0.05 in this probe. The diagnostic uses eight images and a single donor location. It establishes weak long-range propagation for that probe. [Paired routing diagnostic](paired_validation.json) · [Payload probe and sample statistics](milestones.json)

The fixed-seed CIFAR samples are more structured than the shared calibration alone, but objects remain poorly resolved. Per-pixel channel correlations for generated Gram and directional images are already substantial, so simple RGB independence is not an adequate explanation for the remaining appearance gap. A 256-image diagnostic found horizontal neighbor RMSE about 0.122 for the deep attention models at 1,000 updates and 0.094 for real validation images in unit pixel coordinates. Coupling was around 0.103. These summaries measure low-level image statistics, with object structure a separate gap.

The continuation reached 4.787 bpd for Gram at 7,500 updates. The fixed-seed grid still consists mainly of textures. The matched continuation runs queue each arm to 10,000 updates, so the 7,500 result is an individual trajectory point.

The confirmation cohort uses 2,048 official CIFAR-10 test images, excludes both historical test subsets used for development, and scores the sealed weights with one common uniform dequantization draw. Flow++ reported 3.08 test bits per dimension on CIFAR-10 with variational dequantization and a different architecture and training budget. The present scores are substantially higher. FID and KID remain pending. The prepared protocol uses 50,000 generated Gaussian samples, 50,000 official training reference images, Inception features, and 100 KID subsets of size 1,000 when a mature checkpoint is available. [Flow++ primary report](https://proceedings.mlr.press/v97/ho19a.html) · [Inception metric implementation](image_metrics.py) · [torch-fidelity protocol](https://torch-fidelity.readthedocs.io/en/latest/usage_api.html)

The previous directional study reports per-dimension NLL in natural logarithms. Its strongest dense Gram result of 3.47977 nats per dimension converts to 5.020 bpd. The current 4.818-bpd test checkpoint uses a different preprocessing shell, cohort, fit length, and capacity. The three-block Gram run above shares the current preprocessing and validation cohort, so it supplies the within-campaign capacity comparison. [Previous prospective results](../directional_attention/README.md#prospective-natural-comparison) · [Previous NLL implementation](../attention_discovery/cifar_fit.py)

## Numerical and training notes

The CIFAR shell is held fixed across arms. Its density includes dequantization, a logit on the open pixel interval, a fixed invertible separable frequency transform, and training-only affine calibration. The transformations are independent of test pixels. The deep attention blocks keep their recoverable charts and dense token operators. Shared feature permutations and occasional rational-quadratic splines supply inter-block mixing and scalar shape changes. Ordinary gradients train the likelihood end to end. At 5,000 updates the three primary runs close independent Gaussian latent round trips within 4.2e-6 relative max error and fresh test image round trips within 4.2e-4 raw pixel units in FP32. Maximum absolute forward and inverse log-determinant cancellation is 0.00342 nats per image across the three runs.

The MNIST linear and logit preprocessing trials produced noisy samples. A training-only histogram Gaussian chart with covariance calibration made the 2,000-update sanity model materially better on likelihood and supplied more readable digit silhouettes. Resuming the same model and objective to 5,000 brought a further validation gain. The first implementation of its upper tail could round back to the endpoint and produce a nonfinite validation cycle statistic. The mantissa-stable survival route fixes the monitored cases and allowed optimizer resumption from step 400. FP64 replay records the remaining finite-precision error near the pixel boundary, separate from a real-arithmetic inverse claim. The sealed MNIST checkpoint includes no reference images. [Independent FP64 replay](fp64_replay.json) · [MNIST official test slice](mnist_002000_scores.json)

## Download and use

Download from the [checkpoint release](https://github.com/diegobonilla98/Invertible-Transformer/releases/tag/generative-checkpoints-v1). Weights and calibration are release assets. Raw image caches and rendered grids are excluded from Git. The release includes the MNIST Gram model and multiple matched CIFAR milestones. The checksum manifests and GitHub asset digests identify the exact bytes. Downloaded MNIST and CIFAR Gram weights were checked by regenerating Gaussian samples on CPU.

From the repository root, the default command downloads the MNIST checkpoint with its pinned SHA-256 and writes one uncurated grid using CPU. The tested Python 3.11 environment uses PyTorch 2.11.0, NumPy 1.26.4, Pillow 11.3.0, PyArrow 24.0.0, and Matplotlib 3.9.4 for learning curves. Training used the CUDA 13.0 PyTorch build for the primary runs.

~~~~powershell
$python = 'C:/Users/diego/anaconda3/envs/python311/python.exe'
& $python -m research.generative_flow.interface
~~~~

In [interface.py](interface.py), set MODE to generate, evaluate, encode, decode, or interpolate. Select a checkpoint and its matching hash. Set INPUT_IMAGES to two images for interpolation, or to a collection of exact-size images for encoding. The default destination is tmp/generative_flow/interface. Generation and interpolation always use the checkpoint's learned inverse.

For training, use [train.py](train.py) for the direct IDE runner, [campaign.py](campaign.py) for the matched CIFAR schedule, and [scaling.py](scaling.py) for the three-block reference. [arm_train.py](arm_train.py) resumes an individual run from its last checkpoint. Use one worker per named checkpoint folder. [ablation.py](ablation.py) trains the position-only Gram control at the 2,500-update gate. [advance.py](advance.py) extends all matched runs to 10,000 if validation still improves and closure stays within the stated bounds. [cifar_confirmation.py](cifar_confirmation.py) seals the three 5,000-update models before running the new official test slice. Regular checkpoints store both model-only files and an optimizer/RNG recovery file. Generated and fixed-latent grids, reconstructions and interpolations appear under the run's samples folder. [diagnostics.py](diagnostics.py) collects the latest numerical records and plots the validation and training curves. The branch contains code, results and reproducibility information.

Protocols, the quantitative continuation gate and prior work are in [protocol.md](protocol.md).
