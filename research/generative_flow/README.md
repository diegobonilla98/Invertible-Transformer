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

The three primary runs completed 10,000 updates. On the common validation set, Gram scored **4.769 bpd**, directional **4.783**, and coupling **4.818**. All three use the same fixed dequantization draw, preprocessing and budget. Gram improved by 0.0184 bpd from 7,500 to 10,000, compared with 0.0380 in the preceding interval. Its fixed-seed grid still consists mainly of textures. At 10,000 its FP32 relative Gaussian-latent closure error was 4.36e-6 and the maximum log-determinant cycle error was 0.00538 nats per image. The official CIFAR test remains sealed at 5,000. [Paired validation](paired_validation.json) · [10,000-update checkpoints](https://github.com/diegobonilla98/Invertible-Transformer/releases/tag/generative-checkpoints-v1)

At that same update budget, Gram, directional and coupling scored **193.87**, **196.94** and **239.94 FID**, respectively. Their KID means were **0.1928**, **0.2007** and **0.2610**. All three were measured using 50,000 Gaussian samples and the same 50,000 official training references. The directional flow improves on the coupling reference here while Gram retains the best perceptual and validation scores among the three. Absolute sample quality remains poor. [Full-sample measurements](cifar_inception_metrics.json)

The original matched runs are continuing from 10,000 toward 25,000 updates with their saved Adam and data RNG state. Each arm finishes the same checkpoint count before the next stage begins. The checkpoints are at 12,500, 15,000, 20,000 and 25,000 updates. Model depth, batch size, learning-rate schedule, Gaussian prior, preprocessing and the train and validation splits carry over. The model tensors in the three starting optimizer snapshots matched the archived model-only weights exactly. This continuation tests whether extra optimization alone improves the reference models alongside the MNIST work. [Recorded run settings](cifar_reference_continuation.json) · [Campaign runner](campaign.py)

The first 12,500-update checkpoint, Gram, scored **4.75362 validation bpd**, down from **4.76870** at 10,000 on the same 1,024 development images and dequantization draw. The paired improvement was 0.01508 bpd with standard error 0.00048. Fixed-seed and independent Gaussian grids still show mainly textured color patches with few recognizable objects. Independent Gaussian latent reconstruction had relative error 4.45e−6 and maximum log-determinant cycle error 0.00293 nats in the FP32 training check. The directional and coupling arms are continuing to the same budget. [Development comparison](cifar_gram_development_12500.json) · [Gram checkpoint](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-12500.pt) · [Fixed Gaussian grid](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-12500-gaussian-grid.png) · [Independent Gaussian grid](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-12500-gaussian-independent.png)

The [coherence iteration](coherence_iteration.md) follows the 10,000-update checkpoints and tests a recoverable energy-conditioned scale inside dense invertible attention.

The [coarse directional trial](coarse_directional_iteration.md) compares a signed, asymmetric coarse payload factor with an equal-capacity position-only control, both starting at the fitted wavelet checkpoint.

The [joint token and feature trial](coarse_joint_iteration.md) measures signed transport between different channels in different tokens and includes the released 4,000-update content checkpoint with two uncurated Gaussian grids.

The [cross-band rotation trial](band_rotation_iteration.md) opens a signed payload path between frequency bands before wavelet factorization and compares it with matched rotations confined to the detail coefficients.

The [dense coarse-band trial](coarse_band_attention_iteration.md) applies alternating row and column attention to the actual middle and top bands before affine calibration. It follows a [decoder-aligned diagnosis](mnist_band_coordination.md) of where recognizable digit structure is lost.

The [orthogonal directional trial](coarse_band_orientation_iteration.md) adds a norm-preserving Cayley factor to the wider coarse-band stack and compares content and position routing in that new factor.

The confirmation cohort uses 2,048 official CIFAR-10 test images, excludes both historical test subsets used for development, and scores the sealed weights with one common uniform dequantization draw. Flow++ reported 3.08 test bits per dimension on CIFAR-10 with variational dequantization and a different architecture and training budget. The present scores are substantially higher. The full-sample perceptual protocol uses 50,000 generated Gaussian samples, 50,000 official training reference images, packaged Inception features, and 100 KID subsets of size 1,000. [Measured FID and KID](cifar_inception_metrics.json) · [Flow++ primary report](https://proceedings.mlr.press/v97/ho19a.html) · [Inception metric implementation](image_metrics.py) · [torch-fidelity protocol](https://torch-fidelity.readthedocs.io/en/latest/usage_api.html)

The previous directional study reports per-dimension NLL in natural logarithms. Its strongest dense Gram result of 3.47977 nats per dimension converts to 5.020 bpd. The current 4.818-bpd test checkpoint uses a different preprocessing shell, cohort, fit length, and capacity. The three-block Gram run above shares the current preprocessing and validation cohort, so it supplies the within-campaign capacity comparison. [Previous prospective results](../directional_attention/README.md#prospective-natural-comparison) · [Previous NLL implementation](../attention_discovery/cifar_fit.py)

## Numerical and training notes

The CIFAR shell is held fixed across arms. Its density includes dequantization, a logit on the open pixel interval, a fixed invertible separable frequency transform, and training-only affine calibration. The transformations are independent of test pixels. The deep attention blocks keep their recoverable charts and dense token operators. Shared feature permutations and occasional rational-quadratic splines supply inter-block mixing and scalar shape changes. Ordinary gradients train the likelihood end to end. At 5,000 updates the three primary runs close independent Gaussian latent round trips within 4.2e-6 relative max error and fresh test image round trips within 4.2e-4 raw pixel units in FP32. Maximum absolute forward and inverse log-determinant cancellation is 0.00342 nats per image across the three runs.

The MNIST linear and logit preprocessing trials produced noisy samples. A training-only histogram Gaussian chart with covariance calibration made the 2,000-update sanity model materially better on likelihood and supplied more readable digit silhouettes. Resuming the same model and objective to 5,000 brought a further validation gain. The first implementation of its upper tail could round back to the endpoint and produce a nonfinite validation cycle statistic. The mantissa-stable survival route fixes the monitored cases and allowed optimizer resumption from step 400. FP64 replay records the remaining finite-precision error near the pixel boundary, separate from a real-arithmetic inverse claim. The sealed MNIST checkpoint includes no reference images. [Independent FP64 replay](fp64_replay.json) · [MNIST official test slice](mnist_002000_scores.json)

## Download and use

Download from the [checkpoint release](https://github.com/diegobonilla98/Invertible-Transformer/releases/tag/generative-checkpoints-v1). Weights and calibration are release assets. Raw image caches and rendered grids are excluded from Git. The release includes the MNIST Gram model and multiple matched CIFAR milestones. The checksum manifests and GitHub asset digests identify the exact bytes. Downloaded MNIST and CIFAR Gram weights were checked by regenerating Gaussian samples on CPU.

The CIFAR Gram 12,500-update model-only checkpoint has SHA-256 `a592f98f19038093c354d9246f6fcaada8406c47b70c6b6e2017bdef95139fa5`. The default FP32 CPU interface reproduced the fixed grid byte for byte from the downloaded weights with seed 550702. The independent grid uses seed 582600. [CIFAR Gram checkpoint](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-gram-dense-12500.pt)

The release also contains the CIFAR wavelet checkpoint with its fixed joint coarse covariance calibration. Set these variables in `interface.py` to generate the published grid on CPU. [Calibration measurements and verification](pyramid_iteration.md#portable-calibrated-checkpoint) · [Checkpoint](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-wavelet-5000-coarse-covariance.pt)

```python
CHECKPOINT=RUNS/"cifar_gram_d18_s612_logit_pyramid_coarse_affine_jitter_calibration"/"005000.pt"
DOWNLOAD_URL="https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/cifar-wavelet-5000-coarse-covariance.pt"
EXPECTED_SHA256="f0c21b94d055272b0d520b9ce9ffa65cfde8206c33bb3f0333bc953e3e457414"
SEED=942303
```

The MNIST wavelet checkpoint with its two-band covariance can be loaded in the same interface. Use the published SHA-256 `b8d99d28a2c04c1450ef13f5a9c8a66bf82c7a1f06096bb6fa74d5bf5fc7ac25` and seed `942303` to reproduce its grid. [MNIST checkpoint](https://github.com/diegobonilla98/Invertible-Transformer/releases/download/generative-checkpoints-v1/mnist-wavelet-5000-band-covariance.pt) · [Calibration and verification](coarse_read_iteration.md#portable-joint-band-baseline)

From the repository root, the default command downloads the MNIST checkpoint with its pinned SHA-256 and writes one uncurated grid using CPU. The tested Python 3.11 environment uses PyTorch 2.11.0, NumPy 1.26.4, Pillow 11.3.0, PyArrow 24.0.0, and Matplotlib 3.9.4 for learning curves. Training used the CUDA 13.0 PyTorch build for the primary runs.

~~~~powershell
$python = 'C:/Users/diego/anaconda3/envs/python311/python.exe'
& $python -m research.generative_flow.interface
~~~~

In [interface.py](interface.py), set MODE to generate, evaluate, encode, decode, or interpolate. Select a checkpoint and its matching hash. Set INPUT_IMAGES to two images for interpolation, or to a collection of exact-size images for encoding. The default destination is tmp/generative_flow/interface. Generation and interpolation always use the checkpoint's learned inverse. The published CPU grids use `DTYPE=torch.float32`. Set `DTYPE=torch.float64` for higher-precision inverse and likelihood evaluation. Extremely bright generated pixels can still lose information when their finite-precision intensities are re-encoded.

For training, use [train.py](train.py) for the direct IDE runner, [campaign.py](campaign.py) for the matched CIFAR schedule, and [scaling.py](scaling.py) for the three-block reference. [arm_train.py](arm_train.py) resumes an individual run from its last checkpoint. Use one worker per named checkpoint folder. [ablation.py](ablation.py) trains the position-only Gram control at the 2,500-update gate. [advance.py](advance.py) extends all matched runs to 10,000 if validation still improves and closure stays within the stated bounds. [cifar_confirmation.py](cifar_confirmation.py) seals the three 5,000-update models before running the new official test slice. Regular checkpoints store both model-only files and an optimizer/RNG recovery file. Generated and fixed-latent grids, reconstructions and interpolations appear under the run's samples folder. [diagnostics.py](diagnostics.py) collects the latest numerical records and plots the validation and training curves. The branch contains code, results and reproducibility information.

To reproduce the matched CIFAR continuation from saved training state, set `RESUME_AT=10000`, `FIRST_TRANCHE=25000` and `MILESTONES=BOUNDARIES=(12500,15000,20000,25000)` in [campaign.py](campaign.py). Use a `RUNS` directory with a `latest.pt` training snapshot in each original arm directory. For a fresh replication, train the original schedule to 10,000 first. The released model-only checkpoints load directly in the sample interface.

Protocols, the quantitative continuation gate and prior work are in [protocol.md](protocol.md).
