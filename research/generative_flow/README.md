# Generative flow training

The six-block MNIST Gram flow trained by ordinary maximum likelihood and generates digit-like samples from standard Gaussian noise. Many outputs still have broken strokes and speckles. On 2,048 selected official MNIST test images, the sealed 2,000-update model scored **1.51205 bits per dimension**. The principal CIFAR-10 runs use three 12-block flows and a common exact feature shell. They generate 32-by-32 RGB images, currently mostly textures. No stage is selected by sample appearance.

## Early matched results

The CIFAR validation split consists of 2,048 examples removed from the official training file. Checkpoint scores below use the same fixed 1,024-image validation subset and one common dequantization draw.

| CIFAR-10 arm | Parameters | 100 updates | 1,000 updates | 2,500 updates |
|---|---:|---:|---:|---:|
| Gram, 12 blocks | 206,148 | 5.642 | 5.107 | 4.945 |
| Directional, 12 blocks | 206,148 | 6.409 | 5.200 | 5.035 |
| Attention coupling, 12 blocks | 209,808 | 5.903 | 4.956 | 4.890 |
| Gram, three blocks | 51,825 | 5.995 | 5.306 | 5.238 |
| Gram, position-only, 12 blocks | 206,148 | 5.826 | 5.161 | Training |

Coupling leads the approximately 200K-parameter comparison through 2,500 updates. The deeper Gram model improved by 0.200 bits per dimension over the shallow version at 1,000 updates and by 0.293 at 2,500. These two capacities differ in depth and parameter count. The shallow run uses CPU FP32 and the deeper runs GPU FP32. Every arm receives the same training samples and optimizer settings at equal counts. The earlier approximately 49K experiment used another preprocessing and smaller validation setup, so its ranking has a different scope. [Per-checkpoint likelihood, latent and routing records](milestones.json) · [Paired likelihood comparisons](paired_validation.json)

At 1,000 updates, Gram content routing improved mean validation NLL by 0.054 bits per dimension versus the independently retrained position-only model. On 256 held validation examples, mismatching the learned Gram routing context worsened the fixed-weight score by 0.257 bits per dimension at 1,000 updates and 0.171 at 2,500. The retrained comparison measures empirical benefit. The intervention measures how sensitive one fitted model is to its own routing inputs. [Paired routing diagnostic](paired_validation.json)

The fixed-seed CIFAR samples are more structured than the shared calibration alone, but objects remain poorly resolved. Per-pixel channel correlations for generated Gram and directional images are already substantial, so simple RGB independence is not an adequate explanation for the remaining appearance gap. A 256-image diagnostic found horizontal neighbor RMSE about 0.122 for the deep attention models at 1,000 updates and 0.094 for real validation images in unit pixel coordinates. Coupling was around 0.103. These summaries measure low-level image statistics, with object structure a separate gap.

For comparison, Flow++ reported 3.08 test bits per dimension on CIFAR-10 with variational dequantization and a different architecture and training budget. The present validation scores are substantially higher. The official CIFAR confirmation cohort is reserved and excludes both historical test subsets used for model development. FID and KID have no values at this checkpoint. The prepared protocol uses 50,000 generated Gaussian samples, 50,000 official training reference images, Inception features, and 100 KID subsets of size 1,000 when a mature checkpoint is available. [Flow++ primary report](https://proceedings.mlr.press/v97/ho19a.html) · [Inception metric implementation](image_metrics.py) · [torch-fidelity protocol](https://torch-fidelity.readthedocs.io/en/latest/usage_api.html)

## Numerical and training notes

The CIFAR shell is held fixed across arms. Its density includes dequantization, a logit on the open pixel interval, a fixed invertible separable frequency transform, and training-only affine calibration. The transformations are independent of test pixels. The deep attention blocks keep their recoverable charts and dense token operators. Shared feature permutations and occasional rational-quadratic splines supply inter-block mixing and scalar shape changes. Ordinary gradients train the likelihood end to end. An early CIFAR scale test is under way before any changes to the common transform.

The MNIST linear and logit preprocessing trials produced noisy samples. A training-only histogram Gaussian chart with covariance calibration made the 2,000-update sanity model materially better on likelihood and supplied more readable digit silhouettes. This was an MNIST-specific diagnostic. The first implementation of its upper tail could round back to the endpoint and produce a nonfinite validation cycle statistic. The mantissa-stable survival route fixes the monitored cases and allowed optimizer resumption from step 400. FP64 replay records the remaining finite-precision error near the pixel boundary, separate from a real-arithmetic inverse claim. The sealed MNIST checkpoint includes no reference images. [Independent FP64 replay](fp64_replay.json) · [MNIST official test slice](mnist_002000_scores.json)

## Download and use

Download from the [checkpoint release](https://github.com/diegobonilla98/Invertible-Transformer/releases/tag/generative-checkpoints-v1). Weights and calibration are release assets. Raw image caches and rendered grids are excluded from Git. The release includes the MNIST Gram model and multiple matched CIFAR milestones. The checksum manifests and GitHub asset digests identify the exact bytes. Downloaded MNIST and CIFAR Gram weights were checked by regenerating Gaussian samples on CPU.

From the repository root, the default command downloads the MNIST checkpoint with its pinned SHA-256 and writes one uncurated grid.

~~~~powershell
$python = 'C:/Users/diego/anaconda3/envs/python311/python.exe'
& $python -m research.generative_flow.interface
~~~~

In [interface.py](interface.py), set MODE to generate, evaluate, encode, decode, or interpolate. Select a checkpoint and its matching hash. Set INPUT_IMAGES to two images for interpolation, or to a collection of exact-size images for encoding. The default destination is tmp/generative_flow/interface. Generation and interpolation always use the checkpoint's learned inverse.

For training, use [train.py](train.py) for the direct IDE runner, [campaign.py](campaign.py) for the matched CIFAR schedule, and [scaling.py](scaling.py) for the three-block reference. [arm_train.py](arm_train.py) resumes an individual run from its last checkpoint. Use one worker per named checkpoint folder. [ablation.py](ablation.py) trains the position-only Gram control at the 2,500-update gate. [advance.py](advance.py) extends all matched runs to 10,000 if validation still improves and closure stays within the stated bounds. [cifar_confirmation.py](cifar_confirmation.py) seals the three 5,000-update models before running the new official test slice. Regular checkpoints store both model-only files and an optimizer/RNG recovery file. Generated and fixed-latent grids, reconstructions and interpolations appear under the run's samples folder. [diagnostics.py](diagnostics.py) collects the latest numerical records and plots the validation and training curves. The branch contains code, results and reproducibility information.

Protocols, the quantitative continuation gate and prior work are in [protocol.md](protocol.md).
