# Next iteration on fully invertible attention

The strongest construction uses query–key attention to form positive-definite token operators, then assembles them in a palindrome of overlapping tiles. It directly transports signed payloads, admits an explicit parallel inverse, and has an exact full nonlinear determinant. The conditional Gaussian likelihood distinguishes its canonical whitening map. On a two-token witness all 48 payload directions transferred with singular value 0.333. The corresponding previously trained small-feature operator had only three such directions. On held CIFAR-10 images the full-width model improved on matched-capacity attention coupling at equal updates, but lost at equal time. Its fitted long-range gain remained weak.

## What changed mathematically

For each tile and head, let \(A\) be the ordinary row-softmax query–key matrix with its uniform row removed. Apply the positive-definite map \((I+\beta A^\top A)^{-1}\) to every feature in the head. Different recipients combine overlapping donors. One layer uses a product \(D L^\top L D\) in which \(L\) contains small token transforms interleaved with orthogonal channel rotations. This creates a single positive-definite fibre map even when tile stages and head feature rotations do not commute. Several feature groups can contribute to one output feature through these rotations. The variant uses fixed computational tiling and learned routing inside the tiles. At power-of-four lengths there are all-pairs paths through the successive scales.

The base-statistic chart is globally invertible and its coordinates evolve. The output recovers the statistic, recomputes the learned operators, and then reverses the fibre action. No forward activations need to be retained. At radix four the constant mode is fixed, so the exact determinant and inverse use matrices of size at most three. The analytic implementation uses scalar and cofactor formulas. Eager GPU dispatch still costs substantially more than one standard attention call. [Derivations and bounds](mathematics.md) · [Full-width operator](../../src/candidates/headwise_tiles.py) · [Small-matrix inverse](../../src/candidates/small_tile_inverse.py)

For a fixed address and centered conditional covariance \(C\), the Gaussian NLL minimizer among symmetric positive-definite linear maps is \(C^{-1/2}\). Conditional excess NLL is at least half the expected squared paired error to that map. This removes the conditional rotational ambiguity without requiring unequal externally prescribed donor-bank variances. It identifies a particular convention for transport. It also incurs a directional restriction. Even two positive-definite operators on the same fibre cannot approximate a unit quarter-turn below operator error one when the target rotates the entire fibre. Changes of chart and directed transport across layers remain open practical questions.

A separate norm-preserving projective construction retains direction-dependent volume change. Uniform angular likelihood identifies its positive matrix up to the scalar that normalization eliminates. Local radial damping bounds a tile's address derivative without damping it by the norm of the entire sequence. This prototype was checked through extreme finite FP32 inputs. It uses rank-one head feature directions and has no natural-data fit. [Projective inverse and scope](mathematics.md#global-stability-via-projective-tiles) · [Implementation](../../src/candidates/projective_tiles.py)

## Synthetic decisions

The teachers used independent continuous token content, two dense all-pairs softmax matrices and an independent symmetric covariance root. The students did not receive donor labels, separated address codes or preset routes. Models trained at eight tokens and evaluated with independently drawn inverse inputs at lengths eight and thirteen. The tile construction still uses a chosen radix schedule. A strong match to the teacher would establish accessibility in this distribution and at these scales.

| Construction | Result against its retrained position-only control |
|---|---|
| Learnable orthogonal butterfly with conditional diagonal spectral weights | Failed the registered criterion. At eight tokens the paired error was 0.440 versus 0.436–0.438 and the likelihood fits had higher conditional KL in both seeds. Suspend this particular local-angle controller. |
| Joint three-direction Gram tiles | Passed. At eight tokens paired errors were 0.393 and 0.377 versus 0.405 and 0.406. Likelihood KL was 0.04963 and 0.04866 nats per coordinate versus 0.05060 and 0.05097. Direct donor transfer remains restricted to three feature directions. |
| Full-width heads | Passed. At eight tokens the paired model retained 0.416–0.422 of identity error versus about 0.439 for static. At thirteen tokens it retained about 0.593 versus 0.613–0.616. Likelihood KL at eight was 0.05507 and 0.05610 versus 0.05717 and 0.05716. At thirteen the improvement was smaller. |

These are real gains against static routing, with high residual error against the independent dense teacher. Ordinary attention coupling is a competitive baseline on these fixtures. Comparisons among revisions use fresh synthetic evaluation draws and should be treated as descriptive. Signed donor response, address perturbation, and full cross-cut spectra are in the records. [Initial fits](synthetic_results.json) · [Rank-three tiles](tiled_results.json) · [Full-width heads](headwise_results.json)

## Prospective natural-image results

Use the official CIFAR-10 splits, 50,000 training images and a fixed 1,024-image holdout subset of the official test cohort. Each image remains at 32 by 32 and is represented by 16 tokens of width 192. All three arms receive two-dimensional position and share the same training-only scaling, uniform dequantization and feature-mixing design. Each complete model has approximately 49,000 stored parameters. Static routing disconnects the part of its address-to-attention projection fed with zeros. Each family retains its own flow structure. All training weights were sealed before either runner decoded the holdout. Positive differences indicate worse NLL. [Original protocol](cifar_protocol.md) · [Full-width extension](cifar_headwise_protocol.md) · [CIFAR-10 source](https://www.cs.toronto.edu/~kriz/cifar.html)

| Full-width contextual model | Seed 612 | Seed 483 |
|---|---:|---:|
| 300 updates, NLL | 3.85153 | 3.85847 |
| 300 updates, difference from matched-capacity coupling | −0.60141 | −0.59122 |
| 300 updates, difference from retrained static routing | −0.01908 | −0.02092 |
| 12 seconds, difference from coupling | +0.31396 | +0.54051 |
| 12 seconds, difference from retrained static routing | −0.01368 | +0.02847 |

Equal-update gains are mostly shared with the static architecture. Content routing adds about 0.02 nats per dimension after 300 steps. Replacing the routing context with that of a different image increased the NLL by about 0.0148 in each seed on a secondary 128-image fixture. Dropping the widest tile scale increased equal-update NLL by 0.00169–0.00239. On the separate single-donor to opposite-half fixture, the full-width model's leading absolute gain was 0.00072–0.00081 at 300 updates. This distinguishes active context use from strong long-range exchange. The rank-three candidate had stronger leading gains on that cut, with only two or three modes above 0.05 and no loss advantage over its retrained static control across both seeds.

Within 12 seconds the full-width model completed 76–124 updates, compared with 622–710 for coupling. The eager full-width CPU inference runs were also slower. The equal-time criterion failed in every seed. Coupling is the fitted exact-flow reference for this protocol. The results do not rank either family against published large CIFAR normalizing flows. No observed test scores were used for further fitting or hyperparameter selection. [All 20 fits' scores and closures](cifar_results.json) · [Full-width scores](cifar_headwise_results.json) · [FP64 replay and interventions](cifar_replay.json)

## Verification and requirements

On independent 24-dimensional state and target fixtures, full ambient log determinants agreed within \(9.28\times10^{-15}\) and joint input/parameter directional finite differences within \(2.15\times10^{-9}\). All 20 image fits were rescored in FP64 on the identical 128-image diagnostic subset with maximum per-image discrepancy \(5.49\times10^{-7}\) nats per dimension. For the fitted full-width models the analytic inverse/determinant head implementation matched Cholesky scoring within \(6.67\times10^{-16}\) nats per dimension. Its inference formulas retain the same learned map.

At 1,024 tokens, two sequences and 72 payload channels, the closed-form implementation used about 25–26 ms for each direction on the RTX 4050 Laptop GPU in the recorded run, versus 1.39 ms for one conventional attention forward. Forward and inverse cost needs a kernel-level redesign. The closed form did not reliably outrun small Cholesky calls in eager mode. In a separate randomly initialized 24-block stack, unrestricted gain caused FP16 overflow and extreme even-FP32 reconstruction error. Capping the conditional spectral budget reduced roundtrip relative error to at most \(1.03\times10^{-5}\) in FP32, 0.00327 in FP16 storage and 0.0240 in BF16 storage, with FP32 arithmetic. That experiment is an initialization stress test and limits single-stage gain. Deep trained stability remains unestablished. [Numerical, precision and latency records](checks.json)

| Requirement | Status of the full-width construction |
|---|---|
| Global bijectivity and exact complete nonlinear logdet | Proven for the moving-statistic flow in real arithmetic. |
| Same-parameter parallel inversion without forward caches | Proven. Small tiles are independent within a stage. Stages are sequential with logarithmic length scaling. |
| No preserved raw partition | Satisfied by the moving nonlinear chart. The inverse uses a recoverable statistic. |
| Signed feature transport and overlapping heads | Proven and witnessed at all 48 tested payload directions. Learned natural long-range gains remain weak. |
| High-dimensional and volume-changing | Implemented and trained with 192 input features at each token. Conditional symmetry limits directed maps. |
| Gradient accessibility and likelihood identification | Trained without paired supervision on natural images. Conditional Gaussian proof applies to a fixed affine fibre. Exact uniform Gram initialization can still be stationary. |
| Realistic deep precision | Failed at unrestricted gains in the stress test. A small-gain budget passed this bounded fixture. |
| Competitive forward and inverse cost | Failed under the measured implementations and budgets. |
| General natural-data performance | Positive against matched-capacity coupling at equal updates on one preregistered pilot. Failed at equal wall time. |

## Reproduce the checkpoint

Use the requested Conda environment from the repository root. The two official source files are checksum-pinned. They are fetched to the ignored cache. The archive stores trained numerical weights and calibration, with no dataset images.

~~~~powershell
$python = 'C:/Users/diego/anaconda3/envs/python311/python.exe'
& $python -m research.attention_discovery.verify_checkpoint
& $python -m research.attention_discovery.checks
& $python -m research.attention_discovery.synthetic
& $python -m research.attention_discovery.tiled_fit
& $python -m research.attention_discovery.headwise_fit
& $python -m research.attention_discovery.weight_bundle
& $python -m research.attention_discovery.cifar_replay
~~~~

The CIFAR training runner exposes the configuration as module variables. Use RUN_HEADWISE to select the full-width variant, after the initial comparator has been fitted and sealed.

The next decisive gate is stronger natural-data transport across token cuts while matching the whole coupling wall budget. Standard eager calls remain materially too slow, and the positive-definite likelihood mechanism still excludes useful directed maps on a fixed fibre. Further trials on the same CIFAR-10 subset would be development evidence. Changes to tiling, precision or route structure need a new test cohort and a capable common exact-flow reference.
