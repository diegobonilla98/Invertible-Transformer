# Research log

## Cycle 1. Seed and competing mechanisms

The skew bilinear OSA core is a globally invertible flow with determinant \(+1\), including at rank-deficient inputs. A small full Jacobian derivation and a compact implementation established the result. The seed belongs to a classical momentum-map construction and does not change the token-space column span at any depth. The stronger equivariance obstruction shows this restriction persists for any \(O(N)\)-equivariant bijection, even if its Gram changes.

The action theorem explains how to let a nonlinear statistic change and still recover it. The invariant case removes a determinant correction exactly, while allowing contextual derivatives and large shears. Independent proof work extended the translated seed family to compact \(C^r\) approximation, with a total-variation density corollary at fixed dimensions. These closure results use adjustable positional charts and unbounded depth.

Stage A independently checked both inverse compositions, input and parameter derivatives, explicit logdets, and inverse Jacobian products. Maximum forward determinant discrepancies were about \(8.7\cdot10^{-13}\) for the dense seed and \(4\cdot10^{-15}\) for the three-block Gram flow in the specified FP64 cases. Adversarial conditioning searches, reduced-precision tests and a Lorentz large-input witness showed where the verified formulas become numerically fragile. The elliptic alternative to the hyperbolic circle action materially improved repeated-layer stability.

## Cycle 2. Learned transforms and density controls

Three seeds, 75 GPU runs, 4,096 training observations per seed and task, and separate held-out data at 12 and 24 tokens. All candidates shared the same step count and data per seed. The Gram model and matched coupling had 336 versus 342 parameters without positions. The positional versions had 408 versus 414.

- Score-rotation recovery. Gram-Cayley reached mean held-out forward NMSE 0.000333. All other systems were near 0.022. The teacher is geometrically aligned with Gram-Cayley.
- Positional-rotation recovery. Positional fibre reached 0.05085, compared with Gram-Cayley at 0.12876 and matched coupling at 0.14672. The teacher uses a distinct fixed skew dictionary with a Gram-based gate.
- Delayed relational recovery. The matched coupling achieved 0.25218, while the named exact candidates remained near 0.2674–0.2677.
- Delayed relational density. Excess held-out nats per coordinate were 0.18025 for matched coupling, 0.20523 for Gram and 0.20595 for the fibre model.
- Gaussian mixture density. Excess nats per coordinate were 0.07367 for matched coupling, 0.19556 for Gram and 0.18671 for the fibre model.

These are synthetic comparisons with teachers and likelihood oracles, fixed optimization settings, and small training budgets. They establish mechanism-specific strengths and expose comparatively weak density performance. [Run-level results](../experiments/results/stage_bc_pilot_v1/runs.jsonl) · [Uncertainty and length transfer](../experiments/results/stage_bc_pilot_v1/summary.json)

The GPU timing sweep completed 148 cases. At batch eight, length 4,096 and width 64, linear TorusAttention was about 9.5× faster in the forward pass than its softmax version with the same operator geometry. At length 16 ordinary SDPA was faster than the experimental operators. Linear TorusAttention had a higher measured training memory constant than its efficient-SDPA variant. These are standalone operator comparisons at fixed shapes. [Hardware methods and evidence](../experiments/benchmark_notes.md)

## Cycle 3. Phase dependence and recoverable routing

The initial paired phase experiment follows the quantitative fixed-radius no-go theorem. Fixed torus, rotated torus, Gram plus torus and pooled Lorentz stayed near the Gaussian floor. Mean-mode torus mildly improved it to 0.08516 excess nats per coordinate. Positional coupling achieved 0.04607 with similar parameter count. [Three-seed phase summary](../experiments/results/stage_e_phase_v1/summary.json)

The balanced two-endpoint action moves relative phase by an exact Möbius map, preserves both radii, and distributes angular change inversely with endpoint magnitude. It reproduces the teacher density exactly given the same pairing, despite yielding different samples from identical latent inputs. The learned 378-parameter model reached 0.000318 excess nats per coordinate over three seeds, compared with 0.031752 for the 392-parameter graph-informed affine control. Wrong token or feature pairings stayed above 0.0884. The result isolates a geometry benefit given the graph. [Derivation](../proofs/derivations/edge.md) · [Three-seed experiment](../experiments/results/stage_e_relative_v1/summary.json)

Content sorting can be recomputed in both directions. A naive neighboring-gap gate is nonsmooth even for some edges whose own partners remain unchanged. A symmetric all-neighbor bump fixes this and has a sparse implementation. A cutoff proportional to inverse length is needed to maintain broad activation for bounded scalar keys, giving a corresponding conditioning trade-off. [Routing derivation](../proofs/derivations/sorted_routing.md)

The adaptive teacher uses an independently implemented dense gate and a hidden radial routing key. Direct gradient training from three equal key weights recovered 98.47% and 98.03% of active teacher routes for two seeds. The third stayed at 3.95% recall. A finite bank of three one-feature keys selected the correct key on training data in every seed. With that key, 0.000103 excess nats per coordinate remained at length 12. The bank includes the true key. Route acquisition in richer key spaces remains open. [Run-level results](../experiments/results/stage_e_sorted_v1/runs.jsonl) · [Independent checks](../experiments/results/sorted_teacher_checks.json)

## Cycle 4. Public data and context controls

The official MNIST test split gave 1.85057 bits per pixel dimension for matched coupling, 1.95148 for mean-mode torus, 2.19005 for balanced edges and 2.22068 for feature-only transport. Each figure is the mean of three 500-step training seeds under the same 8-bit uniform dequantization and exact chart correction. Matched coupling also trained faster than the experimental operators in this pilot. This public-data result is a negative test for treating phase-only interaction as a general density primitive. [MNIST summary](../experiments/results/stage_d_mnist_v1/summary.json) · [Generated examples](../experiments/plots/stage_d_mnist)

For the signed remote-phase teacher we held the graph, angular transform and 366 trainable parameters fixed. Across three seeds at length 16, excess nats per coordinate were 0.03378 for local conditioning, 0.01592 for pooling, 0.01214 for linear Q/K and 0.00380 for softmax Q/K. This establishes measurable value for query-specific attention in that construction on a softmax-generated task. Transfer to length 32 and absolute generated phase alignment are recorded separately. [Teacher Jacobian and intervention](../experiments/results/context_phase_teacher_checks.json) · [Conditioner ablation](../experiments/results/stage_e_context_v1/summary.json)

## Cycle 5. Amplitude, projective transport and precision

Complementary radial actions redistribute pair energy, while normalized rank-one projective actions also transfer feature directions. Both admit analytic determinants and stable damped variants. Independent review identified a fixed-chart angular central Gaussian obstruction and uncovered reduced-precision failures in the feature solve and near-one coefficient limit. The current implementation promotes reduced-precision feature solves and uses FP64 internally for near-sharp radial/projective coefficients. The historical failure and the new measured residuals are both recorded. [Derivations and review](radial_projective_review.md) · [Precision paths](../experiments/results/precision_paths.json)

At 12.2–12.6k parameters, complementary radial, angular plus radial and projective stacks achieved 2.226, 2.205 and 2.170 MNIST bits per dimension. The initial paired phase/amplitude teacher gave 0.00555 excess nats for combined actions versus 0.00587 for phase alone, within between-seed variability. These pilots do not establish an empirical gain from adding radial redistribution. [Public-data comparison](../experiments/results/stage_d_mnist_extension_v1/summary.json) · [Joint-teacher comparison](../experiments/results/stage_e_joint_v1/summary.json)
