# Directional invertible attention

The dense row-stochastic resolvent made long-range signed transport substantially stronger. It learned recipient-specific exchange by ordinary maximum likelihood on CIFAR-10. It also worsened density relative to the Gram model and lost to its own retrained position-only version. The two observations held together at 900 updates. This iteration separates natural-data use of the routing mechanism from whether that use benefits density.

## What suppresses the Gram model

At small contextual deviations from uniform attention, the Gram residual is second-order in those deviations. A path requiring two weak crossing stages can be fourth-order. The mirrored product further requires reciprocity, but it does not explain most of the measured attenuation. These are different restrictions.

I measured the same frozen fitted weights on eight development images per seed. The median gain from one corner donor to its diagonally opposite recipient was **\(4.89\times10^{-8}\)**. Replacing the mirrored sweep with one sweep of squared local factors gave **\(3.01\times10^{-8}\)** on that cut. Replacing the tiled graph with a dense operator at the same weights increased the corner gain to **\(1.34\times10^{-4}\)**. The broader donor-to-half-image gain was still weak, **0.00047** for dense and **0.00063** for tiled. The graph attenuates particular paths, while the learned Gram operator itself transmits weakly even when those paths are removed. This intervention does not model what a dense training run would learn. [Frozen-weight interventions](checks.json)

## One replacement, two kinds of evidence

Replace \(I+\beta A^\top A\) by \((1+\alpha)I-\alpha W\), where \(W\) is the same row-softmax query–key matrix. Keep the two-pass scaffold and apply the same directed token action on both passes. The matrix is globally invertible for every row-stochastic \(W\), and the unchanged recoverable chart gives the full nonlinear determinant. The dense one-tile variant has separate full-width feature heads within each block. Feature permutations and the changing chart link different features across blocks. A single head is still a convex combiner in its averaging direction. [Derivations and implementation](mathematics.md)

The independent teacher used a convex residual of two all-pairs softmax reads on signed vectors, with no supplied routes or separated addresses. At unseen length 13, ordinary-likelihood dense directional fits retained **0.054–0.055** of the identity predictor's forward squared error, versus **0.117–0.119** for dense Gram. Independent inverse errors were **0.206–0.208** versus **0.470–0.484**. At the training length, the paired-address intervention error fell to **0.337–0.338** from **0.967–0.989**. The tiled directional model gained many singular directions around the prescribed cut but barely improved the actual retrieval over tiled Gram. [Protocol](protocol.md) · [Paired and likelihood results](retrieval_results.json)

Likelihood identifies \(S^\top S\) on a fixed linear fibre. A row-stochastic \(S\) also fixes the constant vector \(e\), so the directed input functional \(S^\top e=(S^\top S)e\) is identified. Orthogonal ambiguity remains on the contrast subspace from three tokens onward, even within the unrestricted dense Markov resolvent family. The ambient comparisons passed both inverse compositions and matched full FP64 Jacobian determinants within \(7.11\times10^{-15}\). A star-attention counterexample has good infinity-norm inversion and Euclidean condition about 150 at 512 tokens. Large-tile Euclidean stability does not follow from stochasticity. [Proof and numerical witnesses](mathematics.md#centering-and-likelihood) · [Numerical record](checks.json)

## Prospective natural comparison

Every model used the same training images, dequantization, chart family or existing coupling shell, optimization budget and original-pixel units. Each exact attention variant had 48,561 stored parameters and the coupling control had 49,476. The same 1,024 previously unused official test images were scored once after sealing all 20 milestones. All arms received 2D position. The direction-only change received the same 300 and 900 updates as the references. [Frozen protocol and criteria](protocol.md) · [CIFAR-10 source](https://www.cs.toronto.edu/~kriz/cifar.html)

| Model | 300 updates, 612 | 300 updates, 483 | 900 updates, 612 | 900 updates, 483 |
|---|---:|---:|---:|---:|
| Existing tiled Gram | 3.85586 | 3.86245 | 3.48226 | 3.51821 |
| Dense Gram | 3.85410 | 3.85656 | **3.47977** | **3.48311** |
| Dense directional | 4.58246 | 4.58838 | 3.76678 | 3.83416 |
| Dense directional, position only | 4.66792 | 4.69871 | 3.60486 | 3.64026 |
| Attention coupling | 4.45198 | 4.44930 | 4.08672 | 4.08195 |

The directional model initially beat its static control on NLL and then lost to it in both seeds. The same late gap appears when scoring a separate 512-image subset from the training population. This is inconsistent with a simple story in which routing helps fit the training distribution and fails only on held images. The experiment does not identify a population optimum. [All prospective scores and closures](cifar_results.json) · [Training and held diagnostic](mean_replay.json)

The transport gate behaved differently. At 900 updates the median fixed-address donor-to-opposite-half singular value was **0.129/0.110** versus **0.00053/0.00042** for dense Gram. Changing only the routing context substantially changed the Jacobian on that cut, with leading changes **0.180/0.141**. The median count of changed singular directions above 0.05 was **144 in both seeds**. For dense Gram it was zero. In a separate fixed-weight intervention over 128 images, mismatching the routing context worsened directional NLL by **0.039/0.042**. The single corner-to-corner response was smaller than the broad cut. These interventions show learned asymmetric content dependence, while the retrained static control shows that it did not confer a net density benefit.

Mean balancing is a selective intervention. It zeros contrast-to-mean transfer on each tile while preserving the contrast block and the exact fixed-address determinant. It improved the fitted directional NLL by just **0.0037/0.0069** on the 128-image replay. The static control's late advantage was **0.162/0.194** nats per dimension. Excess mean injection alone is too small to account for that gap. [Centering identity and scope](mathematics.md#centering-and-likelihood) · [Fixed-weight results](mean_replay.json)

## Contrast amplification

The averaging orientation cannot outperform a scaled identity in conditional Gaussian likelihood when the token mean has larger variance than each contrast mode and there is a shared exterior scale. Using the same system in the opposite direction solves a member of that family exactly. Allowing its coefficient to cross zero retains explicit invertibility. Both signed and ordinary directions still fix token-constant values at each head, which makes the exterior action on the fixed-fibre constant subspace independent of context. [Proof and next mathematical distinction](mathematics.md#why-averaging-can-be-the-wrong-direction-for-likelihood) · [Exact Gaussian oracle](contrast_oracle.json)

On the old CIFAR development cohort, signed steps improved mean NLL over pure averaging at 300 updates, by 0.192/0.144 nats per dimension. At 900 updates signed steps scored **3.869/3.960**, behind pure averaging (**3.760/3.827**), their own retrained position-only controls (**3.819/3.827**) and dense Gram (**3.463/3.466**). The signed variant failed its advancement criterion, so it did not enter the prospective cohort. This rules out the claim that access to both signs of contrast strength alone resolves the natural density gap under this protocol. The natural strength of directional value exchange and the best density remain in different operators. [Frozen development gate](contrast_protocol.md) · [Development results](contrast_development.json)

The position-only model also had stronger raw cut gain on this development fixture, about 0.282 compared with 0.202–0.239 for the signed dynamic model. Changing only content within the signed models moved the leading singular value by 0.039 and 0.051 in the two seeds. One missed the prespecified 0.05 content threshold. A large raw value-response gain was therefore insufficient to advance this variant.

The resulting mathematical question concerns the shared constant-mode restriction. The derivation shows how to relax it with an explicitly recoverable rank-one gain while maintaining a direct inverse and an exact log determinant. That result has no fitted performance claim. The advancement decision suspends further sign or centering variants of the same operator.

## Reproduce the milestone

Use the requested Python environment from the repository root. The numbered scores and interventions are recorded as machine-readable files. The bundles contain numerical weights and calibration. CIFAR-10 is fetched from the existing checksum-pinned source into the ignored cache.

~~~~powershell
$python = 'C:/Users/diego/anaconda3/envs/python311/python.exe'
& $python -m research.directional_attention.verify_checkpoint
& $python -m research.directional_attention.checks
& $python -m research.directional_attention.retrieval
& $python -m research.directional_attention.cifar
& $python -m research.directional_attention.mean_replay
& $python -m research.directional_attention.contrast
~~~~

The [public history record](publication.md) links the screened GitHub branch to its full local ancestry and retained checkpoints.
