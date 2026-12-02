# Centered angle budgets for sparse contextual transport

The exact shear budget and centered certificate cut the forward receiver error from 0.15745 to 0.02219 and the independent inverse receiver error from 0.43999 to 0.40393 on a sparse volume-changing teacher. Both configurations use total log-distortion budget \(T=9\). The improvement combines a tighter certificate with a different allocation of \(T\). The matched comparisons below track those choices separately. [Centered runs](../experiments/results/stage_b_centered_budget_v1/runs.jsonl) · [Exact shear runs](../experiments/results/stage_b_exact_angle_budget_v1/runs.jsonl)

## Setup and certificate

All arms use 496 parameters, two butterfly layers, four features, two heads of width six, six spline bins with bound three, position-free zero-anchored feature charts, and virtual attention mass 0.18. Each of three paired seeds (113, 227 and 349) trains on 2,400 length-16 examples for 240 AdamW steps, batch size 64 and learning rate 0.0075. The objective combines a normalized forward state error and a normalized log-determinant error with weight 0.2. Evaluation uses 256 held-out inputs in each direction and the same cases padded to length 512 with exact zeros while preserving the original pairings. Inverse evaluation uses independently sampled destination states. Runs used two CPU threads and PyTorch 2.11.0+cu130. [Experiment setup and metric definitions](../experiments/stage_b_anchored_fit.py) · [Centered protocol](centered_budget_protocol.md)

Equal allocation gives one third of \(T\) to each operation across both layers. The context allocation assigns 17%, 8% and 75% to affine transport, spline transport and contextual angles. Centered and headwise certificates exploit cancellation in the derivative of normalized attention after subtracting the virtual value. The state-independent angle cap uses the smaller applicable upper bound \(C\) on shear norm per unit amplitude \(\delta\). For the square-zero shear correction \(S\), each directional Jacobian norm is \(\exp(\operatorname{arsinh}(\|S\|/2))\). The linear cap \(2b/C\) is sufficient for a layer budget \(b\). The exact-shear variants use \(2\sinh(b)/C\) with an additional amplitude ceiling of four per layer. The code clips the argument of \(\sinh\) at 32 for large budgets. In these runs \(b\le3.375\). This gives both full-stack directional norm bounds \(e^9\) and a Jacobian condition-number bound \(e^{18}\) for the certified arms. These are worst-case real-arithmetic bounds. [Square-zero shear and depth budget](../proofs/derivations/budgeted_fit.md) · [Headwise certificate](../proofs/derivations/anchored_angle_certificate.md) · [Implemented caps](../src/architectures/budgeted_fit.py)

## State fit and angle allowance

Receiver relative MSE is the summed squared state error on the receiver pair divided by the summed squared change made by the teacher to that pair. Whole-state relative MSE uses the same normalization on the full sequence. The table gives length-16 means with three-seed sample standard deviations on receiver scores. Every length-512 mean receiver score agrees with its length-16 counterpart to the precision shown. The angle allowance is the mean over seeds of the sum of the learned-only amplitude caps across two layers.

| Arm | Forward receiver | Independent inverse receiver | Forward whole-state | Independent inverse whole-state | Angle allowance |
|---|---:|---:|---:|---:|---:|
| Standard, equal | 0.15745 ± 0.00686 | 0.43999 ± 0.01753 | 0.03224 | 0.20801 | 0.27666 |
| Centered, equal | 0.07636 ± 0.00241 | 0.63261 ± 0.03020 | 0.01642 | 0.24267 | 2.73151 |
| Centered, context | 0.05592 ± 0.00267 | 0.57367 ± 0.03382 | 0.01452 | 0.20993 | 4.62166 |
| Centered, context, exact shear | 0.02219 ± 0.00110 | 0.40393 ± 0.03236 | 0.00876 | 0.14426 | 7.94004 |
| Headwise, context, exact shear | 0.02228 ± 0.00132 | 0.40532 ± 0.03517 | 0.00878 | 0.14454 | 8.00000 |
| Headwise, equal, exact shear | 0.02518 ± 0.00181 | 0.45932 ± 0.03183 | 0.00649 | 0.17200 | 6.25032 |
| Fixed angle limit 1.15 per layer | 0.01214 ± 0.00161 | 0.35181 ± 0.03210 | 0.00415 | 0.13069 | 2.30000 fixed |

Replacing the standard certificate with the centered certificate at equal allocation lowered forward receiver error in all three seeds and raised independent inverse receiver error in all three. Switching the centered context arm to the exact shear cap improved both receiver scores in every seed. The headwise bound gave nearly the same result at the context allocation, where both layers reached the amplitude ceiling in all three seeds. In the centered exact arm the ceiling was reached in both layers for seeds 113 and 349, with a total allowance of 7.82011 for seed 227. These figures measure allowable gains and do not estimate the rotation angles realized on the data. The fixed-angle arm improved all four state metrics, sharing the zero-anchored feature budgets and model size but using a fixed contextual amplitude without the same universal \(T=9\) certificate. [Centered summaries](../experiments/results/stage_b_centered_budget_v1/summary.json) · [Exact shear summaries](../experiments/results/stage_b_exact_angle_budget_v1/summary.json) · [Fixed-angle comparison](../experiments/results/stage_b_anchored_fixed_gain_v1/summary.json)

## Density trade-off and numerical checks

Moving the budget toward angles leaves less freedom for the volume-changing feature shell. For the exact-shear headwise model, the context allocation improved the receiver scores but worsened both log-determinant fit metrics relative to the equal allocation. The sample RMSE is taken on the whole example log-determinant and then divided by the number of coordinates. The length-512 evaluation includes the extra anchored feature log-determinant contributions from the padded tokens.

| Arm | Length 16 forward / inverse logdet RMSE per coordinate | Length 512 forward / inverse logdet RMSE per coordinate |
|---|---:|---:|
| Standard, equal | 0.004057 / 0.001658 | 0.004934 / 0.004846 |
| Centered, equal | 0.003024 / 0.001706 | 0.003700 / 0.003601 |
| Centered, context | 0.006371 / 0.014699 | 0.015047 / 0.015337 |
| Centered, context, exact shear | 0.007106 / 0.015733 | 0.016514 / 0.016810 |
| Headwise, context, exact shear | 0.007120 / 0.015750 | 0.016533 / 0.016828 |
| Headwise, equal, exact shear | 0.002606 / 0.002090 | 0.002965 / 0.002860 |
| Fixed angle limit 1.15 per layer | 0.002322 / 0.002661 | 0.002183 / 0.002071 |

Across trained models, seeds, both lengths and both round-trip directions, the largest relative reconstruction error was \(5.28\times10^{-7}\) and the largest full-example log-determinant closure error was \(6.11\times10^{-5}\), rounded upward. The centered harness separately checks 18 FP64 states of length 7, 8 or 10 with and without positions, including zero and amplified pairs. It compares a full automatic-differentiation Jacobian to the analytical log-determinant and checks singular values against \([e^{-0.9}, e^{0.9}]\). These finite checks support implementation correctness. The uniform derivative guarantee comes from the proofs. [FP64 gate](../experiments/stage_b_centered_budget.py) · [Padding proof and determinant correction](../proofs/derivations/anchored_budgeted_fit.md)

Run \(\texttt{python -m experiments.stage_b_centered_budget}\), \(\texttt{python -m experiments.stage_b_exact_angle_budget}\), and \(\texttt{python -m experiments.stage_b_anchored_fixed_gain}\) from the repository. Scripts resume from the existing result directories. The experiments cover a single sparse teacher and zero-padding family, 21 training runs across all reported arms, and a partial comparison of allocation and certificate choices. They provide no estimate of likelihood gains on natural data or robustness to nonzero long-sequence distractors.
