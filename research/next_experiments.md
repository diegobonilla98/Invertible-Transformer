# Open problems and next experiments

## Decisive tests

1. Test complementary radial, projective and angular actions on a joint phase/amplitude teacher and on the same official MNIST protocol. Keep comparable trainable parameters and computation. Public data currently favor coupling.
2. Repeat the signed remote-phase attention ablation on a teacher built from a different kernel, and across alternative sparse attention rules. The initial result genuinely separates pair-specific weights from pooling in its stated softmax-generated setting.
3. Stress gradual changes in the sorted routing keys and test stronger training. A key bank succeeded when it contained the teacher and gradient-only cold start failed once. Test held-out teachers with genuinely mixed routing keys and per-head keys, and track active routed pairs rather than likelihood alone.
4. Compare sorted routing against fixed multiscale matchings with learned strengths. Separate global receptive field from sharp routing and measure quality versus conditioning, wall time and memory across depths.
5. Replicate successful candidates and strong coupling controls on independently chosen data. Measure comparable likelihood at comparable compute before moving beyond the initial accelerator and small training budget.

## Open mathematics

- Find a jointly recoverable action that has an expressive trainable routing operator without a prescribed small group orbit or invariant partition in every chart.
- Prove useful finite-depth approximation rates and scale-sensitive parameterization bounds. The current compact closure has no constructive depth estimate.
- Characterize global uniform Euclidean conditioning of learned alternating angular and token-space charts. Per-layer bounds may compound and weakly separated hard routes may reduce the uniform constants.
- Extend Lean verification from fibre reconstruction to the full differential and determinant. Keep the analytic verification boundary explicit.
- Identify exact prior equivalents of the quotient Jacobian formula and the conditional relative-phase and routing mechanisms before making publication claims.
