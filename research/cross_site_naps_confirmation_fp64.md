# Canadian NAPS confirmation v2 precision registration

The original CPU audit used the original FP32 deployment scorer. Three of the 60 development checkpoint/length cases violated the existing calibrated-space reconstruction tolerance of 0.0002. All three are dense spline coupling checkpoints at length 64. The original FP32 audit and failed fixture are preserved. No original confirmation lock or prospective release was performed. [Original protocol](cross_site_naps_fit_protocol.md)

Version 2 evaluates the same 30 frozen checkpoints and same training-only chart and base in FP64 for all five arms. Each model checkpoint remains the output of the same original FP32 training. The scorer loads the checkpoint values exactly, promotes the tensors to FP64, and uses the plain PyTorch spline implementations of the same mathematical maps for CPU and CUDA. The shared input chart, scoring arithmetic, base distribution, forward and reverse state transforms, and exact log determinants run in FP64. This is a precision change at evaluation. Cohorts, seeds, jitter, chart parameters, compared checkpoints, training budgets, 0.005 noninferiority margin, statistical procedure, and state and log-determinant tolerances remain fixed.

Before a new lock can be prepared, independent CPU evaluation must compare every archived development score from both lengths with FP64 scoring, keep the same maximum discrepancy tolerance of 0.00002 nats per coordinate against archived development scores, and verify both closure directions on the same spaced fixtures. The repair is qualified on 2023 development scores only. The evaluation of 2024 numerical fields remains locked. The original FP32 closure failure remains reportable evidence about that deployment precision. FP64 density scores do not establish original FP32 stability or FP64 latency parity with any comparison.

## Execution

From the repository root in the registered Python environment, run the CPU audit.

```powershell
python -m experiments.cross_site_naps_precision
```

Commit the completed development artifacts, v1 failed audit, FP64 audit, this protocol and both precision source modules with the prior NAPS source and execution receipts. Start the new lock preparation as a separate step.

```powershell
python -c "from experiments.cross_site_naps_confirmation_fp64 import freeze; freeze()"
```

Verify and commit `experiments/results/cross_site_naps_development_v1/confirmation_fp64_lock.json` in a distinct descendant commit. The scorer checks this exact lock, the prior failed gate and absence of an original attempt, and all registered data, calibration and checkpoint hashes before recording its independent one-shot claim. The assigned GPU runs the scorer at the new common precision. Archive replay recomputes the original scientific decision and the same mask coverage rules from the saved numerical score arrays.

```powershell
python -c "from experiments.cross_site_naps_confirmation_fp64 import verify_lock; print(verify_lock()['lock_commit'])"
python -c "from experiments.cross_site_naps_confirmation_fp64 import confirm; confirm()"
python -c "from experiments.cross_site_naps_confirmation_fp64 import replay_archive; replay_archive()"
```
