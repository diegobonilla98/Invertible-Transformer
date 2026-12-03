# NAPS locked confirmation execution

Run the registered development fit and 128-hour transfer to completion. The prospective scorer is separate from the development runner, and its default import does not read concentration files. The repository must retain the exact development source, registration and mask receipts, six development files and independent CPU audit as tracked files. The 30 local `.pt` model checkpoints and local `calibration.pt` are bound by byte SHA-256 without requiring Git storage for the binaries. The lock binds the 2024 ECCC source file bytes screened lexically before training. Source cache files live under `tmp/data/cross_site_naps_2021_2024` and are fetched from the official listing if absent.

From the repository root in the registered Python environment, regenerate the invented verification fixtures and run the independent CPU checkpoint audit. The second command reopens only the registered 2021–23 development source and scores deterministic spaced subsets in both development cells and both lengths. It compares all 60 checkpoint/length combinations to GPU archives and binds the exact binary hashes in each receipt.

```powershell
python -m experiments.cross_site_naps_confirmation_checks
python -c "from experiments.cross_site_naps_confirmation import audit_development; audit_development()"
```

Commit the NAPS confirmation and replay source, its fixture receipt, this execution document and the registered development archive, including `physical_score_audit.json`. The fixture experiments use invented data only. With that fitted source commit in the current Git history, prepare the lock.

```powershell
python -c "from experiments.cross_site_naps_confirmation import freeze; freeze()"
```

Verify and commit `experiments/results/cross_site_naps_development_v1/confirmation_lock.json` in a distinct descendant commit. The scorer requires the worktree and checkpoint bytes to match that lock, with the original CPU/CUDA capture protocol and training hardware/software registration. An unpublished lock, changed source, changed raw data or changed model bytes cannot satisfy the release entry point.

```powershell
python -c "from experiments.cross_site_naps_confirmation import verify_lock; print(verify_lock()['lock_commit'])"
python -c "from experiments.cross_site_naps_confirmation import confirm; confirm()"
python -m experiments.cross_site_naps_replay
```

The confirmation creates an exclusive, persistent attempt record before numeric decoding. Keep that record even on failure. The archive stores one native physical log-density vector per length, time/site cell, budget, arm and seed. The independent replay uses those vectors and mask receipts only. It checks all 120 score arrays for finite values and byte integrity, independently verifies per-site calendar membership and the exact hashed window starts, and recomputes paired means, month-bootstrap bounds, province averages, numerical flags and the primary decision. The replay does not refit, reload the 2024 source or use numerical values from the original observations.
