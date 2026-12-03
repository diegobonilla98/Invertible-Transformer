# Superseded release execution

`confirmation_available.json`, `confirmation_available_scores.npz` and `independent_replay.json` preserve the first release execution. It used the learned generative direction for scoring, while the fitting objective used the learned inverse for density. These files are retained to record the execution failure and should not be used to compare the trained densities.

`confirmation_corrected_fp64.json` and `confirmation_corrected_fp64_scores.npz` contain the corrected evidence. The original source and checkpoint hashes, availability amendment, physical observations, jitter, inference rule and per-window order apply. The corrected scorer audits every fitted development window before release scoring. [Audit](scoring_direction_audit.json) · [Corrected independent statistical replay](independent_corrected_replay.json)
