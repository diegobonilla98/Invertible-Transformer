# Blind-held capacity comparison for zebrafish velocity flow

The initial development checkpoint shows that the 2,166-parameter temporal bivariate flow is a substantially stronger reference than the smaller arms. Add a separate capacity-matched comparison without changing the registered raw-phase hypothesis. No held tracks enter this decision.

Use the same train, development and held trial manifest, jitter, common frozen chart, pointwise flow checkpoints and seed-specific training sampler as the primary experiment. Widen both phase placements from width eight to 22 in each of two layers, giving 2,176 parameters. Keep both angle and energy parameterizations, pairing layout, physical scalar scale and all other settings. Fit temporal bivariate coupling before whitening as a placement control with the same 2,166 scalars as its already registered after-whitening version. Use 600 updates and six optimizer seconds. Freeze all eighteen correction checkpoints and their shared parent receipt before either held scorer parses any trajectories.

Compare wide phase before and after whitening with each placement of temporal bivariate, temporal placement itself and the narrow raw phase. Use the same paired trial-stratified bootstrap, all six cells and physical density units. Treat the capacity comparisons as descriptive extensions. The strong temporal reference is a test of effective capacity beyond an approximately equal number of parameters.

[Parent fit protocol](zebrafish_motion_protocol.md)
