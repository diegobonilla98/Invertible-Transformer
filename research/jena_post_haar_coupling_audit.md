# What the post-Haar linear coupling is using

[Runner](../experiments/jena_post_haar_coupling_audit.py) · [Raw scores and audits](../experiments/results/jena_post_haar_coupling_audit.json)

## Replay and score decomposition

Replay all three eight-second linear-affine checkpoints and all three adjacent local checkpoints after the same two frozen odds stages. Use the original 408 windows from 2014 and keep the train-fit 16-component isotropic mixture and coordinate corrections fixed. Train-only moment regressions use a common deterministic subset of 1,536 post-prefix training windows. Current CPU scores reproduce the archived per-window scores within \(4.77\times10^{-7}\) nats per coordinate. The checkpoint files are the original local `.pt` files from the learned benchmark.

For each exact operation on the natural data-to-latent path, record its logdet per coordinate plus the change in log prior density between its input and output. These terms telescope to the exact score improvement over the static map. Decompose an affine coupling inverse into translation of its active coordinate and positive scaling conditional on its unchanged first coordinate. Decompose the per-token feature inverse into spline, translation, scale and rotation. An isotropic prior has zero change under rotation. The adjacent local phase operation also conserves norm. Small FP32 path re-association errors are reported in the raw audit.

Linear coupling scores **0.694116** and adjacent local scores **0.697403**. Relative to the common static score **0.700393**, the linear path gains **0.028850** from log determinants while losing **0.022573** in log prior density. The local path gains **0.006933** from log determinants and loses **0.003943** in the prior. The difference between learners is the net of larger and opposing terms. On the recorded linear path the coupling translations contribute −0.007999, coupling scales +0.002718, feature splines +0.003908, feature translations +0.002124, and feature scales +0.005526. These path contributions depend on operation order and the jointly trained states. Removing all mixers or all features from the trained checkpoints degrades the score below the static reference. The decomposition cannot substitute for a normalized intervention.

## Recomputed interventions

The positive linear attention context at a retained-feature query \(q_i\) is

\[
c_i = \frac{q_i^\top M}{q_i^\top \bar k},\qquad
M=N^{-1}\sum_j k_jv_j^\top,\qquad \bar k=N^{-1}\sum_j k_j .
\]

Replace the sufficient statistics separately with training means or with a train-fit regression of them. A positive readout constrains each regressed mean key to \((0.5,1.5)\). Keep the local receiver query and unchanged-feature channel in each coupling. Each intervention recomputes context on its own sequence of intermediate states. All retained feature/mixer operations are bijections. Replacing the scale or shift selectively still gives a triangular coupling with explicit inverse. The audit checks both compositions against observed and independent prior draws, and compares representative complete logdet values against small Cartesian autograd matrices.

The train-mean summary gives **0.699802**, and an energy-only regression gives **0.699073**. Keeping the same architecture and predicting from 15 signed and even moments, including the first two positional harmonic pairs, gives **0.694430**. Relative to exact native attention, the gap is **+0.000314 [0.000150, 0.000486]** across paired resampled months of the same year. On the native trajectories, the signed regressions explain **94.7–98.5 percent** of the samplewise key–value variation across layers/seeds, compared with **22.1–57.3 percent** for energy-only predictors. The regression replaces the pooled data-dependent summary. Learned local query and value-to-output maps still matter. Using a common mean query gives **0.694802**. Replacing attention by the unweighted mean of learned values gives **0.708127**.

A training-fitted reduction uses bounded functions of the retained channel's signed temporal mean, four signed sine and cosine projections at the first two frequencies, and its mean square. This scores **0.694446**, with gap **+0.000330 [0.000205, 0.000483]** to native. Signed mean alone scores **0.697751**, and all five signed linear projections score **0.696452**. Thus a mean-square statistic and five signed linear projections together reproduce most of the dynamic summary benefit in the common learned scaffold. Using those projections without their energy term loses about 0.0020 nats per coordinate in this replay.

Using window-specific native scales with static shifts scores **0.696485**. Using native shifts with static scales scores **0.699762**. The first is closer to the native model under these swaps. Deleting either whole affine half is a larger intervention and worsens NLL to **0.705271** for scale-only and **0.707791** for shift-only. These checks identify where the existing checkpoint uses its sample-dependent data. They do not measure independently retrained shift-only or scale-only models.

The strongest linear gains over adjacent local concentrate in the highest train-defined anisotropy quartile (**0.015645**, 103 development windows) and highest normalized signed-window-mean quartile (**0.011054**, 88 windows). The lowest anisotropy quartile favors the adjacent local model by **0.002489**. The top quartile of within-window energy variation also favors linear by **0.007569**. Energy alone misses the window structure required to reproduce the learned summary at the strongest effects, even with access to the unchanged feature channel. These are associations within a reused development year.

## Recoverable statistics suggested by the replay

Let \(U\) have five orthonormal columns spanning these temporal modes and \(Q=I-UU^\top\). A direct primitive can preserve \(U^\top X\), rotate the first complementary channel \(a=QX_1\) by a context-dependent orthogonal action on \(\operatorname{im}Q\), and apply a projected diagonal affine map to \(b=QX_2\). The rotation may depend on the recovered projections and \(\|a\|^2\), which it preserves. For a positive diagonal \(D\) fixed by those invariants, the complementary action is \(b\mapsto QDb+Q\mu\). The inverse on the complementary subspace uses

\[
D^{-1}-D^{-1}U\left(U^\top D^{-1}U\right)^{-1}U^\top D^{-1},
\]

and the complementary logdet equals \(\sum_i\log D_{ii}+\log\det(U^\top D^{-1}U)\) by the Schur complement. The first complementary action preserves volume by polar coordinates, including when its orthogonal action varies smoothly with \(\|a\|^2\). This would recover the six global statistics while allowing every input token to change. Its strong-distortion control and learned utility remain open.

All ablated predictors in the measured checkpoints still use one retained scalar feature per token. The results locate a small recoverable set for the global attention summary within that scaffold. Whether the same statistics suffice with different local query inputs remains unresolved.
