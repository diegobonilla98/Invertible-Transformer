# Haar-coordinate residual energy calibration

[Implementation](../../src/candidates/haar_energy_calibration.py) · [Exact CPU comparison](../../experiments/jena_post_odds_exact_haar.py) · [Raw scores](../../experiments/results/jena_post_odds_exact_haar.json)

## Explicit conjugation

Let the sequence length \(N\) be a power of two. At each Haar level apply \((x,y)\mapsto((x+y)/\sqrt2,(x-y)/\sqrt2)\) to adjacent temporal coefficients. Recurse on the averages and retain all details. The packed chart places the final average first and details in decreasing level order. Each step is orthogonal, so the complete chart \(U\) is orthogonal and its inverse unpacks the levels in reverse. For an exact energy-calibration map \(A\),

\[
F(x)=U^{-1}A(Ux),\qquad F^{-1}(y)=U^{-1}A^{-1}(Uy),\qquad
\log|\det DF(x)|=\log|\det DA(Ux)|.
\]

The implementation adds \(U^{-1}(A(Ux)-Ux)\) to the input. This agrees in real arithmetic and preserves an exact numerical no-op whenever the inner transform returns its input. In particular very small original components survive when the inner map is identity even alongside a coefficient of much larger magnitude. Both Haar directions use linear work and logarithmic parallel depth. No phase, auxiliary state or learned mixing parameters are added by the chart.

## Calibrated conditional split splines

The direct seven-strength Haar odds comparison uses the [existing exact odds law](energy_odds_dilation.md) unchanged. A competing rational-quadratic model fits more general curves on the same split chart. At a node \(v\) of dimension \(m_v\), let \(t_v\) be the left fraction, \(P_v\) the parent mean squared magnitude, and \(a=0.025\) the share cutoff. Under the isotropic scale mixture used in the comparison the split values have the appropriate symmetric beta reference conditional on the earlier branch coordinates and window RMS. The conditional references are independent with fixed beta shapes in a given tree. For a fitted profile on \([a,1-a]\), take reference quantiles \(x_k\) that divide the truncated beta mass in equal bins. Map the source knot \(x_k\) to the beta quantile at the smoothed training cumulative histogram mass. Estimate each interior knot slope using the mean of the neighboring fitted density ratios and the ratio of the two beta densities. Clip the knot slopes to a fixed positive interval and fix the endpoint slopes at one. Beta CDFs and their inverse enter offline calibration only. Runtime forward and inverse use an exact rational-quadratic spline and its positive algebraic inverse.

Use the flat path guards of the [parallel energy tree](energy_tree.md). For optional contexts, smooth Gaussian weights in log mean energy blend output knots and spline derivatives from the fitted profiles. A final convex blend with the identity uses the path guard. Thus interpolated knot differences and derivatives remain positive. The spline fixes each cutoff and has unit derivative there, so it extends with \(C^1\) identity. A path guard is constant while any ancestor share moves and vanishes on a neighborhood of a zero descendant. Its removable extension near zero makes the complete Cartesian map \(C^1\). Positive coordinate derivatives and the explicit construction give a global \(C^1\) inverse.

The context can use no energies, the invariant root energy, or the input parent energy. Root energy is recovered directly. For parent conditioning, the forward source energy of a child equals twice its observed tree share times its parent's source mean energy, since the tree is balanced. During inversion, each parent first reconstructs its input split using the already recovered source mean. It propagates the corresponding two original child means to the next level. All nodes in a level update together. Thus inversion requires at most one top-down pass in tree depth, with no numerical root finding or sequential token scans. If parent energies condition tables, the radial Jacobian is lower triangular when nodes are ordered by depth. The invariant path guards carry only ancestor dependence there. If a node coordinate is outside its editable interval it has identity derivative in that diagonal position.

The split contribution to the Cartesian log determinant is

\[
\log\frac{\partial t_v'}{\partial t_v}
+\left(\frac{m_v}{4}-1\right)\log\frac{t_v'(1-t_v')}{t_v(1-t_v)}.
\]

Sum it over all nodes. The unchanged root RMS means there is no radial-ratio term. The expression follows by applying the chain rule to the beta tree volume in the fixed leaf directions. Positive bounded spline segment widths and derivatives on the compiled profile table, smooth finite mixtures, and compact guarded support give finite forward and inverse Cartesian operator bounds at fixed group size. The bounds depend on the tables, the cutoff and the depth. Dyadic coefficient mixing does not add to the Euclidean Jacobian condition of the enclosed stage, since its two factors are orthogonal.

## Independent development comparison

Fit exclusively on the archived 8,206 training windows after the existing position, circulant and frozen odds calibration. Keep the 408 reused 2014 windows for scoring. The fit does not vary the prior, original coordinate corrections, or the original seven-strength odds prefix. Since each residual arm preserves the complete sample norm, its normalized NLL change is its exact log determinant divided by dimension with the opposite sign. The frozen prefix, base radial density, and original coordinates are identical across each arm. The CPU runner also independently replays the six archived post-odds coupling checkpoints where available. Their maximum per-window NLL discrepancy from the GPU archive was \(8.35\times10^{-7}\).

- The frozen prefix had **0.706383** nats per coordinate. A zero-strength Haar wrapper reproduced it exactly. Re-fitting the existing odds law in the same chronological chart scored **0.706378**.
- Re-fitting the same seven bounded odds strengths in Haar coordinates scored **0.700393**, a difference of **−0.005990** from the frozen prefix, with descriptive paired monthly interval **[−0.007369, −0.004694]**.
- Post-odds linear affine coupling at the archived matched neural budget scored **0.700108**. The Haar odds difference was **+0.000286 [−0.001860, +0.002435]**. Post-odds dense spline scored **0.702678**, giving Haar odds difference **−0.002284 [−0.004200, −0.000273]**.
- The exact calibrated spline scored **0.704001** with the same parent-context fit in chronological coordinates. In Haar coordinates its NLL was **0.701299** with pooled profiles, **0.701145** conditioning on invariant root means, **0.700777** with recovered parent means, and **0.701112** when those parent profiles were constrained to reflection symmetry. On this cohort, the simpler Haar odds map scored best among these exact residual calibrations.

Each of the seven Haar odds depths contributed between 0.000709 and 0.001007 nats per coordinate. Mean odds guard weights ranged from 0.893 at the finest depth to 0.939 at the root. The compact spline could edit every observed split at depths 0–3 and 94.1 percent at the finest depth. These checks show that the Haar-chart gain spans depth and that the small difference between pooled and recovered-parent calibration occurs in a broadly active chart. [Per-depth and guard records](../../experiments/results/jena_post_odds_exact_haar.json)

The full Cartesian autograd and independent output checks in small systems gave errors below \(4\times10^{-15}\). Across real validation windows and independent scale-mixture latent draws, the maximum FP64 state and logdet closure errors were \(1.78\times10^{-15}\) and \(3.89\times10^{-14}\). The no-op test includes mixed coordinate magnitudes \(10^{190}\) and \(10^{-80}\). Exact likelihood therefore holds independently of the empirical score comparison. The normalized histogram diagnostic independently finds the residual amplitude signal substantially stronger in Haar coordinates, with the gain mainly reflection-symmetric. [Normalized profile diagnostic](../../experiments/results/jena_post_odds_amplitude_diagnostic.json)

The comparison isolates a useful chart and a seven-scalar statistical residual correction on a reused development year. The paired intervals do not establish superiority to the strongest matched control, and the fit is separate from the registered neural training budget. It does not supply evidence for learned contextual attention or a fresh chronological cohort. Haar coordinates and rational-quadratic interpolation are established ingredients.
