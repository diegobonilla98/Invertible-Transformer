# Phase-moment initialization for dense mixed routing keys

The previous exact-likelihood sphere search covered three radial dimensions. This follow-up tests a global initialization derived from observable phase association before exact likelihood refinement in eight radial dimensions. Route fitting sees only samples, with no route labels or teacher key. Oracle data and route labels are used for independent audits.

## Synthetic law and controls

Use the independent dense mixed-key teacher on 16 real features, grouped into eight complex planes, at lengths 24 and 48. The teacher uses a unit-normalized dense signed key proportional to \((.39,-.27,.44,-.33,.22,-.41,.29,.38)\), a 0.25/N route cutoff and strength 1.65. In ascending key order it pairs adjacent ranks and transforms only the lower-ranked endpoint's phase by a same-plane Möbius map. At fixed radii the density is also represented by the student's balanced relative transform when routes and gains are correct, since both induce the same relative phase density and uniform common phase. The likelihood uses a standard Gaussian base and the analytic logdet. [Mixed-key teacher implementation](../src/evaluators/mixed_routing_teacher.py) · [Balanced relative transform](../proofs/derivations/edge.md)

Fit on 4,096 length-24 samples for 240 AdamW steps at batch size 96 and learning rate 0.006 on two CPU threads. Seeds are 113, 227 and 349. Test on independent samples of size 1,024 at each length, using the same fitted key at length 48. All trainable models share one head, width eight, a linear conditioner, and the same optimization schedule. The held-fixed known key and analytic teacher give upper performance references. Gradient-only optimizes a unit-normalized dense key from uniform initialization. The three route search arms each score 242 directions using the first 1,536 training examples and a shared analytic inverse candidate with fixed probe strength 1.35. After key selection, all three routes are frozen and the common conditioner is trained normally.

- Random bank scores both signs of 121 uniformly drawn unit vectors.
- Random refinement scores both signs of 49 random vectors, then applies eight rounds of local geodesic refinement with nine tangent axes and their negatives.
- Moment refinement scores the two signs of the smallest-eigenvalue vector of the observed phase-weighted moment, then applies eight rounds of local geodesic refinement with 15 tangent axes and their negatives.
- Moment sign only is a diagnostic without refinement. It scores the two signs and uses no other candidate probes.

The geodesic radius schedule is \(0.09,0.045,0.025,0.012,0.006,0.003,0.0015,0.0007\) radians. A stable Householder basis supplies the seven coordinate directions in the tangent space and the remainder is sampled from the tangent sphere. Both comparisons use the same search samples and number of exact density probes. The method intentionally uses different initialization arithmetic and need not have identical selection wall time.

The primary routing metric is held-out directed recall among teacher edges with gate greater than \(10^{-3}\). This distinguishes a sign-reversed key at even lengths, which can retain an undirected matching. Record both angular errors, directed and undirected recall, route precision, known-key-conditioned KL lower bounds from missing edges, exact held-out excess NLL per coordinate, and length-48 transfer. Initial and fitted routes are recorded independently from the training-likelihood selections.

## Observable moment

Let \(R_i\in[0,1]^p\) contain normalized squared radii for token \(i\), and concatenate its \(p\) complex unit phases as a real row \(U_i\in\mathbb R^{2p}\). Set a zero-magnitude phase to zero. The measured weight \(s_{ij}=U_i U_j^\top/p\) averages the cosine of the observed phase difference across planes. Fit the smallest-eigenvalue axis of

\[
\widehat M=\frac1B\sum_{b=1}^{B}\sum_{i<j}
s_{bij}(R_{bi}-R_{bj})(R_{bi}-R_{bj})^\top.
\]

There is an exact compressed evaluation. For each sequence let \(W=UU^\top/p\) and \(d=U(U^\top\mathbf1)/p\). Then

\[
\sum_{i<j}s_{ij}(R_i-R_j)(R_i-R_j)^\top
=R^\top(\operatorname{diag}(d)-W)R
=R^\top\operatorname{diag}(d)R-(U^\top R)^\top(U^\top R)/p .
\]

Thus construction uses \(O(Np^2)\) arithmetic and no token-pair matrix, plus a \(p\times p\) eigendecomposition. The empirical matrix need not be positive semidefinite because phase cosine scores are signed.

## Conditional error analysis

The exact conditional moment \(S=\operatorname{E}[\widehat M\mid R]\) is positive semidefinite on this teacher. At fixed radii every matched token pair has a uniform common phase and a wrapped-Cauchy relative phase in each complex plane. The Poisson-kernel first cosine moment on an active teacher edge \(e=(i,j)\) is

\[
a_{e,h}=\frac{1.65\,g_e r_{i,h}r_{j,h}}
{(1+r_{i,h}^2)\sqrt{1+r_{j,h}^2}},
\]

where \(r_{i,h},r_{j,h}\) are raw radii and \(g_e\) is the edge gate. Indeed, relative unit phase \(u\) is uniform before transport, and the Möbius map \((u+a)/(1+au)\) has mean \(a\) by its convergent power series. Off-matching data phases come from distinct conditionally independent uniform-phase marginals, so their phase cosine mean is zero. Consequently \(S\) has only nonnegative matched-edge contributions with weight \(\bar a_e=p^{-1}\sum_h a_{e,h}\). The code audits these conditional expectations using the teacher routes after defining the estimator.

For unit true key \(k\), define \(\epsilon=k^\top S k\) and assume \(u^\top S u\ge\mu>0\) for every unit tangent \(u\perp k\). Here \(\epsilon\) is the weighted mean squared projected neighbor gap. The tangent assumption asks that the observed matched feature differences span the directions transverse to the key. It is an assumption, and adjacent sorting alone does not force \(\epsilon\) small if active edges include large gaps. Let \(\delta=\|\widehat M-S\|_2\) and \(\hat k\) be a unit minimum eigenvector of \(\widehat M\). The Rayleigh comparison at \(k\) gives \(\hat k^\top S\hat k\le\epsilon+2\delta\). Write \(\hat k=c k+u\) with \(u\perp k\). The seminorm triangle inequality gives

\[
\sin\angle_{\rm proj}(\hat k,k)\le
\frac{\sqrt{\epsilon+2\delta}+\sqrt{\epsilon}}{\sqrt{\mu}} .
\]

A sharper bound applies if \(\mu>\epsilon+2\delta\). Project the empirical eigenvector equation to \(k^\perp\). The tangent block has minimum eigenvalue at least \(\mu-\delta\), while the minimum empirical eigenvalue is at most \(\epsilon+\delta\). With \(P=I-kk^\top\), inversion of that tangent block gives

\[
\tan\angle_{\rm proj}(\hat k,k)
\le \frac{\|P S k\|+\delta}{\mu-\epsilon-2\delta}.
\]

The center axis has no orientation in either result. The exact training likelihood chooses the sign, and held-out directed recall tests that choice. These bounds do not provide a general concentration theorem, certainty of recovering every sorted route or identifiability on other laws.

### A conditional sampling bound for the linear moment

The independent-phase teacher gives a conservative finite-data bound. At fixed radii, partition the tokens of each sequence into its graph components, each of size one or two. An internal edge's centered mean cosine has variance at most \(1/(2p)\). This follows from \(\operatorname{Var}(\cos\phi_h)=(1-a_h^2)/2\) for the wrapped-Cauchy relative phase and conditional independence across planes. A cosine between components has variance \(1/(2p)\). Its conditional mean is zero given all phases in either one of those components, by the other component's uniform phase marginals. Thus centered internal contributions and the sums grouped by distinct component pairs are mutually uncorrelated in Frobenius inner product. This holds even for two different component-pair sums sharing a component, by conditioning on the shared component.

Each component-pair sum has at most four weighted differences. Cauchy–Schwarz bounds the expected squared norm of that sum by four times the sum of its individual expected squares. Independence across sequences then yields

\[
\operatorname{E}[\|\widehat M-S\|_F^2\mid R]\le
V=\frac{2}{pB^2}\sum_{b,i<j}\|R_{bi}-R_{bj}\|^4 .
\]

In particular, at confidence \(1-\eta\) conditional on the observed radii, the operator-norm error is at most \(\sqrt{V/\eta}\) by Markov's inequality. This can be substituted into the angle bounds and can be loose. It depends on phase independence across components and repeated observations, so it is not a general guarantee for unknown sequence data.

This variance upper bound also avoids a token-pair matrix. Write \(a_i=\|R_i\|^2\). The fourth-distance sum per sequence is \(N\sum_i a_i^2+(\sum_i a_i)^2-4(\sum_i a_i R_i)^\top(\sum_i R_i)+2\|R^\top R\|_F^2\), from expanding the squared expression \((a_i+a_j-2R_i^\top R_j)^2\) and halving the ordered sum. [Compressed fourth-distance numerical audit](../experiments/results/phase_moment_variance_checks.json)

Run the study with the workspace Python 3.11 interpreter.

~~~powershell
python -m experiments.stage_e_phase_moment_routing
~~~

[Configuration and raw rows](../experiments/results/stage_e_phase_moment_routing_v1/) · [Conditional and numerical checks](../experiments/results/stage_e_phase_moment_routing_v1/checks.json) · [Aggregate results](../experiments/results/stage_e_phase_moment_routing_v1/summary.json)

## Primary study results

All 21 rows completed. At the same 242-probe budget, moment plus refinement achieved mean held-out directed recall of 0.4767 at length 24 and 0.2947 at length 48. Random refinement reached 0.0477 and 0.0299, and the random bank 0.0436 and 0.0250. The sign-only moment with two probes reached 0.2847 and 0.1535. The gradient-only recalls were 0.0105 and 0.0049. The known key gave complete recall at both lengths.

Mean excess NLLs in nats per coordinate at length 24 and 48 were 0.01770 and 0.02235 for moment plus refinement, compared with 0.02437 and 0.02452 for random refinement and 0.00019 and 0.00018 with the known key. Mean refined oriented error was \(5.52^\circ\). This is a material improvement over the equal-probe controls, while exact high-dimensional discovery and length transfer remain incomplete.

Conditional expected moment eigenvectors were within \(0.95^\circ\)–\(0.98^\circ\) of the key axis. Empirical moment eigenvectors differed by \(9.15^\circ\)–\(12.68^\circ\), indicating that sampling noise dominated the measured conditional bias on these data. The tangent gap bounds were valid but loose at \(52^\circ\)–\(77^\circ\). The compressed and explicit pair-sum matrices agreed to \(5.63\times10^{-16}\), and the independent FP64 density and active-Jacobian preflight passed.

The fourth-distance audit agreed with explicit pairs to \(4.84\times10^{-13}\) absolute error. The conditional Frobenius RMS upper bounds were 0.2085–0.2091 and the corresponding 95% operator-norm upper bounds were 0.932–0.935. Across these seeds the observed operator-norm errors were 0.056–0.070. The conditional variance guarantee alone is too loose to certify accurate key recovery at this sample size.

## Separately specified projection contrast follow-up

Two exploratory training-only prefixes (sample seeds 12037 and 12118) compared signed phase score transforms and widths on the same teacher. On those prefixes, cubic scores followed by a width-0.16 projection contrast reduced the projective angle from \(5.74^\circ\)–\(6.39^\circ\) to \(1.35^\circ\)–\(2.19^\circ\). Narrower widths worsened the exploratory angles. Freeze the width and use three new seeds, 613, 733 and 857, for the follow-up. The teacher and fit protocol are as above. Compare known and exact oracle references and four equal-probe arms: random refinement, linear-moment refinement, cubic-moment refinement, and cubic moment followed by projection contrast and refinement.

Cubing the mean cosine keeps the conditional mean zero off matching by sign symmetry. On a teacher pair each plane's wrapped-Cauchy cosine has a density ratio proportional to \((1+a^2-2a c)^{-1}\) relative to the zero-gain cosine law, which is increasing in \(c\) for \(a\ge0\). The cosine therefore stochastically dominates the zero-gain cosine. Conditional independence across planes and monotonicity of the cube give nonnegative matched-edge cubic expectation. The previous positive semidefinite conditional moment reasoning applies with new edge weights.

Let \(\Delta R_{ij}=R_i-R_j\) and \(\psi(s)=s^3\). After the cubic moment initialization, maximize the training-only score

\[
C_\tau(w)=\sum_{b,i<j}\psi(s_{bij})
\exp[-(w^\top\Delta R_{bij})^2/(2\tau^2)]
\]

on the unit sphere with \(\tau=.16\). The projected gradient is \((I-ww^\top)\nabla C_\tau(w)\), where the Euclidean gradient sums \(-\psi(s)\exp[-t^2/(2\tau^2)]t\,\Delta R/\tau^2\) at \(t=w^\top\Delta R\). Use at most ten improving geodesic updates, each choosing among steps \((.5,.25,.125,.0625,.03125)\tau\). Sign symmetry leaves orientation to the same exact two-sign likelihood probes. All searched arms then get the same total 242 exact probes. Cubic and contrast construction uses explicit pairs and increases initialization cost to \(O(BN^2p)\). The first-moment initializer remains the compressed option. Conditioned on radii, radial-only factors in \(C_\tau\) leave off-matching expected scores zero. This does not imply a unique finite-width optimum or remove sampling noise.

~~~powershell
python -m experiments.stage_e_phase_contrast_routing
~~~

[Fresh-seed configuration and rows](../experiments/results/stage_e_phase_contrast_routing_v1/) · [Follow-up summary](../experiments/results/stage_e_phase_contrast_routing_v1/summary.json)

## Follow-up results

All 18 rows completed on CPU using two threads. The linear-moment recall replicated the primary result. At lengths 24 and 48 respectively, directed recall averaged 0.0343 and 0.0167 for random refinement, 0.4557 and 0.2866 for linear moments, 0.7416 and 0.5882 for cubic moments, and 0.9012 and 0.8226 for cubic moments with projection contrast. The corresponding excess NLLs in nats per coordinate were 0.02428 and 0.02491, 0.01766 and 0.02228, 0.00904 and 0.01483, and 0.00298 and 0.00638. The known-key fit gave 0.00015 and 0.00014 excess with complete recall.

The contrast update reduced the mean cubic initialization error from \(6.53^\circ\) to \(2.08^\circ\) before the likelihood probes. The best probe direction then reduced the mean error to \(0.668^\circ\), compared with \(1.996^\circ\) for cubic moments followed directly by the same likelihood refinements. Contrast beat cubic initialization alone on both lengths for two of three seeds. For seed 613, contrast gave 0.840 and 0.725 directed recall while the cubic initialization gave 0.870 and 0.783. The paired mean reduction in excess NLL was 0.00605 at length 24 and 0.00845 at 48, with sample standard deviations 0.00637 and 0.00942. The excess loss and recall at length 48 leave measurable transfer error.

Initialization plus likelihood selection took 4.014 s with contrast and 3.803 s with random refinement on this machine. Equal exact probe budgets control the expensive density evaluations on these small sequences. The additional contrast work grows quadratically with sequence length and acts only at initialization. The empirical comparison concerns the fixed Gaussian radial design, teacher pair rule and eight-plane phase signal used here. Both cubic variants remain tied to an invariant phase statistic that the learner can observe.
