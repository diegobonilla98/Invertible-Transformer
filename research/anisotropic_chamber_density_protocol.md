# Unpaired Gaussian ellipse benchmark for joint chamber routing and context

Each eight-token block contains two receiving triples and one source pair. The layout and the reference marginal scales are public. Receiver slots in either triple have scales \((0.42,0.95,1.80)\), and both source slots have scale one. Under the known base each token is independent with \(X_i\sim\mathcal N(0,\sigma_i^2 I_D)\). The benchmark uses \(D=4\), allows any positive multiple of eight tokens, and uses the same fixed hidden unit covector \(a\) at every length. The base law is invariant under every common orthogonal feature rotation and carries no information about \(a\). The teacher supplies ambient draws to fitters. Route labels, the covector, the true inverse, and target maps are reserved for evaluation. An oracle that uses the declared source statistic and receiver grouping is a structural diagnostic for this teacher family.

## Explicit transform and exact density

Write \(X_i=p_i a+v_i\) for each receiver triple, with \(p_i=X_i\cdot a\) and \(v_i\perp a\). Choose the first two slots in the majority-sign queue of the three \(p_i\). This always gives one unordered pair, and all three choices occur on sets of positive measure for Gaussian inputs. Define \(h(p)=\prod_i H(p_i^2/b^2)\), where \(H(z)=3t^2-2t^3\), \(t=\min(1,\max(0,z))\) and \(b=0.22\). For \(B\) blocks, let

\[
S=\tanh\!\left(0.48B^{-1/2}\sum_{g=0}^{B-1}(\|X_{8g+6}\|^2-\|X_{8g+7}\|^2)\right).
\]

The angle for receiver type \(r\in\{+1,-1\}\) is \(\theta_r=0.38 rS h(p_r)\). Rotate the two selected residual rows with

\[
R(\theta) = \begin{pmatrix}\cos\theta&\sin\theta\\ -\sin\theta&\cos\theta\end{pmatrix}.
\]

Return the rotated residuals plus their original projections. The untouched sources and projections immediately recover the route and angle. The inverse uses \(R(-\theta)\). Each receiving triple's displacement is \(O(p_i^4)\) near its own sign seam on a bounded neighborhood. Its derivative in all frozen variables vanishes there, since \(H(p_i^2/b^2)=O(p_i^4)\) and its first derivative is \(O(p_i^3)\). Thus the chart corrections glue with zero first derivative even when several signs change. The cubic collar also glues at its saturation point. The map and inverse are globally \(C^1\).

In independent coordinates \((X_{\mathrm{source}},p,v)\), the derivative is block triangular. The first coordinates are fixed and the residual derivative is orthogonal on each pair at a fixed \((X_{\mathrm{source}},p)\). Its determinant is exactly one, also at the seams by continuity. The orthonormal basis change in and out has cancelling volume factors. For any ambient observation \(y\), evaluate \(\log p_Y(y)=\log p_0(F^{-1}(y))\) with the public independent Gaussian density. Neither logdet nor inversion requires a dense factorization. The work is \(O(ND)\) in both directions. The teacher holds projections fixed along a learned-axis family and designates public source positions, so its design supplies an experimental target for generic FIT layers. Its range of representations and conditioning claims concern this benchmark only.

## Population identifiability in the specified teacher family

The pairwise residual distribution conditional on all receiver projections and source tokens remains a rotated centred Gaussian. With selected receiver slots \(i<j\), the rotated residual cross covariance equals

\[
\tfrac12(\sigma_j^2-\sigma_i^2)\sin(2\theta_r)(I-aa^\top).
\]

For any distinct receiver slots \(i<j\), an unselected edge has zero conditional residual cross moment. Its contributions from the fixed projections vanish after multiplying by \(S\), since \(S\) is mean zero and independent of the receiver projections. Cross terms between projections and residuals vanish by conditional centring. Consequently

\[
\mathbb E[rS\,Y_iY_j^\top]
=\frac{\sigma_j^2-\sigma_i^2}{2}
\mathbb E\!\left[\mathbf{1}_{\{(i,j)\text{ selected}\}} S\sin(2\alpha S h)\right](I-aa^\top),\qquad \alpha=0.38.
\]

The scalar is strictly positive because every edge can be selected on an open set with a positive collar and nonzero source score. The unique null line gives \(a\) up to sign. This sign reversal swaps the positive and negative queues and gives exactly the same map. Thus the recoverable pairs are identifiable without observed pairings or paired samples. For \(0<\alpha\le\pi/8\) the nonzero moment eigenvalue increases strictly with \(\alpha\) if the gate parameters and the source statistic are fixed. Applied separately by receiver type, the moment has opposite nonzero eigenvalue signs and also identifies the orientation of each response relative to the stipulated source ordering. Conditional Gaussian likelihood gives an additional check of each recovered effect. These are identifiability results within the given anisotropic family. Distinct unrestricted transports can induce the same observational distribution.

## Population divergence floor for a shared angle

For either selected pair, condition on the receiver projections \(P\) and the sources. The two-token residual Gaussian has covariance \(R(\theta)\operatorname{diag}(v_i,v_j)R(\theta)^\top\) in each of \(D-1\) perpendicular dimensions, where \(v_i=\sigma_i^2\). The covariance determinant has no angle dependence. The Gaussian log-density ratio integrated against the teacher therefore gives

\[
D_{\mathrm{KL}}(P_\theta\|P_\phi)
=\frac{D-1}{2}\left(\frac{(v_j-v_i)^2}{v_iv_j}\right)\sin^2(\theta-\phi)
=:w_{ij}\sin^2(\theta-\phi).
\]

Consider a model with the correct projections, route, base and chart. Allow each receiver its own arbitrary angle offset \(\eta_\pm(P)\) and one pooled angle \(\beta(P,X_{\rm source})\) shared by both receivers of a block. Allow \(\beta\) to depend arbitrarily on the sources, separately for each block. Conditional on \(P\) and \(|S|\), the sign of \(S\) is fair, since exchanging all source slots preserves their base law. Let \(c=\alpha|S|(h_++h_-)\), \(\delta=\eta_+-\eta_-\) and \(w_*\) be the smaller of the two receiver coefficients. For the two possible signs of \(S\), the minimum loss over the shared angle is at least \(w_*[1-|\cos(\pm c-\delta)|]\). This follows by adding the two squared sine terms and maximizing their common phase term. Averaging over the source sign then gives

\[
\tfrac12\bigl(|\cos(c-\delta)|+|\cos(c+\delta)|\bigr)
=\max(|\cos c\cos\delta|,|\sin c\sin\delta|)\le\cos c
\]

because \(0\le c\le2\alpha\le\pi/4\). Summing over blocks and averaging their invariant variables proves the population lower bound \(\mathbb E\sum_g w_{*,g}(1-\cos c_g)>0\). If the model applies the shared angular offset through its own prescribed receiver collar, the argument still holds on the event that both collars equal one and the other events have nonnegative conditional KL. This gives another strictly positive lower bound. The proof requires the family specified above, including the true routed ellipse chart and source-independent local angular offsets on the fixed projections. Attention depending on additional residual statistics, different charts, and deeper models are outside this bound.

## CPU checks

An independent scalar evaluator chooses the majority queue by explicit enumeration and verifies the forward and inverse maps and the conditional ellipse likelihood on an independent output. It computes the full autograd Jacobians and tests the inverse Jacobian product. The held-out check estimates expected analytic KL terms by averaging over invariant variables, and separately compares density values on fresh ambient samples. Estimate the hidden line by the smallest eigenvector of the empirical signed, source-weighted moment at edge \((0,2)\), pooling equally over receiver types and blocks. This estimator receives no axis or pair labels. It does use the declared source statistic and receiver types. At each length use 24,576 independent examples for the moment estimate and another 24,576 held-out examples.

At lengths 16 and 32 the estimated axes are respectively \(1.15^\circ\) and \(0.98^\circ\) from the true line, with 98.41% and 98.64% exact held-out pair agreement. The analytic value of KL to the unchanged base averages 1.681 and 3.419 nats per sample. The respective observed likelihood differences are 1.670 and 3.434. The pooled common-angle lower bound estimates are 0.786 and 1.582 nats, falling to 0.347 and 0.688 when the proof is restricted to both collars equal to one. The fitted moment axes incur 0.021 and 0.036 nats per sample of residual teacher likelihood difference, compared with 2.666 and 5.388 for the coordinate-one axis. These are independent per-length fits, and the reported population integrals are Monte Carlo estimates. Compare model fits with the exact base and true teacher scores, and use the analytic lower bounds only for controls that satisfy their assumptions.

Run with `python -m experiments.anisotropic_chamber_density_checks`. [Teacher](../src/evaluators/anisotropic_chamber_density_teacher.py) · [Checks](../experiments/anisotropic_chamber_density_checks.py) · [Raw results](../experiments/results/anisotropic_chamber_density_checks.json)

## Independent unpaired likelihood fitting

For three new train seeds independently draw mixed, four-dimensional axes and two distinct signed receiver rates. The positive rate lies in \([0.35,0.386]\) and the negative rate in \([-0.321,-0.25]\). The lower-bound proof still applies, with \(c=|S|(h_+|\alpha_+|+h_-|\alpha_-|)\). Give the fitted models the public base, layout, gate and global source statistic. The axis and two rates are inferred from 16,384 unpaired length-16 observations per seed. The true parameters, teacher likelihood, route labels, and paired transformations play no role in fitting, except that a named positive control uses the true axis. Test on independent batches of 12,288 observations at length 16 and length 64 using the same fitted parameters.

For the moment arms, use the smallest eigenvector of \(M_+^2+M_-^2\), where \(M_r\) symmetrizes the sample moment \(\mathbb E[S Y_iY_j^\top]\) for the corresponding public receiver group type. Squaring the matrices removes the need to know either response sign. Fit two signed rates for the full arm and one shared rate for the pooled arm by scalar exact-likelihood maximization on the same observations and fixed inferred routes. Each scalar fit uses the same 41-point grid and bounded scalar refinement, taking 96–99 objective evaluations for the two-rate inferred-axis arm and 49–51 for the shared-rate control. The joint-gradient arm instead learns the axis and two rates from a random axis using 420 Adam steps with mini-batches of 160. It measures gradient learning in the same known chart, including the smooth derivative through the selected projection and collar. These optimizer arms use different compute budgets.

The fitting likelihood independently computes the difference from the unchanged public base. Let \(a,b\) denote the two observed perpendicular residuals and \(\phi\) the fitted forward angle. Under the inverse rotation the first residual's squared norm changes by \(\sin^2\phi(\|b\|^2-\|a\|^2)-\sin(2\phi)\langle a,b\rangle\), and the second changes oppositely. The public inverse Gaussian precisions and the unit determinant then give the exact log score. The run checks this expression against the reference teacher's explicit inverse on every held-out observation.

At length 16 and 64, respectively, teacher-minus-model likelihood gaps averaged 0.02719 and 0.11409 nats per sample for the two-rate moment arm, 1.25331 and 5.25703 for its shared-rate control, 0.0000647 and 0.0003412 for the known-axis two-rate fit, and 0.00827 and 0.03373 for joint-gradient fitting. The full and pooled moment variants share 97.88% and 97.91% pair recall, so the disparity between those arms isolates their contextual rates within this model family. The joint-gradient variant reached 99.31% and 99.29% pair recall. Its final axis errors were \(0.40^\circ\), \(0.26^\circ\) and \(0.86^\circ\). Both full inferred-axis arms recovered the correct sign of each rate in all three seeds. The mean exact teacher likelihood advantage over the unchanged base was 1.263 and 5.298 nats at the two lengths. At length 64 the joint-gradient fit recovered about 99.36% of that advantage by the ratio of seed-averaged gaps. This is a well-specified conditional Gaussian experiment with a public source statistic and a low-dimensional optimizer. Learning more general factored attention from density alone remains a separate question.

Run with `python -m experiments.stage_e_anisotropic_chamber_likelihood`. [Fitting runner](../experiments/stage_e_anisotropic_chamber_likelihood.py) · [Held-out results](../experiments/results/stage_e_anisotropic_chamber_likelihood.json)
