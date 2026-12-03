# Training-only likelihood screen for mixed-character flow slots

This note treats one insertion at a frozen orthogonal companion frame with two complex planes, followed by an isotropic Gaussian endpoint. Both plane radii and the normalizing-chart coordinates outside the angular action stay fixed. The directions considered in the screen preserve these invariants. A nonlinear downstream block can invalidate the isotropic cancellation even if the final prior is isotropic.

## Exact local objective

Let \(q_h(x)=e^{ik_h\cdot\theta}\) be the two equal-total characters of the [mixed companion construction](mixed_companion_harmonic.md). Freeze the orthogonal planes and recovered descriptors \(D\), including the radii, gate and anchor information. For generative centers \(A_h=t\,b_h(D)\), put

\[
X=\sum_h\overline{b_h(D)}q_h(x).
\]

In the Cartesian evaluation one can absorb the smooth disk guards and softened phase factors into \(q_h\), taking \(b_h\) to be the remaining bounded readout. Use the same convention in every arm. Impose \(|X|\le a\) almost surely and \(|t|a<1\). This is an explicit path in the true center variables; a nonlinear raw-logit implementation must be evaluated along this path or given its own remainder bound.

The endpoint log-density is unchanged because the orthogonal reconstruction preserves the full squared norm. The exact data log gain, with the sign convention of a generative center, is the inverse logdet

\[
\ell(t)=\log(1-t^2|X|^2)-2\operatorname{Re}\log(1-tX).
\]

Here \(\log\) in the complex term is its principal right-half-plane value. At zero its first two derivatives are

\[
\ell'(0)=2\operatorname{Re}X,\qquad
\ell''(0)=-4(\operatorname{Im}X)^2 .
\]

The quadratic term is always nonpositive on an observed example, but the complete line is not globally concave. For \(u=|t|a\), a pointwise expansion with controlled error is

\[
\ell(t)=2t\operatorname{Re}X-2t^2(\operatorname{Im}X)^2+E(t),\qquad
|E(t)|\le R(u)=\frac{2u^3}{3(1-u)}+\frac{u^4}{2(1-u^2)}.
\]

Expand both logarithms into absolutely convergent series and bound the complex tail from order three and the scalar tail from order four. A sharper certificate can average \(R(|tX|)\) using its own uniform calibration bound; the constant cap suffices here.

## Fisher normalization, nuisance variables and selection

Use real descriptors \(\phi_h(D)\) in a center feature map \(b_h(D)=w_{h,R}^{\mathsf T}\phi_h+i w_{h,I}^{\mathsf T}\phi_h\), placing any radial attenuation in \(\phi_h\) if the characters themselves are unit. The per-companion score blocks are \(2\phi_h\cos(k_h\cdot\theta)\) and \(2\phi_h\sin(k_h\cdot\theta)\). Under the phase-null reference that matches the distribution of exogenous descriptors and radii but uses independent Haar phases conditional on them, the Fisher matrix for this normalized likelihood is block diagonal. Distinct signed frequencies and the two quadratures are orthogonal; the equal block for each quadrature is \(2\mathbb E[\phi_h\phi_h^{\mathsf T}]\). These blocks account for the guard-induced loss of effective sample size and for correlated descriptors. Strata with nearly zero Fisher eigenvalues require regularization or removal before fitting. If a descriptor reads a preserved companion phase contrast, conditional Fourier orthogonality can fail and the **full centered conditional-null Gram** must replace the block formula. Its conditional mean is still zero when the remaining active Haar phase has a nonzero frequency.

The geometry of this conditional null can be estimated from training covariates alone. It conditions on observed radii rather than pretending that their law already matches the base. Its Fisher matrix is a preconditioner for the target score; the actual target quadratic penalty is \(h=2\mathbb E_P(\operatorname{Im}X)^2\) and must be estimated under the data distribution. For a small score vector \(\mu\), the regularized direction \((I_0+\lambda I)^{-1}\mu\) is the local quadratic choice under the phase-null approximation. Fitting the direction and projecting it into a deterministic center budget are separate operations.

For a fixed descriptor basis and positive semidefinite weight matrix \(W\) fitted on independent data, the in-sample statistic \(\widehat\mu^{\mathsf T}W\widehat\mu\) has upward bias \(\operatorname{tr}(W\Sigma)/n\) for independent score vectors of covariance \(\Sigma\). An independent cross product \(\widehat\mu_A^{\mathsf T}W\widehat\mu_B\) removes this bias for a predeclared candidate. If the rotation is chosen on \(A\), the same cross product on \(B\) estimates the projected score of the resulting **training-frozen direction**. It does not become an unbiased estimator of the selected rotation's population squared norm. Searching over rotations, phase orders, strata or regularizers on the calibration split itself requires a uniform correction or a fresh training split.

Use image or sequence clusters as sampling units. Conditional Haar independence across disjoint bands can make the score covariance of a full **sum** additive under the synthetic null. It gives no license to count real patches as independent. For a per-cluster average over a fixed number \(M\) of companions, null score variance is the sum variance divided by \(M^2\), while the expected negative Hessian is the sum Fisher divided by \(M\). These are different normalizations. Both the score and certificate below use the reported per-companion average consistently.

## Held likelihood prediction

Choose the orientation, descriptors and normalized center direction on a design portion of training. On an independent training calibration portion, form per-cluster averages of \(2\operatorname{Re}X\) and \(2(\operatorname{Im}X)^2\). With independent clusters, ranges are \(4a\) and \(2a^2\), respectively. One-sided Hoeffding, or empirical Bernstein with those same deterministic ranges and the observed cluster variances, then yields \(g_L\le g=2\mathbb E_P\operatorname{Re}X\) and \(h_U\ge h=2\mathbb E_P(\operatorname{Im}X)^2\). Split the error allowance between the two bounds. For example, with \(n\) independent calibration clusters, empirical variance \(s^2\) with denominator \(n-1\), range \(B\), and individual tail risk \(\delta_i\), the one-sided empirical Bernstein radius is

\[
\sqrt{\frac{2s^2\log(2/\delta_i)}{n}}+
\frac{7B\log(2/\delta_i)}{3(n-1)} .
\]

Conditional on the design, with the indicated joint confidence,

\[
\mathbb E_P\ell(t)\ge t g_L-t^2h_U-R(ta)\quad\text{for every }0\le t<1/a.
\]

This holds simultaneously in \(t\), so use the same calibration estimates to pick a finite step maximizing the lower bound. If \(g_L>0\), some positive step is certified. For a quantitative choice, fix a maximum \(\bar t a<1\), bound \(R(ta)/t^2\) by its value at \(\bar t\), add this to \(h_U\) to define \(H\), and set \(t=\min(\bar t,g_L/(2H))\). The lower bound is then at least \(tg_L/2\). No curvature approximation under the data law is needed. [Empirical Bernstein theorem](https://arxiv.org/abs/0907.3740)

For same-population independent held clusters this predicts a population log-likelihood gain, with an additional finite-held sampling error. At the locked step, \(|\ell(t)|\le2\operatorname{atanh}(ta)\) pointwise, so a held-average lower confidence bound can subtract the corresponding Hoeffding radius for a range \(4\operatorname{atanh}(ta)\). No such prediction transfers across a split with a different data law. A positive in-sample gradient alone provides neither a finite-step guarantee nor a test of the selected frequency.

To initialize the implemented output head, separate the known radial weights and center cap \(\kappa\) from a desired complex center direction. At each descriptor, for dimensionless target \(c=t\,b/\kappa\), invert its output squash by taking the real vector \(\operatorname{atanh}(c/\sqrt{1-\|c\|^2})\) componentwise. This is feasible if every component of \(c/\sqrt{1-\|c\|^2}\) has magnitude below one, for which \(\|c\|<1/\sqrt2\) suffices. A two-stratum or categorical readout can implement these raw values exactly. If only a linear readout on continuous descriptors is available, a small-\(t\) raw linear initialization has the same tangent and a cubic error because both tanh and the final squash are identity to first order. In that case include a bound for the raw-to-center deviation or calibrate the actual initialized model's normalized likelihood using independent training data. The guarantee pertains to that frozen insertion and leaves subsequent joint optimization unprotected.

## Controls and exclusions

**Matched independent heads.** At zero both the interference map and independent heads on the same characters have exactly the same score and null Fisher. The data-dependent difference in their quadratic term is \(-4t^2\mathbb E_P[\operatorname{Im}X_1\operatorname{Im}X_2]\). A first-order screen selects an available phase frequency or descriptor, not interference as the better family. To compare the two mechanisms requires finite likelihood differences or their data cross-curvature. A universal angular oracle with the true conditional angular law gives exactly \(\mathbb E_{R,D}D(P_{\Theta\mid R,D}\|H)\) gain over phase Haar. It is an upper bound for these fixed-invariant angular models and is not generally attained by one screened step.

**Anisotropic endpoint.** For a generative deformation \(F_t(x)=x+tV(x)+O(t^2)\), the full parameter score of a fixed normalized endpoint is

\[
-\operatorname{div}V(x)-V(x)^{\mathsf T}\nabla\log p_0(x).
\]

For the mixed angular action in chart coordinates \(V=-2\operatorname{Im}X\,J_{\rm common}x/L\). Its divergence term is \(2\operatorname{Re}X\); the second term vanishes only when the endpoint is constant along this rotation. For \(N(\mu,\Sigma)\) the correction is \(V^{\mathsf T}\Sigma^{-1}(x-\mu)\). If the tested action is followed by fixed nonspherical maps, use the pullback score of that downstream density. Keeping only the divergence can report signal even when the anisotropic endpoint is already the true model; the complete score then has population mean zero by normalization. The default odd-order characters have zero first raw moment for a conditionally centered symmetric law with phase-blind descriptors. Conditioning can induce nonzero means and destroy that cancellation.

**Linear and affine-coupling competitors.** The isotropic Gaussian score of a linear affine velocity \(Bx+c\) is \(x^{\mathsf T}Bx-\operatorname{tr}B+c^{\mathsf T}x\). Pure orthogonal rotations give zero exact gain at every angle. A full Gaussian log-density in the declared two-plane chart has only constant, first- and second-order angular terms at fixed radii, so the exact high-cone teacher's Haar low-order marginals give it the same sharp conditional floor as phase Haar. For a plane-aligned affine coupling with source \(u\) and target \(v\), the analogous conditional score is \(\sum_j[(v_j^2-1)s_j(u)+v_jm_j(u)]\).

For the default \((2,5),(3,4)\) characters, plane **one to two** has zero available conditional first- and second-order phase moments in its target plane, even given the other entire plane and all radii. When the radii have the matched independent Gaussian law, \(E[v\mid u]=0\) and \(E[vv^{\mathsf T}\mid u]=I\) for the unit-variance endpoint. Arbitrarily nonlinear source-dependent conditional means and covariance matrices cannot improve the population likelihood of a Gaussian coupling in this direction. The reverse partition can explain a nonzero part of the target: at fixed radii,

\[
E[e^{2i\theta_1}\mid r_1,r_2,\theta_2]=A_1(r_1,r_2)e^{-5i\theta_2}.
\]

With Gaussian radial coordinate variance \(\sigma^2\), the optimum reverse Gaussian has conditional zero mean and covariance

\[
\sigma^2\begin{pmatrix}1+\operatorname{Re}B&\operatorname{Im}B\\
\operatorname{Im}B&1-\operatorname{Re}B\end{pmatrix},\qquad
B(r_2,\theta_2)=E_{r_1}\!\left[\frac{r_1^2}{2\sigma^2}A_1(r_1,r_2)\right] e^{-5i\theta_2}.
\]

The resulting optimal gain is \(-\tfrac12 E_{r_2} \log(1-|B|^2)\), from the conditional log determinant of the fitted covariance. Choosing \((3,6),(4,5)\) instead excludes such conditional first- and second-order effects in both orientations. None of these exclusions extends to arbitrary rotated partitions, spline coupling, or arbitrary natural data.

**Norm-dissolving competitors.** A pure radius move with phase-blind coefficients preserves the null conditional Haar phases everywhere, so it leaves the exact angular KL term. If the radial move reads phases, it can model \(r\mid\theta,D\), even while \(\theta\mid D\) remains Haar under generation. Its irreducible extra cost on the declared invariants is at least \(D(P_{\Theta\mid D}\|H\mid P_D)\). The improvement from modeling angle-dependent radii can be positive if the target center amplitude depends on radii. For radius-independent centers on a fixed nuisance cohort with matched radial law, this alternative has no gain. A map that also changes phases or the frame is outside that pure radial comparison. In every norm-changing case one must include endpoint log-density changes and cannot infer improvement from the logdet score alone.

## CPU witness

The [synthetic audit](../../experiments/mixed_score_screen_audit.py) uses a planted orthogonal split included among eight predeclared training orientations and two supplied context strata. Orientation, complex centers and the Fisher preconditioner were trained on 4,096 clusters. A separate 8,192 training clusters calibrated the finite step with empirical Bernstein, and a fresh 8,192 clusters scored it. Each cluster contributes seven companions and is the independent unit. The selected frame attained \(0.037749\) held nats per companion at locked step \(0.379167\), with a calibration-only lower confidence bound of \(0.027128\). The combined 95% lower prediction bound for the independent held mean was \(0.014425\). The saved raw head initializer reproduced the held gains in the actual production phase action within \(5.42\times10^{-16}\). Under a deliberate phase-Haar shift the same frozen insertion lost \(0.007746\) held nats. The null bank had a positive design score and correctly selected a zero step on the calibration split.

The audit checks the exact zero-amplitude log-score derivative for both production phase modes. At a noncentral Gaussian endpoint, omitting the base derivative gave \(+0.012676\) nats at step \(0.2\), while the exact likelihood change was \(-0.008426\) nats. Separate quadrature for a guarded mixed-character teacher estimates \(0.071797\) nats per companion for the angular oracle, \(0.009351\) for the optimal reverse Gaussian coupling, and at most \(0.019495\) for arbitrary phase-aware radius-only transport. The forward Gaussian coupling and phase-blind radius-only control have zero population gain for this teacher. The result is a controlled capability witness with known candidate coverage. It does not use natural data or show that a useful plane split can be discovered on images. [Raw output](../../experiments/results/mixed_score_screen_audit.json)
