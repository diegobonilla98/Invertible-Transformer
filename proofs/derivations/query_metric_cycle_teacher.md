# Remote radius information for complementary cycle metrics

This teacher tests whether the metric itself can depend on which remote radius signal a receiver uses. The [complementary \(K,L\) layouts](changed_layout_cycle_density.md) and pair indexing are supplied. The angular density is normalized exactly, and both donor signals are functions of observed radii. The angular center functions use only local radii.

## Radial law and selected metric

Use \(m\) physical pairs with \(m\) divisible by four. The first and second quarters are donor channels \(D_1,D_2\). The second half comprises receivers. Each donor quarter has its own independent fair sign \(H_j\). Conditional on that sign, each of its log-radius pairs has mean \(0.72H_j(1,1)\). Receiver log-radius pairs have mean \(\pm0.24(1,-1)\), with the sign alternating in successive two-pair blocks. In every pair independent Gaussian noise has a shared component with standard deviation \(0.26\) and a per-plane component with standard deviation \(0.13\). The normalized radial density marginalizes each donor sign by a two-component log-sum-exp, and then converts log radii and uniform phases to Cartesian coordinates. Given radii, all base phases are independent uniform.

If \(h_{i,\pm}=\log r_{i,\pm}\), define

\[
S_j=\tanh\!\left(2.6\,\operatorname{mean}_{i\in D_j,\pm}h_{i,\pm}\right),
\qquad Q_i=\tanh(3.2(h_{i,+}-h_{i,-})).
\]

Both donor signals are observable and statistically independent; \(Q_i\) is local to the receiver pair. Let \(J_i\) be the receiver indicator and \(\sigma_i=(-1)^i\). Use pair-shared log weights

\[
\log w_i=-1.08\log(0.23^2+0.61r_{i,+}^2+0.39r_{i,-}^2)
+1.15J_i\sigma_i\left[\frac{1+Q_i}{2}S_1+\frac{1-Q_i}{2}S_2\right].
\]

Neighboring receivers have opposite \(\sigma_i\). This makes the receiver response visible in the relative weights \(\kappa_i=\tanh((\log w_i-\log w_{i-1})/2)\). The teacher uses a fixed \(K\) generator followed by the pair-metric \(L\) generator. The centers \(A_i,C_i\) are smooth bounded nonlinear functions of pair \(i\) and its predecessor. Their phases have independent fixed seed-specific axes. Conditional on the radii, the output quotient pairs have density

\[
Y_i\sim P_{C_i},\qquad U_i\mid Y_i\sim P_{A_i\exp(i\kappa_i\psi_{C_i}(Y_i))},
\quad \psi_c(y)=-\Delta_{-c}(y)=2\arg(1-\overline c y).
\]

Here \(P_c\) is the Poisson circle density and \(\Delta_c(q)=-2\arg(1+\overline c q)\). The prior complementary-layout proof gives both explicit transforms and their Jacobians, applicable here since the new weights are positive functions of the unchanged radii. No donor mode is needed by either transform or the likelihood. The argument works on positive radii, a full-measure domain for the teacher. Smooth extension of the log-radius donor readout to zero is outside this claim. [Normalized conditional law](changed_layout_cycle_density.md)

For a row with both adjacent pairs in the receiver region, put \(\bar Q_i=(Q_i+Q_{i-1})/2\). Holding local radii fixed, the derivative of \(\log w_i-\log w_{i-1}\) with respect to the two channels is \(1.15\sigma_i(1+\bar Q_i,1-\bar Q_i)\). Rows with distinct \(\bar Q_i\) give two linearly independent derivatives. The derivative of \(\kappa_i\) has the same rank property. Thus a continuously differentiable single-scalar donor summary cannot match the joint local response at such configurations. A pool that exposes both labeled signals to the receiver has no such rank restriction.

## Exchange-swap obstruction with refitted centers

Swapping the donor quarters preserves the radial law. Denote the swap by \(T\). It exchanges \(S_1,S_2\) and leaves the relevant local coordinates of any interior receiver unchanged. For rows with both adjacent pairs in the receiver region,

\[
(\log w_i-\log w_{i-1})(r)-(\log w_i-\log w_{i-1})(Tr)
=2(1.15)\sigma_i\bar Q_i(S_1-S_2).
\]

Whenever \(\bar Q_i(S_1-S_2)\ne0\), the two true \(\kappa_i\) values differ. A local metric whose two contributing weights only read the unchanged receiver neighborhood must use the same coefficient for \(r\) and \(Tr\). The same holds for a pooled metric whose shared donor summary is invariant under this swap and whose receiver features are unchanged. The invariance is an architectural assumption. Tying donor position labels alone is insufficient if descriptors include non-swapped boundary features or asymmetric preprocessing.

A positive KL floor persists even if a restricted metric control refits both Poisson centers, within the same two-stage pair-metric family. Write \(A,C,\kappa\) for the teacher's parameters in one row and \(A',C',\kappa'\) for the control. Assume \(|C|,|C'|\le c_*<1\). Chain KL on \(Y\) and \(U\mid Y\), then use the fact that unit complex first moments differ by at most twice total variation. Pinsker gives

\[
D(P\|P')\ \ge\ \tfrac12\left[
|C-C'|^2+
\|A e^{i\kappa\psi_C}-A'e^{i\kappa'\psi_{C'}}\|_{L^2(P_C)}^2
\right].
\]

Let \(d\) be the distance of \(A e^{i\kappa\psi_C}\) from the complex span of \(e^{i\kappa'\psi_C}\) in that Hilbert space. Then \(d^2=|A|^2(1-|E e^{i(\kappa-\kappa')\psi_C}|^2)\). The map \(c\mapsto\psi_c(y)\) has Lipschitz constant \(L=2/(1-c_*)\) on the capped disk. Since \(|A'|,|\kappa'|\le1\), the triangle inequality gives \(d\le \|A e^{i\kappa\psi_C}-A'e^{i\kappa'\psi_{C'}}\|+L|C-C'|\). The displayed KL is therefore at least \(d^2/[2(1+L^2)]\).

Under \(P_C\), the random variable \(\psi_C(Y)\) has the same law as \(\Delta_C\) on uniform input. Its variance is \(2\sum_{n\ge1}|C|^{2n}/n^2\ge2|C|^2\) by the power series for the logarithm and Fourier orthogonality. For independent copies \(\psi,\widetilde\psi\) and \(|t|\le2\), the difference \(t(\psi-\widetilde\psi)\) lies in \([-8\arcsin|C|,8\arcsin|C|]\). The teacher has \(|C|\le0.632<1/\sqrt2\). On this interval, \(1-\cos x\ge \zeta(C)x^2\), with \(\zeta(C)=\tfrac12[\sin(4\arcsin|C|)/(4\arcsin|C|)]^2\) using the continuous value at zero. Thus

\[
D(P\|P')\ \ge\ b(A,C)(\kappa-\kappa')^2,\qquad
b(A,C)=\frac{2\zeta(C)|A|^2|C|^2}{1+[2/(1-c_*)]^2}.
\]

For an interior row the teacher's \(A,C\) are unchanged by the swap. If the control's \(\kappa'\) is also invariant, averaging the two squared differences in the last bound gives at least \((\kappa(r)-\kappa(Tr))^2/4\). Integrate over the symmetric radial law and sum over interior receiver rows. The quotient densities factor across row pairs given \(r\) in the stipulated teacher and control family. This establishes the implemented lower bound even if the fitted centers can vary between the two swapped radial states. It is conservative. It does not bound a role-aware pool that retains both donor signals, a control with other layouts, or a more general Cartesian coupling.

As the length grows, the two donor means concentrate at their respective sign modes by the conditional law of large numbers. Their difference stays separated from zero with probability approaching one half. A positive fraction of interior receiver rows have local radii in a fixed bounded annulus and \(|\bar Q_i|\) bounded below on an event of fixed positive probability. On that event the metric coefficient difference and center magnitudes are bounded away from zero independently of length. The resulting population certificate is extensive. No increase in hidden mode strength or change of metric formula is used at transfer lengths.

## Matched normalized controls and CPU checks

The local oracle keeps the same centers and drops the donor correction from the log weights. The exchange-symmetric pooled oracle replaces \(S_1,S_2\) by their mean before the receiver update. Both are normalized conditional density models. These fixed-center controls illustrate scale and need not optimize their respective classes.

Independent checks used both input and destination samples, full FP64 Jacobian determinants at lengths 8, 16 and 32, and a bivariate-normal calculation of the radial mixture density. The maximum state, determinant and conditional-score discrepancy was \(7.11\times10^{-15}\). An independent circular integration also checked that the analytic coefficient bound stayed below all 4,096 pair KL values for randomly varied refitted centers and coefficients. On 2,048 independent examples per length, the matched local and symmetric-pool excess NLLs in nats per Cartesian coordinate were 0.01655 and 0.00564 at length 32, 0.01670 and 0.00494 at 128, and 0.01664 and 0.00503 at 512. The corresponding interior swap coefficient RMS values averaged 0.559, 0.470 and 0.489. The conservative analytic refit certificate was approximately \(1.61\times10^{-6}\) nats per coordinate at length 512 on those radial draws. The teacher seed was 8537. These are checks on the independent density and restrictions, with learned comparisons left to a separate experiment. [Teacher, exact scores and swap evaluator](../../src/evaluators/query_metric_cycle_teacher.py)
