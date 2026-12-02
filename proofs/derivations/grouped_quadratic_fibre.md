# Moving-fibre attention with bounded scalar spline slopes

The [grouped rational-quadratic candidate](grouped_moving_fibre_spline.md) establishes global bi-Lipschitzness with constants uniform in the input and sequence length. Its constants do not imply useful numerical conditioning. Joint optimization of the input and parameters found a condition number exceeding 40,000 in a four-token example. This motivates a scalar spline with explicit bounds on its first derivative.

## Scalar construction

Fix \(B>0\), \(K\ge3\), \(\delta\in(0,1)\) and gate \(\lambda\in[0,1]\). Use \(K+1\) equally spaced knots \(x_i=-B+i h\), \(h=2B/K\). For logits \(\theta_1,\ldots,\theta_{K-1}\), let \(v_i=\tanh\theta_i\) and \(\overline v=(K-1)^{-1}\sum_{i=1}^{K-1}v_i\). Define deviations

\[
s_0=s_K=0,\qquad
s_i=\frac{\delta\lambda}{2}(v_i-\overline v)\quad(1\le i<K),\qquad
c_i=\frac h2\sum_{m=0}^{i-1}(s_m+s_{m+1}).
\]

Set \(c_0=0\). Since the interior deviations sum to zero, \(c_K=0\). Define \(g(b)=b\) for \(|b|\ge B\), and on bin \(i\) with \(t=(b-x_i)/h\) use

\[
g(b)=b+c_i+h\left[s_it+\frac{s_{i+1}-s_i}{2}t^2\right].
\]

This integrates the linear interpolant of the slopes \(1+s_i\). Adjacent polynomials match value \(x_i+c_i\) and derivative \(1+s_i\). The endpoints match identity tails in both value and derivative. The map is \(C^1\) in the scalar input and table parameters. Positive piecewise-linear slopes and their integrated quadratic warps are prior art in coupling flows. The bounded, centered slope parameterization here gives identity tails and a guaranteed proximity to slope one for a recoverable context. [Müller et al., Neural Importance Sampling, Section 4](https://arxiv.org/abs/1808.03856)

Writing \(m=K-1\), one has \(|v_i-\overline v|\le2(m-1)/m\). Since \(g'(b)=(1-t)(1+s_i)+t(1+s_{i+1})\) in each bin,

\[
1-\delta\lambda\frac{K-2}{K-1}\le g'(b)\le
1+\delta\lambda\frac{K-2}{K-1}.
\]

The strict positive lower bound and exact identity tails prove a global orientation-preserving scalar diffeomorphism. The \(K=2\) construction would have only one interior deviation, which centering sets to zero. \(K\ge3\) permits a nontrivial warp.

## Direct inversion and determinant

The output knots are \(y_i=x_i+c_i\). Inside the support, locate \(y_i\le y\le y_{i+1}\) and put \(\eta=(y-y_i)/h\), \(d_i=1+s_i\), \(d_{i+1}=1+s_{i+1}\). The inverse solves

\[
\eta=d_it+\tfrac12(d_{i+1}-d_i)t^2,\qquad
t=\frac{2\eta}{d_i+\sqrt{d_i^2+2(d_{i+1}-d_i)\eta}}.
\]

The denominator is positive and the formula includes the equal-slope case. The radicand equals \((1-q)d_i^2+q d_{i+1}^2\) for \(q=(y-y_i)/(y_{i+1}-y_i)\), so its evaluation avoids subtracting nearly equal squares. The inverse returns \(b=y-c_i-h[s_it+\tfrac12(s_{i+1}-s_i)t^2]\), evaluating the signed correction without subtracting two separately computed ambient projections. The scalar log-determinant is \(\log(1+s_i+(s_{i+1}-s_i)t)\) at the input, with opposite sign along the inverse. The forward bin is obtained by direct indexing on the equally spaced knots, and the inverse bin uses binary search in the monotonic output knots.

## Grouped contextual transformation

Replace each scalar table in [GroupedMovingFibreSpline](grouped_moving_fibre_spline.md) by this construction, retaining the group length, damped signatures, tail invariant, attention and radial law. The learned readout per group and companion returns \(K-1\) slope logits instead of \(3K-1\) entries for widths, heights and slopes. Since every table has identical support and identity tails, the same invariant \((|b|-B)_+^2\) is recoverable. The exact inverse and full determinant proof carry over directly. In particular, changing an active \(b\) while holding the radial and residual coordinates fixed leaves every other spline table fixed, including in other groups.

The displacement vanishes at \(\delta\lambda=0\), scales linearly with both \(\delta\) and \(\lambda\), and depends on bounded, uniformly Lipschitz tanh responses. At fixed \(B,K\), its derivatives with respect to the scalar and to the context are \(O(\delta\lambda)\), and its derivative with respect to \(\lambda\) is \(O(\delta)\). Applying the grouped proof yields

\[
\|D F-D F_{\mathrm{radial}}\|\le C\delta,\qquad
\|D F^{-1}-D F_{\mathrm{radial}}^{-1}\|\le\frac{C'\delta}{1-\delta},
\]

where \(F_{\mathrm{radial}}\) applies the same per-group radial probe law and leaves every companion unchanged. Constants depend on feature and table settings but stay uniform in sequence length, group count, input magnitude and raw parameters. The inverse estimates follow by the scalar implicit derivative, which divides the corresponding table sensitivity by a scalar derivative bounded below by \(1-\delta\). This result controls the full nonlinear derivative, subject to the geometric and attention constants. The bound on a scalar spline alone does not bound the full condition number by \((1+\delta)/(1-\delta)\).

## Scalar expressivity and restrictions

For a fixed positive gate, the parameterized interior deviations are precisely the zero-sum real vectors with range \(\max_i s_i-\min_i s_i<\delta\lambda\). Necessity follows by subtracting two entries of their definition. Conversely choose \(v_i=2s_i/(\delta\lambda)+c\), where \(c\) centers their range inside \((-1,1)\), and take \(\theta_i=\operatorname{atanh}(v_i)\). The zero-sum condition gives \(\overline v=c\).

At fixed \(\lambda>0\) the scalar family can approximate, in \(C^1\), a \(C^1\) orientation-preserving identity-tail map on \([-B,B]\) whose slope range has width strictly less than \(\delta\lambda\). Sample \(g'-1\) at evenly spaced interior knots and subtract the empirical mean. The mean tends to zero by the endpoint constraint and the Riemann sum. The range width stays below \(\delta\lambda\), so the centered samples are representable. Interpolating with fixed endpoint deviations zero converges uniformly to \(g'-1\), and integration provides uniform convergence in map values. This result is for scalar tables with free logits at a fixed context. It establishes neither universal approximation for an attention-conditioned architecture nor practical efficiency at the required depth.

The group column spans, probe directions and residuals remain invariant. A smaller slope budget and fixed input bins can limit single-layer density changes relative to the rational-quadratic table. Evidence of matched task utility is needed to evaluate that tradeoff.

## Reproducible CPU evidence

Run `python -m experiments.grouped_quadratic_fibre_checks`. The [saved audit](../../experiments/results/grouped_quadratic_fibre_checks.json) covers both inverse compositions and full FP64 Jacobian determinants across eight ambient cases, with largest forward determinant discrepancy \(8.89\times10^{-16}\). In 2,049 scalar derivative tests, the analytical slopes agreed with AD to \(2.23\times10^{-16}\); scalar reconstruction error was at most \(4.45\times10^{-16}\).

Two starts shared inputs and overlapping initial parameters between RQS and quadratic, and used the same twenty-step joint input/parameter maximization of the full condition number. The worst observed condition numbers were 23,400 for RQS and 3.46 for quadratic. At earlier RQS counterexamples with condition numbers 40,732 and 11,017, copying all compatible parameters into the quadratic model and evaluating at the same inputs gave condition numbers 1.43 and 1.82. This is a fixed-budget stress test and parameter replay, without equal parameter counts or equal representation capacity. The [controlled teacher study](../../research/grouped_quadratic_stage_b_protocol.md) later found improved aggregate state and log-determinant fit, while the isolated remote-response failure persisted. As with other bounded ambient corrections, a sufficiently extreme companion may still round away the entire nonlinear shift.
