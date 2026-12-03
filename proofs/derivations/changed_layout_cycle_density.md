# A density separation for complementary cycle layouts

The teacher separates adaptive allocation from every fixed orthogonal lift restricted to two supplied layouts, even after arbitrary refitting of radius-dependent quotient amplitudes. Both layouts contain the same number of interacting characters. The separation concerns these layouts and radius-preserving flow primitives. Other layouts, phase-dependent conditioners, and general invertible feature couplings lie outside the fixed comparison class.

## Complementary layouts and teacher

Take \(m\ge2\) adjacent pairs of complex planes, indexed cyclically. In pair \(i\) let \(s_i=e_{i,+}+e_{i,-}\) and \(d_i=e_{i,+}-e_{i,-}\). The row frames have rows \(K_i=s_i+d_{i-1}\) and \(L_i=s_i-d_{i-1}\). Swapping the two physical planes in every pair conjugates the first layout into the second. The relations \(KK^\top=LL^\top=4I\) and \(KL^\top=0\) follow from disjoint pair supports and \(s_i^\top d_i=0\). Stacking the two frames gives a full-rank integer matrix. It maps the full phase torus onto the joint character torus, and the initial joint quotient distribution is Haar.

The radial base uses independent bivariate Gaussian pairs of log radii with means \((-1)^i(0.55,0.55)\), a shared normal term of standard deviation \(0.33\), and independent terms of standard deviation \(0.11\). Both Cartesian coordinates within a complex plane share its radius. The \(2m\) base phases are independent uniform conditionally on the radii. The Cartesian log density includes a factor \(-2\sum_p\log r_p\) from converting the log radii and angles. The exponentiated radii have full support on \((0,\infty)^{2m}\).

The teacher first moves each \(K\) quotient by a circle Möbius map with center \(A_i(r)\), using the fixed orthogonal lift \(K^\top/4\). It then moves the \(L\) quotients with centers \(C_i(r)\) and the adaptive lift \(B_L=WL^\top(LWL^\top)^{-1}\), where \(W\) has equal entries on the two physical planes of each pair. The explicit evaluator uses

\[
w_i=(0.24^2+0.65r_{i,+}^2+0.35r_{i,-}^2)^{-1.17}.
\]

The centers have analytic radial envelopes, local trigonometric responses, bounded global radial context, and two seed-specific axes. Every center has modulus strictly below one. These weights and responses are chosen directly, independent of the learned implementations.

With pair-shared weights the inverse mass matrix is diagonal. Two identities give the quotient interaction:

\[
(LWL^\top)_{ii}=2(w_i+w_{i-1}),\qquad
(KB_L)_{ii}=\kappa_i=\frac{w_i-w_{i-1}}{w_i+w_{i-1}},
\]

and all off-diagonal entries in both identities vanish. Thus an angular increment in \(L_i\) additionally rotates \(K_i\) by \(\kappa_i\) times that increment. The physical allocation and both compositions are explicit. The inverse undoes the adaptive \(L\) step before the fixed \(K\) step, using the same parameters evaluated on the conserved radii. The two log determinants sum the standard Möbius angular corrections. All density claims and smooth bijections here concern positive radii, a full-measure domain for the teacher. Its radial density is zero where an entire complex plane vanishes.

## Normalized joint law and fixed controls

Write \(\Delta_c(q)=-2\arg(1+\overline c q)\) for the Möbius angle increment and \(P_c(q)=(1-|c|^2)/|1-\overline c q|^2\) for its output density relative to uniform circle measure. In the first step, the \(K\) quotients become independent \(P_{A_i}\) variables, while the \(L\) quotients remain independent uniform. Write \(U_i\) and \(Y_i\) for the final \(K,L\) quotients and \(V_i=e^{-i\kappa_i\Delta_{-C_i}(Y_i)}\). Given all radii, the pairs \((U_i,Y_i)\) are independent and satisfy

\[
Y_i\sim P_{C_i},\qquad U_i\mid Y_i\sim P_{A_i V_i}.
\]

The character-space density is the product of those normalized factors. Pullback by the joint quotient map against full Haar gives a normalized density on the physical torus. Equivalently, compose the two invertible angular maps and use the exact Jacobian. The evaluator's separate conditional-density expression replaces that inverse computation, and includes the normalized radial Cartesian factor.

The matched fixed \(K/L\) control has the same radii, layouts and centers, with independent \(P_{A_i}\) and \(P_{C_i}\) quotients. The matched same-layout \(K/K\) control uses both centers on \(K\) and leaves \(L\) uniform. Its center in \(K_i\) is \((A_i+C_i)/(1+\overline C_i A_i)\), because a circle automorphism takes a Poisson measure to the Poisson measure centered at its image. Both controls have exact normalized scores. A third control approximates the optimal product of marginals by averaging the conditional \(K\) centers over an equally spaced grid in the original uniform \(L\) phase. At each grid size this is a finite normalized mixture, with the exact continuous marginal obtained as the grid is refined.

Even arbitrary radius-only amplitude refitting in any fixed-depth \(K/L\) stack preserves conditional independence of its two quotient banks. A fixed \(K\) layer moves its own quotient while its displacement is annihilated by \(L\), and vice versa. Each such layer acts on only its original quotient conditional on the radii. Consequently the following obstruction also applies to the wider class of conditionally factorized quotient densities. That wider class permits arbitrary learned marginals.

## A mixed Fourier moment and analytic KL floor

The Poisson first moment is its center, so \(E[U_i\mid Y_i,r]=A_iV_i\). Put \(M_i=E[V_i\mid r]\). Then

\[
E[U_i\overline V_i\mid r]-E[U_i\mid r]E[\overline V_i\mid r]
=A_i(1-|M_i|^2).
\]

Each conditionally factorized control has zero covariance for this observable, including after refitting either marginal. The teacher's covariance is nonzero whenever \(A_i,C_i,\kappa_i\) are nonzero. The positive-radius law and continuous nondegenerate pair weights give this almost surely. For repeated independent phase samples on a fixed radial realization, differencing pairs of \(U_i,V_i\) gives an unbiased covariance estimator. This is an evaluation intervention using the known teacher, separate from ordinary unpaired likelihood training.

The reference \(L\) phase \(b\) is uniform before its Möbius update. Hence \(V_i=e^{i\kappa_i\Delta_{C_i}(b)}\), where the law of the increment is invariant to the phase of \(C_i\). Expanding the numerator and denominator with the binomial series and integrating matching powers of \(b\) gives

\[
M_i=\mathbb E\!\left[\left(\frac{1+C_i\overline b}{1+\overline C_i b}\right)^{\kappa_i}\right]
={}_2F_1(-\kappa_i,\kappa_i;1;|C_i|^2).
\]

The power uses the continuous logarithms of the numerator and denominator in the right half-plane. The resulting series is absolutely convergent for the stated centers. It is real by the symmetry of the reference phase.

The optimal factorized conditional quotient model has gap \(\sum_i I(U_i;Y_i\mid r)\). Mapping physical phases to the two quotient banks can only decrease KL. The decomposition into radial and conditional phase KL therefore also gives this lower bound, averaged over the teacher radii, for physical densities with conditionally factorized quotients. For each pair, the variational bound \(|E_P[U]-E_Q[U]|\le2\,\mathrm{TV}(P,Q)\) and Pinsker's inequality give

\[
I(U_i;Y_i\mid r)
\ge \frac12|A_i|^2(1-|M_i|^2).
\]

The right side is a positive computable lower bound even against refitted fixed allocations. An arbitrary \(K/K\) stack additionally incurs \(\sum_i D(P_{C_i}\|\mathrm{Haar})=\sum_i -\log(1-|C_i|^2)\), since it cannot change the \(L\) marginal. The exact product gap can also be written as \(\sum_i[-\log(1-|A_i|^2)-D(p_{U_i\mid r}\|\mathrm{Haar})]\), where \(p_{U_i\mid r}\) is the continuous mixture above. The evaluator estimates this expression using circular quadrature and reports it separately from the analytic lower bound.

## Identifying the relative metric at fixed radii

With the character rows and their signs fixed, the joint conditional law identifies \(C_i=E[Y_i\mid r]\). If \(C_i\ne0\), take \(y_0=C_i/|C_i|\), where \(\Delta_{-C_i}(y_0)=0\), and recover \(A_i=E[U_i\mid Y_i=y_0,r]\) from the continuous conditional first moment. If also \(A_i\ne0\), the ratio of that conditional first moment to \(A_i\) is \(e^{-i\kappa_i\Delta_{-C_i}(y)}\). The angle increment is continuous, nonconstant and zero at \(y_0\). Equality of two such curves forces \((\kappa_i-\widetilde\kappa_i)\Delta_{-C_i}(y)\) to be a continuous integer multiple of \(2\pi\) that vanishes at \(y_0\), so \(\kappa_i=\widetilde\kappa_i\). When all pairs are visible, their recovered values satisfy \(2\operatorname{atanh}\kappa_i=\log w_i-\log w_{i-1}\) and \(\sum_i\operatorname{atanh}\kappa_i=0\). Integrating the differences around the cycle recovers the log weights up to a common additive term at each fixed \(r\). This is conditional population identifiability in the supplied two-stage model. It gives no finite-sample weight estimator or recovery with unknown frames.

## Independent numerical checks

At four, six, eight and sixteen planes, direct conditional likelihood matched the inverse change-of-variables calculation. Tests also used independently drawn destination states, full FP64 autodiff determinants in both directions, the matched fixed allocation, and an independent bivariate normal calculation for the log-radius density. The largest observed absolute discrepancy across the inverse, likelihood and determinant checks was \(7.55\times10^{-15}\). On 256 sampled length-32 radii using the default seed, the mean analytic lower bound and quadrature product gap were 0.006119 and 0.015518 nats per Cartesian coordinate. The sequence-level quadrature values agreed within \(10^{-9}\) from 48 to 80 nodes. On a fixed four-plane radial example, 32,768 independent phase draws agreed with the two analytic mixed covariances within 0.00494 in absolute value. These are CPU checks on the independent teacher, with learned comparisons left to their own runner. [Teacher and controls](../../src/evaluators/changed_layout_cycle_teacher.py)
