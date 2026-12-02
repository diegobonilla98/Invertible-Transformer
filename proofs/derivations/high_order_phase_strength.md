# Conditioning limits for full-support balanced characters

Consider one length-\(n\) character \(k\in\{\pm1\}^n\) with the fixed balanced right inverse \(b=k/n\). For positive radii let \(R=\operatorname{diag}(r)\), \(a=n^{-1}\sum_i r_i^2\), and \(d=n^{-1}\sum_i r_i^{-2}\). The joint family may contain other characters, provided this one can be independently activated. Assume the radius-only amplitude \(A(r)\) has an absolute cap \(\rho<1\). At fixed radii the scalar Möbius angle derivative varies with phase. Its largest value is \((1+|A|)/(1-|A|)\). The conditional angular map lifted to the orthonormal Cartesian phase tangents has derivative

\[
I + (f'(k\cdot\theta)-1)(Rb)(k^\top R^{-1}).
\]

A rotation identifies the output tangents with the same coordinate basis used at the input, without changing singular values. The rank-one correction has operator norm \(|f'-1|\sqrt{ad}\). Every phase value is attainable while holding the radii fixed. Therefore an input- and size-uniform one-layer Lipschitz bound \(L\) requires

\[
\frac{2|A|}{1-|A|}\sqrt{ad}\le L+1,
\qquad
|A|\le \frac{L+1}{2\sqrt{ad}+L+1}.
\]

This applies to a dyadic full-length contrast and to the all-ones head. It applies to the logdet factor when that head is activated alone. Neither a norm-preserving action on state points nor a smooth extension by zero can evade this lower bound on the derivative correction at positive radii. Other right inverses and coupled head amplitudes require separate arguments.

## The standard Gaussian radius law

For iid circular Gaussian planes, \(r_i^2\) is exponential of rate \(\lambda\). Then \(a\to1/\lambda\) almost surely. With \(Y_i=r_i^{-2}\), the upper tail is \(1-e^{-\lambda/t}\sim\lambda/t\). The probability that any \(Y_i\) exceeds \(n\log n\) is \(O(1/\log n)\). The mean of the individually truncated variables is \(\lambda\log n+o(\log n)\), by integration of this tail. Their second moments are \(O(n\log n)\). Their sample mean divided by \(\log n\) therefore converges in probability to \(\lambda\). The probability of an omitted value vanishes, so \(d/\log n\to\lambda\) in probability for the untruncated sample.

The uniform derivative requirement then forces \(|A|=O_P((\log n)^{-1/2})\), giving at most \(O_P(1/\log n)\) conditional KL from that single head. For a uniform bound on the mean gain, truncate from below via \(\min(Y_i,n)\), whose mean is asymptotic to \(\lambda\log n\) and whose second moment is \(O(n)\). Chebyshev gives probability \(O(1/\log^2 n)\) for failing \(d\ge(\lambda/2)\log n\). The exponential radii give probability \(O(1/n)\) for failing \(a\ge1/(2\lambda)\). On this combined event the squared amplitude is \(O(1/\log n)\). Its complement is controlled by the absolute disk cap \(|A|\le\rho\). Thus the expected conditional KL is also \(O(1/\log n)\). The implemented harmonic-mean guard decays faster, proportional to \(1/\log n\) in amplitude at fixed controller strength.

## A full-support base with finite reciprocal-square moment

Instead take independent uniform phases and radial squared magnitudes with Gamma shape \(2\) and mean \(v>0\). The Cartesian density in one plane is \(4r^2\exp(-2r^2/v)/(\pi v^2)\). It is positive away from the zero point and integrates to one. The radial second and reciprocal-square moments are \(v\) and \(2/v\), respectively. The same guard \(G=4/[d(1+a)^2]\) converges almost surely to \(2v/(1+v)^2>0\). The exact dyadic map and its state-wide Lipschitz bound are unchanged. This base law gives a persistent full-order signal on typical states, at the cost of a zero-density set at the coordinate origin. A shared random choice of \(v\) is handled by conditioning on the choice. Fixed invertible linear preprocessing and a strictly positive Gaussian base do not yield this Gamma law automatically.

The result concerns phase order that grows with sequence length. A bounded-support head retains strength at Gaussian radii. A family with a number of small heads proportional to length can still yield extensive conditional KL. [Dyadic guards and uniform condition bound](extensive_character_conditioning.md) · [Independent Gamma teacher](../../src/evaluators/dyadic_phase_teacher.py)
