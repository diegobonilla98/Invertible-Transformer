# A windowed signed-phase chart with coherent mean motion

## Exact chart and inverse

Use orthonormal mean and detail planes \(u,v\) of each physical pair. Set \(E=\|u\|^2/2\) and \(e=\|v\|^2/2\). Choose a \(C^1\) window \(\omega(E)\) that vanishes near zero and outside a finite upper energy and equals one on a closed movement interval \([E_1,E_2]\). Let \(b(e)\) be a bounded smooth phase function. Define the same window inside the phase shear and the donor signature:

\[
C(u,v)=\big(e^{-i\omega(E)b(e)}u,v\big),\qquad
\sigma(u,v)=\omega(E)\frac{C_1(u,v)}{\|u\|}.
\]

Set \(\sigma=0\) at \(u=0\). The shear does not move either energy. It inverts by changing the sign in the exponent. The signed representation changes sign under simultaneous reversal of the physical pair. In particular with \(b(0)=0\), a nonzero coherent donor on the plateau supplies its signed unit mean direction.

Work in the shear chart and compute all contextual controls from the bank of \(\sigma\) values. For each pair, let \(E'=f(E)\) be a strictly increasing mean-energy map with movement supported inside \([E_1,E_2]\). Its parameters can depend on the recovered bank. Let detail energy use

\[
e'=R_a(e)=e\left(1+\frac{a}{1+e}\right),\qquad |a|\le\rho<1 .
\]

One can replace \(e\) by \(e/e_*\) in this rational envelope for any fixed \(e_*>0\) without changing the construction. Its derivative is \(1+a/(1+e)^2\); the stable quadratic inverse follows from \(e^2+(1+a-e')e-e'=0\). The mean direction in this chart is preserved. An optional smooth angular Möbius lift on detail has a radius-dependent guard and is applied at \(e'\). Finally apply \(C^{-1}\). The product is \(F=C^{-1} G C\).

The mean movement stays within the window plateau, and any energy in its collars is unchanged, so \(\omega(E')=\omega(E)\). Therefore the signature bank is identical after \(G\). For inversion first shear the physical output by \(C\), recover the bank, reverse the detail harmonic at output detail energy, then reverse both radial laws. Finally undo the shear. This uses exactly the same learned context. All expressions extend through \(u=0\) and \(v=0\). The mean scale is identity near \(u=0\), and the detail scale is \(\sqrt{1+a/(1+e)}\) without division by a vanishing radius.

On the regular set represent a pair by its two energies and two angles in the shear chart. Place the mean angle and any inactive mean energy first. The contextual derivatives through signatures enter only from these fixed coordinates, since the windows are flat at every moving mean energy. Detail energy and detail angle follow, and both shear maps are unit-determinant translations of one angle at fixed energies. The full Cartesian log-determinant is

\[
\sum_i \big[\log f_i'(E_i)+\log R_{a_i}'(e_i)
+\log D_{\theta_v}M_i(\theta_{v_i};e_i')\big].
\]

There are no polar volume factors because the planes use energy coordinates \(r\,dr=dE\). Continuity gives the same formula at the zero and support seams. At \(v=0\) the detail derivative determinant is \(1+a\), with the guarded angular derivative equal to one.

## Conditioning uniform in pair count

Assume the fixed functions have finite constants

\[
U_0=\sup_r r|\omega(r^2/2)|,\quad U_1=\sup_r r^2|\omega'(r^2/2)|,\quad
B_0=\sup_e|b(e)|,\quad B_1=\sup_e\sqrt{2e}|b'(e)|.
\]

The forward and inverse shear have operator norms at most

\[
L_C=1+\sqrt{(U_1B_0)^2+(U_0B_1)^2}.
\]

Indeed, differentiating the Cartesian complex product gives an orthogonal linear term plus the rank-one term from the scalar exponent, multiplied by \(\|u\|\). The two terms inside the square root bound its mean and detail gradient contributions. A bank of identical independent charts has the same bound. The signature as a function of its shear-chart mean has radial and tangential derivative magnitudes \(r|\omega'(r^2/2)|\) and \(|\omega(r^2/2)|/r\), with orthogonal images. Their maximum over \(r>0\) is a finite \(L_\sigma\).

For any scalar radial energy map \(g\) with \(m\le g'\le M\) and \(g(0)=0\), its Cartesian radial and tangential derivative magnitudes are \(g'/\sqrt{g/E}\) and \(\sqrt{g/E}\). Hence they lie between \(m/\sqrt M\) and \(M/\sqrt m\). The detail map has these bounds with \(m=1-\rho\) and \(M=1+\rho\). Its Cartesian parameter derivative has norm at most

\[
\sup_r \frac{r}{2(1+r^2/2)\sqrt{1-\rho}}=\frac1{2\sqrt{2(1-\rho)}}.
\]

The inverse has the corresponding product with the fixed-parameter inverse derivative norm, by differentiating the inverse identity. For scale \(e_*\), the forward parameter bound acquires a factor \(\sqrt{e_*}\). A compact spline with uniformly bounded slopes and parameter derivatives obtains the same type of forward and inverse Cartesian bounds because it is identity near the origin and outside its compact support.

For angular order \(m\), a sufficient guard is \(H_m(r)=(r/\sqrt{\tau^2+r^2})^m/\sqrt{1+r^2}\) multiplying a context-bounded complex center. It gives a smooth Cartesian extension at zero, \(\sup_r r H_m(r)<\infty\), and bounded \(r|H_m'(r)|\). In polar tangent units the angular Jacobian has bounded radial shear, a positive angular diagonal bounded away from zero by the center cap, and a bounded Cartesian contextual derivative. Negative-center inversion has the same bounds.

Let \(L_{\rm controller}\) bound the Euclidean Jacobian of the full context readout independently of pair count. This hypothesis can be verified for a fixed-width bounded normalized attention bank when its block Jacobian has bounded row and column sums. Let \(M_\pm\) bound the fixed-context core derivative norms for each direction, and let \(P_\pm\) bound the corresponding context-parameter derivative norm of one pair. Direct block norms, the chain rule, and the recovered signature in both directions give

\[
\|DF^{\pm1}\|\le L_C^2\big[M_\pm+P_\pm L_{\rm controller} L_\sigma\big].
\]

These are uniform global per-layer bounds under the stated assumptions. They need no activation cache and do not provide a depth-independent bound.

## Tail counterexample and coherence

If the donor signature uses the window, but the phase shear omits it, a recipient whose physical mean norm grows unboundedly can still be controlled by another donor. Fix such a donor and the recipient detail energy \(e>0\). For large recipient means their own mean-energy update is identity. Their direction changes by \(b(R_a(e))-b(e)\), and a derivative of the rotated mean through the remote readout has magnitude

\[
\|u\|\left|b'\big(R_a(e)\big)\frac{e}{1+e}\,D_{\rm donor}a\right|.
\]

A point with nonzero derivative in the absolute value therefore gives an unbounded ambient derivative as \(\|u\|\) grows. Windowing the signature alone is insufficient. Placing the same recoverable window inside the shear makes the derivative vanish in this tail. Alternatively one can gate the detail radial readout by the mean window, which gives up detail radial changes there. A detail angular actuator without the large-radius decay likewise permits an unbounded contextual derivative proportional to the detail radius.

The chart preserves the zero-detail submanifold in both directions. It can change coherent mean amplitude on its plateau but it preserves the mean angle at zero detail. For positive local energies let \(\eta=e/(E+e)\). If \(f'\ge m_u>0\), then

\[
\eta'\le\frac{(1+\rho)\eta}{m_u(1-\eta)+(1+\rho)\eta}.
\]

This follows from \(e'\le(1+\rho)e\) and \(E'\ge m_uE\); the two angular operations leave both energies unchanged. In a bounded mean window, if \(b'\) is bounded near zero then the physical mean angle increment is \(O(e)\) as \(e\downarrow0\). Thus the signed invariant grants coherent mean scaling while preserving both exact and approximate coherence.

## Independent numerical fixture

The independent CPU fixture uses a bounded rolled ring readout, a compact piecewise-quadratic mean spline, rational detail scale, and a guarded first-order detail angle map. At two, four, eight, sixteen and thirty-two pairs in both directions, a coherent test recipient preserved its detail bit-exactly and its mean moved by about .139 in dimensionless norm. Maximum ambient AD log-determinant error was \(2.11\times10^{-15}\), state closure \(6.67\times10^{-16}\), signature error \(2.23\times10^{-16}\), and inverse Jacobian product defect \(1.12\times10^{-15}\). Sampled forward and inverse spectral norms remained below 3.66. Those sampled norms illustrate the analytic hypotheses rather than certifying an unrestricted architecture bound.

In the unwindowed shear counterexample, increasing the recipient mean norm from 10 to \(10^6\) increased the donor-mean to recipient-mean Jacobian norm from .5351 to \(5.35\times10^4\). The windowed counterpart had exactly zero cross-derivative for all tested mean norms greater than four.

[Independent CPU fixture](../../experiments/coherent_phase_window_checks.py) · [Archived checks](../../experiments/results/coherent_phase_window_checks.json) · [Raw and calibrated wind geometry](monomial_coherence_obstruction.md)
