# Hybrid signed and antipodal detail transport

The circular variant combines full first-order Möbius angle control with an independent angular effect at the second harmonic. It preserves the original recoverable chart signature and the physical mean/detail-energy quotient. The radial variant instead adds antipodal detail-energy changes and retains the original signature. Both are exactly invertible and use the same four trainable readout slots as the original layer in the default tied mode.

## Exact maps

Use the [windowed mean-phase chart](coherent_phase_window.md), with physical mean \(u\), detail \(v\), mean-energy window \(\omega\), and recoverable signature \(\sigma\). Inside this chart, leave the original mean-spline update intact. For each normalized detail, apply three steps in this order:

1. Apply the original rational radius law \(E'=f_a(E)=E(1+a/(1+E))\), \(E=\|v\|^2/2\), with \(|a|<1\). Its exact scalar inverse is the positive quadratic branch and its planar log determinant is \(\log(1+a/(1+E)^2)\).
2. Apply either the circular second-harmonic lift or the opposed rational-axis update, as defined below.
3. Apply the original first-order angle map with arbitrary contextual complex center \(c_0\) under the original center cap. Its effective center at radius \(r\) is \(c=c_0r/(1+r^2)\).

For the circular middle step, set \(b=B r^2/(1+r^2)^{3/2}\), where \(B\) is a bounded complex control. If \(\zeta=v/r\), let
\[
\zeta'=\zeta\exp\big(i\arg(1+b\bar\zeta^2)\big).
\]
Then \((\zeta')^2=M_b(\zeta^2)\), where \(M_b(q)=(q+b)/(1+\bar b q)\). The positive real part of \(1+b\bar\zeta^2\) determines the branch. This lift preserves radius, commutes with the antipodal action, and the lift with \(-b\) is its inverse. The derivatives through the \(m=2\) covering cancel, yielding the full two-dimensional determinant
\[
J_{\rm even}=\frac{1-|b|^2}{|1+b\bar\zeta^2|^2}.
\]
At zero \(b\bar\zeta^2=B\bar v^2/(1+\|v\|^2)^{3/2}\) is smooth and vanishes quadratically, so the lift and its inverse extend with identity derivative. The first-order lift also fixes zero and has identity derivative there.

For the radial middle step, use the [bounded anisotropic actuator](coherent_phase_anisotropy.md) with opposed gains \(a_1=d,\ a_2=-d\), where \(|d|<1\). Its signed scalar components are \(g_h(s)=s\sqrt{1+h/(1+s^2/2)}\). They are conjugated by the damped axis rotation \(S_\varphi(v)=R_{\varphi/\sqrt{1+\|v\|^2}}v\). The log determinant is the sum of the two scalar log slopes, and the inverse uses the same two axis shears with the two quadratic inverses in between. This arm changes the detail energy as a function of its direction and its normal differential at zero can be anisotropic even with the first harmonic enabled.

To reverse the complete map, first apply the physical chart to the output, recompute its preserved signature, and reverse the detail stages in reverse order. Then undo the mean spline and the physical chart. The mean-spline support remains on the flat window, and the chart mean direction is preserved, so \(\sigma\) is unchanged by the core in both modes. Physical mean synthesis uses the newly obtained detail energy in either direction. If \(E_0\) and \(E_1=E_0+\Delta E\) are the two detail energies in one execution direction, the net mean rotation uses
\[
\omega\,b_{\rm phase}\left(\frac{E_1}{1+E_1}-\frac{E_0}{1+E_0}\right)
=\omega\,b_{\rm phase}\frac{\Delta E}{(1+E_0)(1+E_1)}.
\]
The implementation adds the signed energy increments from the radius and any radial middle step. The two angular steps do not enter this energy difference. This calculation avoids subtracting two nearly equal compact energies.

The ambient log determinant is the original mean-spline log slope plus the three detail contributions evaluated at their respective stage states. The outer chart determinants remain one. At fixed signature each detail update is local to one plane, and the derivatives through recovery lie in the same strict block triangle as before. Both directions use linear work in sequence length for fixed attention widths and a finite number of parallel pair stages.

The circular mode retains the full quotient of physical means and detail energies as an angle-independent bijection. It therefore changes conditional angular likelihood without lifting radial angular blindness. At a coherent pair its zero detail is preserved and its transverse scale remains scalar. The radial mode only preserves the signature \(\sigma\), since physical mean synthesis can now depend on detail angle through its new energy.

## Exact circular density with a signed dipole

Fix the output quotient of one circular layer and assume the base detail angle conditionally uniform. Such conditioning determines the input and intermediate radii and thus \(b,c\). After the order-two lift, the angle density relative to uniform is the Poisson kernel at \(b\) on the doubled phasor:
\[
k_b(\zeta^2)=\frac{1-|b|^2}{|1-\bar b\,\zeta^2|^2}.
\]
If \(s^2=b\), then \(k_b(\zeta^2)=[k_s(\zeta)+k_{-s}(\zeta)]/2\). This follows by adding the two rational denominators. Applying \(M_c\) sends each harmonic measure to a harmonic measure at the image of its center. Thus the exact one-layer conditional density is the equally weighted mixture with centers
\[
\lambda_\pm=M_c(\pm\sqrt b).
\]
No mixture label is drawn or passed to the inverse; the density comes from a single deterministic angle diffeomorphism. The moments obey
\[
m_k=\tfrac12(\lambda_+^k+\lambda_-^k),\quad
m_1=\frac{c-\bar c b}{1-\bar c^2 b},\qquad
m_2-m_1^2=\frac{(1-|c|^2)^2\,b}{(1-\bar c^2b)^2}.
\]
The final gap is nonzero exactly when \(b\ne0\), for all admissible \(c\). At \(c=0\) the odd moments vanish and \(m_2=b\). The first-moment differential in \(c\) at zero is \(c\mapsto c-b\bar c\), with positive real determinant \(1-|b|^2\). Thus a second-harmonic deviation from the single-Poisson law can coexist with full two-dimensional signed first-harmonic control.

This is a finite-dimensional conditional family. For example, an exactly antipodal target requires \(m_1=0\), which forces \(c=0\) in this single layer. A nonuniform target whose log density is proportional to \(\cos2\theta\) has only that frequency in its log density. The squared Poisson kernel has additional even log harmonics whenever \(b\ne0\), so the two cannot coincide. Alternation in a deeper stack can generate a different angle family. This one-layer result gives neither angular universality nor an improvement guarantee for a fitted natural-domain density.

There is a direct conditional likelihood gain against the earlier elliptical witness. Holding its full quotient marginal fixed, use the witness with covariance eigenvalues \((2,.5)\), set \(c=0\), and align \(B>0\) with the principal axis. At detail energy \(E\) the target axial von Mises concentration is \(\kappa=.75E\), while \(b=B\,2E/(1+2E)^{3/2}\). The expected hybrid log density relative to uniform is
\[
\log(1-b^2)+2\sum_{n\ge1}\frac{b^n}{n}\frac{I_n(\kappa)}{I_0(\kappa)}.
\]
The derivative at \(B=0\) is positive for \(E>0\). For the admissible fixed \(B=.4\), the integrated conditional KL is \(0.1346287\) nats per detail versus \(0.2100716\) for the best original Poisson conditional. This is a gain of \(0.0754430\) nats per detail with the quotient marginal held fixed, not a guarantee of joint likelihood after also fitting that marginal.

## Conditioning and readout budget

The angle guard \(r^2/(1+r^2)^{3/2}\) is bounded by \(2/(3\sqrt3)\). Its product with \(r\) and the radial derivative weighted by \(r\) are bounded. Hence the contextual angle response has bounded Cartesian magnitude and the fixed-parameter polar derivative has bounded radial shear, with angular diagonal uniformly bounded away from zero for a fixed center cap. The same holds for the reverse lift. The original radius and first-order angle stages already have these bounds. The radial variant uses the bounded scalar/axis derivative proof for the anisotropic actuator. Fixed cutoffs and bounded conditioner derivatives yield a length-uniform per-layer forward and inverse bound by multiplying these stage bounds. No new condition on output recovery is required.

The tied mode keeps four logits. The original logits independently control the mean-spline strength, radial strength and real and imaginary first-order center. Antipodal contrast shares the mean-spline logit, and its axis is a bounded smooth function \(2\arg_{\rm limit}\sigma_x\sigma_y\) of the recovered local signature. The independent mode adds two logits for contrast and axis, increasing the default parameter count from 368 to 412. A fixed readout-size comparison therefore has a known amplitude tie. Setting the anisotropy limit to zero on the four-logit arm is an exact legacy bypass. Turning off \(\texttt{detail\_angle}\) disables the first-order angle alone and permits an even-only circular control.

## CPU verification and relation to prior work

At common small ambient fixtures the four configurations passed both inverse directions, full Cartesian Jacobians, independent complex/quadratic detail formulas and parameter finite differences. Maximum FP64 state closure was \(6.67\times10^{-16}\), full log-determinant disagreement \(1.34\times10^{-15}\), and parameter derivative disagreement \(9.03\times10^{-11}\). Densities read from the inverse angle slope agree with the exact two-Poisson mixture within \(1.45\times10^{-15}\). In the combined control \(|m_1|=0.43641\) and \(|m_2-m_1^2|=0.11135\); the even-only fixture has \(|m_1|<4\times10^{-17}\) and \(|m_2|=0.16484\). [Implementation](../../src/candidates/coherent_phase_hybrid.py) · [CPU audit](../../experiments/coherent_phase_hybrid_checks.py) · [Results](../../experiments/results/coherent_phase_hybrid_checks.json)

Möbius transport of circular Cauchy distributions is established. The contribution here is its exact lifted composition in a recoverable physical chart, with a specific two-component angle law, constant-work bidirectional execution and an explicit matched-budget readout trade-off. This result is independent of the separately run natural-domain comparisons. [Circular Cauchy under Möbius maps, McCullagh](https://www.stat.uchicago.edu/~pmcc/pubs/paper28.pdf) · [Circle flows, Rezende et al.](https://proceedings.mlr.press/v119/rezende20a.html)
