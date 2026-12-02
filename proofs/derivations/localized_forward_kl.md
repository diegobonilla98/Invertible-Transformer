# Forward KL with an exact annular localization

## Result and scope

Fix \(m\ge2\) complex planes and a smooth strictly positive base density \(p_0\) on \(\mathbb R^{2m}\). For every open positive annular product, the explicit localized phase and radial maps below give exact bijections that equal identity outside that product. Allow their finite compositions and allow the product to depend on the target and approximation tolerance. For every Lebesgue density \(q\),

\[
\inf_F D_{\rm KL}(q\,\|\,F_\#p_0)=
\begin{cases}
0,& D_{\rm KL}(q\,\|\,p_0)<\infty,\\
\infty,& D_{\rm KL}(q\,\|\,p_0)=\infty.
\end{cases}
\]

The sufficiency result uses new common support gates and a smooth compact radial translation chart. Existing compact radial splines and phase maps motivate the construction. The original, ungated phase and compact-spline stack only has the obstruction proved below and the earlier [total variation result](annular_ambient_control.md). The localized approximation is a single deterministic flow with an explicit inverse and exact full log determinant. It uses no mixture correction or extra variable. The proof concerns fixed \(m\), independent local addressing, a connected schedule of relative matchings, and potentially large depth.

## Why the original Gaussian stack cannot cover all targets in KL

For any one finite stack of the original radial and phase layers from the ambient theorem, let \(B\) exceed the largest spline cutoff across all layers. Each original-plane radius above \(B\) is fixed in both directions. Each radius at most \(B\) stays at most \(B\), because the scalar radial maps fix their endpoints and are monotone. Phase steps preserve every radius. Therefore

\[
\left|\|F^{-1}(z)\|^2-\|z\|^2\right|\le mB^2.
\]

Each phase step with disk amplitude bounded below one has bounded log determinant. Each radial step with slope bounds away from zero has bounded log determinant since the moving radii lie in a bounded interval separated from zero. A finite composition has a global bound depending on its parameters and depth. For a standard Gaussian \(p_0\) these facts bound \(\log((F_\#p_0)/p_0)\) globally. Consequently finite forward KL to any such model is equivalent to finite forward KL to \(p_0\). For example a Cauchy factor of infinite second moment with finite differential entropy has infinite KL to every original finite model. This is a scope result for the specified phase and compact-spline atoms in one fixed plane decomposition.

For a Gaussian base the same finite-entropy obstruction holds for any global \(C^1\) bi-Lipschitz flow, even if it changes the plane decomposition. Its density \(p_F\) has a finite exponential square moment for sufficiently small \(t>0\), by the Lipschitz upper bound on \(\|F(z)\|\). If \(D_{\rm KL}(q\|p_F)<\infty\), the entropy inequality applied to \(t\min(\|x\|^2,R)\), then \(R\to\infty\), gives a finite second moment under \(q\). The bi-Lipschitz and inverse determinant bounds give \(\left|\log(p_F/p_0)(x)\right|\le C_F(1+\|x\|^2)\), so \(D_{\rm KL}(q\|p_0)<\infty\). The converse follows by the same reasoning starting from \(p_0\). This extension is separate from the stronger bounded log-ratio of the original radial stack.

The same bounded log-ratio obstruction holds for every localized finite composition under the stated general \(p_0\): it is the identity off one compact product, and \(p_0\), its transformed density, and both determinants are positive and continuous on the compact closure. For any bounded log-ratio, the difference between the two log likelihoods integrates to a finite number under \(q\), even if its KL is infinite.

## Exact maps with a common annular support

Let \(\mathcal A=\prod_{i=1}^m(a_i,b_i)\times\mathbb T^m\) in positive polar coordinates, \(0<a_i<b_i<\infty\). Let \(u_i=(r_i-a_i)/(b_i-a_i)\). Define

\[
\gamma_i(r_i)=
\begin{cases}
\exp(4-1/[u_i(1-u_i)]),&0<u_i<1,\\
0,&\text{otherwise},
\end{cases}
\qquad G(r)=\prod_i\gamma_i(r_i).
\]

These are smooth with endpoint derivatives of every order zero. The chosen value reader \(h_i(r_i)=\tanh(\lambda r_i^2/(1+r_i^2))\), \(\lambda>0\), is strictly monotone with positive derivative throughout the box closure. It has the same one-channel interpretation as in [simultaneous phase control](radial_parameter_phase_control.md).

Use the local first-order Möbius map at \(i\) with complex amplitude \(tG\) or \(tGh_i\), for \(|t|<1/2\). The map on the unit phasor is \(\zeta\mapsto (\zeta+A)/(1+\overline A\zeta)\), where \(A\) is the gated complex amplitude. No radius changes. A shared relative action on disjoint oriented edges uses \(A=tG^2\) and the symmetric half-angle split. At \(i,j\), put \(d=A e^{-i(\theta_i-\theta_j)}\) and add \(\arg(1+d)\) to the first angle and subtract it from the second. Its relative angle is updated by the same circle Möbius map. Each phase action is inverted by negating \(t\), and its angular Jacobian contribution on each changed plane or edge is the scalar Möbius derivative. The angular determinant equals the ambient determinant because all radii stay fixed. Its extension by identity across the boundary of \(\mathcal A\) is smooth by flatness of \(G\). Thus the action is globally defined even where phase coordinates do not exist.

For radial action at \(i\), define

\[
s(u)=\frac{2u-1}{u(1-u)}, \qquad
H_i(r_i)=\sinh(s(u_i)),\qquad
s^{-1}(v)=\tfrac12\left(1+\frac{v}{2+\sqrt{4+v^2}}\right).
\]

The chart \(H_i:(a_i,b_i)\to\mathbb R\) is increasing and onto, with inverse obtained by applying \(\operatorname{arsinh}\), then \(s^{-1}\), then the affine conversion to \(r_i\). Hold every other radius and all angles fixed and translate the chart by

\[
H_i(r_i')=H_i(r_i)+t\,c_{i,k}(\theta_i)\prod_{j\ne i}\gamma_j(r_j),
\quad
c_{i,1}(\theta)=\tanh(\lambda\cos\theta),\quad
c_{i,2}(\theta)=\tanh(\lambda\sin\theta).
\]

Use the identity if \(r_i\notin(a_i,b_i)\). The translation reads invariants, so negating \(t\) gives the inverse. The exact ambient factor is \(H_i'(r_i)r_i'/[H_i'(r_i')r_i]\) on the active interval and one elsewhere. Off-diagonal derivatives of the translation in fixed variables do not enter the determinant. The radial vector field has coefficient \(q_i(r_i)=1/H_i'(r_i)=(b_i-a_i)\operatorname{sech}(s(u_i))/s'(u_i)\) multiplied by the fixed translation readout. It is smooth and flat at both endpoints: derivatives inside are bounded by powers of the reciprocal endpoint distance times \(\exp(-|s(u_i)|)\). Extend it by zero. The chart formula is its exact finite-time flow. This gives a smooth global map at interval boundaries and requires no numerical integration. Stable evaluation of the chart shift can use a scaled \(\sinh\) expression, since direct evaluation can overflow close to a flat endpoint.

All three kinds of maps fix the complement of the same \(\mathcal A\) pointwise and preserve \(\mathcal A\). Gates, projection-value selections and disjoint matchings need only linear work in plane count for these proof controls. Each fixed atom is bi-Lipschitz by smooth invertibility and compact support. This construction establishes no uniform distortion bound as depth or target demands increase. In finite precision, a product of very small gates can underflow, especially with many planes. Smooth gates with inner plateaus may replace the displayed bump while retaining all proofs.

The [PyTorch implementation](../../src/candidates/localized_phase_radial.py) uses a common radial interval across planes. This suffices for the theorem since one such interval encloses any compact target support in the coordinate-positive set. Its shifted adjacent matchings can cover a connected graph. Endpoint corrections that underflow in the working precision are rounded to the identity before taking reciprocals, avoiding NaN gradients when the span is large. A precision-dependent disk margin and stable logarithm keep the Möbius code finite at the tested near-singular amplitudes. Reduced-precision inputs are computed internally in FP32 and cast back.

## Weighted angular generation on the whole closed support

Work in the complexified Lie algebra of the primitive tangent fields. Denote \(E(\omega,v)=e^{i\omega\cdot\theta}v(r)\cdot\nabla_\theta\) and normalize brackets by dividing by \(i\), as in the graph phase theorem. Since the angular fields are vertical, their coefficients in \(r\) multiply under brackets with no radial differentiation. Available local fields are \(E(\pm e_i,G e_i)\) and \(E(\pm e_i,Gh_i e_i)\). Relative fields have modes \(E(e_i-e_j,G^2(e_i-e_j))\) and conjugates, up to fixed scalar factors. Shared-bias matching sums suffice, because the bracket with a local field at \(j\) removes all other disjoint edges.

For completeness one can obtain weighted pure angle modes without making a division that is singular at the boundary:

1. Bracket a relative edge with \(E(e_j,G e_j)\) to get \(E(e_i,G^3(e_i-2e_j))\). Bracket on the right with \(E(e_i,G e_i)\) to cancel the \(i\)-component, obtaining \(E(2e_i,2G^4 e_j)\). Bracket on the right with \(E(-e_i,G e_i)\) and rescale to get the shear \(E(e_i,G^5 e_j)\). Conjugating the relative frequency and swapping the endpoint roles gives the other directed shear. The bracket-path construction of the [graph phase theorem](joint_phase_controllability.md) then gives weighted pure first-harmonic shears in either direction between every distinct pair, with positive powers of \(G\).
2. Obtain a local second harmonic at \(i\) using an incident edge. Write \(A=E(e_i,G^5e_j)\), \(B=E(e_j,G^5e_i)\), and \(L_\pm=E(\pm e_j,G e_j)\). The double bracket \(T=[A,[A,L_+]]\) has frequency \(2e_i+e_j\) and vector \(G^{11}e_j\). With \(U=[L_-,T]/2\), the bracket \([U,B]\) has that frequency and vector \(G^{17}(e_i-2e_j)\). The zero-frequency field \(G^2\partial_{\theta_j}\) follows from the opposite first local modes. Its third adjoint on \(T\) gives \(G^{17}e_j\) at the same frequency. Adding twice that field cancels the \(j\)-component. Bracketing on the left with \(L_-\) leaves a local \(2e_i\) mode with vector \(G^{18}e_i\).
3. All higher local wave numbers follow by first-harmonic induction with positive powers of \(G\). For \(n>1\), a pure \(n e_i\) shear to \(j\) follows by bracketing the first shear with the \((n-1)e_i\) local field at \(i\), and rescaling. Complex conjugation gives the negative wave numbers. For a target vector direction \(e_k\), start at a nonzero local \(k\)-frequency. Successive brackets with these pure shears in the same vector direction add any donor frequencies without changing direction. An opposite local bracket removes the carrier \(k\)-frequency if necessary. This constructs \(E(\omega,G^{a(\omega,k)}e_k)\) for every angular frequency and output direction, for some positive integer \(a(\omega,k)\).

To supply arbitrary smooth compact-supported radial coefficients, set \(s_0=G^2\) and \(s_i=G^2h_i\). Opposite local first harmonics also give the constant-angle fields \(s_0\partial_{\theta_i}\) and \(s_i\partial_{\theta_i}\). For an angular carrier \(\nu\) with no zero components, their adjoints multiply by \(s_0,s_i\) up to nonzero constants. Therefore all polynomials in \((s_0,\ldots,s_m)\) can be applied to that carrier.

Given a target Fourier term \(E(\omega,f(r)e_k)\) with \(f\) compactly supported strictly inside the radial box, temporarily replace zero components of \(\omega\) by one. Apply a polynomial multiplier on that all-nonzero carrier, then remove the extra nonrecipient frequencies with opposite weighted shears and the recipient frequency, if needed, with the opposite weighted local harmonic. These removals multiply the coefficient by an additional fixed power of \(G\) and a nonzero constant. Thus the needed multiplier equals \(f(r)/G^a\) for a known \(a>0\). Extend this ratio as zero near the boundary and view it as a smooth compact-supported function \(b(h)\) using the strictly monotone radial coordinates. On the image of the boxed radii, the multiplier is the restriction of the smooth function

\[
B(s_0,\ldots,s_m)=\zeta(s_0)b(s_1/s_0,\ldots,s_m/s_0),
\]

where \(\zeta\) vanishes near zero and is one on the \(s_0\)-image of the support of \(f\). The function is set to zero around \(s_0=0\). Smooth polynomial approximation to \(B\), with all prescribed finite derivatives on an enclosing rectangle, gives the desired radial multiplier in angular-field closure. Dividing by the weight is only part of this existence argument. The primitive evaluations contain no such division. Fourier approximation in \(\theta\) now shows that every smooth compact-supported vertical field is in the global \(C^\infty\) closure on the closed support box.

## Ambient generation and exact preserved tails

The localized radial tangent is \(Y_{i,k}=Q_i(r)c_{i,k}(\theta_i)\partial_{r_i}\), where \(Q_i=q_i(r_i)\prod_{j\ne i}\gamma_j(r_j)\) is positive throughout the open box. The bracket of \(f(r,\theta)\partial_{\theta_i}\) with \(Y_{i,k}\) has radial component \(Q_i f c_{i,k}'\) and vertical component \(-Q_i c_{i,k}\partial_{r_i}f\). For a compact-supported radial target coefficient \(b(r,\theta)\), let \(f_k=b c_{i,k}'/[Q_i\sum_\ell(c_{i,\ell}')^2]\) on its support and extend by zero. Both are smooth compact-supported, as the denominator has a positive minimum on that support. Angular generation supplies them, and likewise supplies the vertical fields needed to cancel the two vertical components. The remaining sum produces exactly the given radial coefficient in closure.

This proves global smooth Lie-algebra density for all smooth vector fields compactly supported inside \(\mathcal A\). Using small-amplitude tangent steps, commutator composition, flow splitting and time discretization as in the annular ambient theorem gives global \(C^1\) approximation to each smooth compactly supported isotopy in that product. The previously problematic boundary is part of the approximation domain. Smoothness is uniform there and every executed layer remains exactly identity outside the common compact product. Inverses and full log determinants are exact at finite depth in real arithmetic.

## Sufficient forward-entropy approximation

First suppose \(q>0\) is smooth. Choose smooth \(\chi_n\) supported inside positive annular products, with \(0\le \chi_n\le1\) and \(\chi_n\to1\) everywhere on the coordinate-positive complement. Define

\[
q_n=(1-\chi_n)p_0+\kappa_n\chi_n q,\qquad
\kappa_n=\frac{\int\chi_n p_0}{\int\chi_n q}.
\]

Then \(\kappa_n\to1\), and \(q_n\) equals \(p_0\) off the support. Since a convex combination is at least the minimum of its two inputs,

\[
\log^+(q/q_n)\le \log^+(q/p_0)+\log^+(1/\kappa_n).
\]

Finite \(D_{\rm KL}(q\|p_0)\) implies integrability of the positive log-ratio under \(q\), since the negative part is always integrable for two probability densities. The right-hand side is integrably bounded for large \(n\), and the left-hand side tends to zero \(q\)-almost everywhere. Hence \(D_{\rm KL}(q\|q_n)\to0\).

For completeness this cutoff argument also admits arbitrary Lebesgue \(q\) of finite forward entropy. Put \(r=q/p_0\), and inside the cutoff use the bounded ratio \(r_n=\eta_n+(1-\eta_n)\min(r,M_n)\) with \(0<\eta_n\downarrow0\) and \(M_n\uparrow\infty\), \(M_n\ge1\). Replace \(q\) in the mixture by \(r_np_0\) and normalize \(\kappa_n\) by its corresponding cutoff mass. The masses converge by dominated convergence to one. The new ratio satisfies \(r/r_n\le\max(1,r)/(1-\eta_n)\). Together with the convex minimum bound this again dominates the positive log-ratio by an integrable function under \(q\). For each fixed \(n\), mollify the bounded function \(r_n\) before inserting it in the cutoff mixture. The mollifications keep its strict lower and upper bounds and converge a.e. to \(r_n\). The normalization constants also converge, and the log ratios between the two cutoff densities converge to zero in expectation under \(q\) by bounded convergence at fixed \(n\). Choose each mollification scale small enough to add vanishing error. This gives smooth positive \(q_n\) equal to \(p_0\) off a compact annular product and \(D_{\rm KL}(q\|q_n)\to0\).

For each fixed \(n\), choose the enclosing product \(\mathcal A_n\) to leave a positive margin from the support of \(q_n-p_0\). Its difference with \(p_0\) has a compactly supported divergence solution on that product by the angular Poisson and radial antiderivative construction in [annular ambient control](annular_ambient_control.md). Interpolate the densities and divide that field by the positive interpolant. The continuity equation supplies a smooth compactly supported isotopy \(F_n\) with \(F_{n\#}p_0=q_n\). The new global \(C^1\) approximation gives a composition \(G_n\) with positive model density \(p_n=G_{n\#}p_0\) and arbitrarily small \(\sup|\log(q_n/p_n)|\) on the closed active product. This follows by inverse stability and uniform positive lower bounds on the compact set. Outside the product both densities equal \(p_0\) exactly. Thus

\[
D_{\rm KL}(q\|p_n)
=D_{\rm KL}(q\|q_n)+\mathbb E_q\log(q_n/p_n)
\le D_{\rm KL}(q\|q_n)+\sup|\log(q_n/p_n)|.
\]

Taking both terms to zero proves the claimed characterization. In particular compact-support or disconnected-support targets are allowed when their relative entropy is finite. No model density has an exact support gap, since the base is positive and each \(G_n\) is onto.

## Independent checks

A four-plane FP64 audit checks both radial readouts and both inverse directions against independent outputs. Production controls match independent reference states within \(4.44\cdot10^{-16}\), with round-trip errors within \(3.34\cdot10^{-16}\) and full Cartesian autograd log-determinant discrepancies within \(6.67\cdot10^{-16}\). They preserve exact exterior states and determinants in the audited cases, including a zero plane and a radius \(10^{200}\). Their boundary Jacobians are exactly identity at the audited endpoints in FP64, FP32, FP16, and BF16. The symbolic audit verifies the weighted shear, generation of the local second harmonic with weight \(G^{18}\), and two-radius polynomial multiplication. [Runner](../../experiments/localized_forward_kl_checks.py) · [Raw JSON](../../experiments/results/localized_forward_kl_checks.json)

Independent one-dimensional quadrature of the entropy cutoff lowers forward KL from \(0.1041\) to \(0.000630\) on a variance-shift Gaussian example as the window expands. An example with a discontinuous density over four disjoint intervals gives forward KL decreasing from \(0.5087\) to \(0.05834\) as the smoothing scale and density floor shrink. All four smoothed models give infinite reverse KL because they retain strictly positive density in the target support gaps. The truncated Cauchy-to-Gaussian KL integral grows from \(0.0260\) at radius 4 to \(79.41\) at radius 256. These audits test mechanisms and tail behavior. Long-depth synthesis to a chosen target remains untested. [Runner](../../experiments/localized_forward_kl_checks.py) · [Raw JSON](../../experiments/results/localized_forward_kl_checks.json)

## Scope and precedent

The proof gives existence with potentially large bracket depth. Fixed plane-zero strata and the angular winding invariants are not removed from pointwise map approximation. For Lebesgue densities these strata have measure zero, and shrinking annular exclusions are handled in the entropy cutoff. Changing the base tail can change the finite-entropy class. Uniform latent-law conditioning and a useful approximation rate remain open, and measured stability near an extremely small gate is separate from exact formulas.

The compact divergence transport uses the Moser construction. Diffeomorphism approximation and distributional universality by other invertible families are known. Recent score-based diffusion work obtains KL convergence for Gaussian-convolution targets using variance-preserving probability-flow ODEs. The scoped claim here is an exact finite-composition class with tails fixed pointwise and a finite-forward-entropy characterization, using explicit recoverable phase and compact radial translation controls. [Moser, volume elements](https://www.math.tecnico.ulisboa.pt/~mabreu/GD/moser.pdf) · [Teixeira, support-controlled Dacorogna–Moser transport](https://arxiv.org/abs/1608.06213) · [Teshima et al., coupling-flow universality](https://arxiv.org/pdf/2006.11469) · [Iske and Schönlieb, bi-Lipschitz probability-flow approximation](https://arxiv.org/html/2605.06172v1)
