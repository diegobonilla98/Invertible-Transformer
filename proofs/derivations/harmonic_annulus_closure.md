# Exact harmonic maps generate smooth angular transports on compact annuli

## Statement

Fix \(0<r_-<r_+<\infty\), and let \(A=[r_-,r_+]\times S^1\). Consider the circular hybrid detail primitive with its isotropic radius and mean changes set to zero through the corresponding readouts. Use independent angular axes, positive angular, anisotropy and axis limits, and enable the first-order detail angle. Disable the remote conditioner and use constant local biases for the angular controls. This realizes globally invertible planar layers that fix the radius and have a direct inverse and an exact log-Jacobian determinant.

For every smooth orientation-preserving radius-preserving diffeomorphism \(H:A\to A\), every integer \(s\ge 1\) and every \(\varepsilon>0\), there is a finite composition of these layers whose restriction to \(A\) is within \(\varepsilon\) of \(H\) in \(C^s\). The compositions may use different scalar parameters in each layer. The statement concerns one detail plane and a fixed radius interval. Shared parameters give the same one-plane approximation simultaneously on any number of pair details within this interval. In the corresponding pure angular pair layer each pair mean also stays fixed.

## Exact maps and their tangent fields

Let \(z=e^{i\theta}\). On a fixed radius the two elementary angular actions have the continuous degree-one lifts

\[
L_{k,\alpha}(r,\theta)
=\theta+\frac{2}{k}\arg\bigl(1+g_k(r)\alpha e^{-ik\theta}\bigr),
\qquad
g_1(r)=\frac{r}{1+r^2},\qquad
g_2(r)=\frac{r^2}{(1+r^2)^{3/2}},\qquad k\in\{1,2\}.
\]

The principal argument is continuous here since the real part of its input is positive for sufficiently small complex \(\alpha\). The factor \(g_2\) is the square of the norm of the softened plane times its tail factor. The corresponding \(k\)-th power map is the disk Möbius map \(z^k\mapsto(z^k+g_k(r)\alpha)/(1+g_k(r)\bar\alpha z^k)\). The degree-one lift has inverse \(L_{k,-\alpha}\). Indeed, their composition fixes the \(k\)-th power and is the identity branch by continuity in the parameter from zero. The angular derivative is

\[
\partial_\theta L_{k,\alpha}=
\frac{1-|g_k(r)\alpha|^2}{|1+g_k(r)\alpha e^{-ik\theta}|^2}>0 .
\]

Polar area is \(r\,dr\,d\theta\), so this is also the Cartesian Jacobian determinant after fixing \(r\), even when the map varies with radius. Both planar maps extend smoothly to the origin by their Cartesian formulas. The first independent center can be isolated by zeroing the antipodal contrast. The order-two center can be isolated by zeroing the first center. Two noncollinear accessible directions for the second-harmonic bias span its two tangent quadratures. The tanh readout permits sufficiently small signed contrast along each direction.

Differentiating at zero and choosing control times with the appropriate factors yields the four real vertical fields

\[
g_k(r)\cos(k\theta)\,\partial_\theta,\qquad
g_k(r)\sin(k\theta)\,\partial_\theta,\qquad k=1,2.
\]

For a path \(L(t)=\mathrm{id}+tV+O(t^2)\) in \(C^m(A)\) for every finite \(m\), the iterates \(L(t/n)^n\) tend to the time-\(t\) flow of \(V\) in \(C^m(A)\). The local error is \(O((t/n)^2)\). The step derivatives are bounded by \(1+O(|t|/n)\) in first order, with higher nonidentity jet coefficients \(O(|t|/n)\). Applying the same discrete error recursion to the differentiated map up to order \(m\) makes the accumulated error \(O(t^2/n)\) on bounded times. Negative controls, exact inverses and compactness make this argument valid in both time directions. Each interval stays on its initial radius throughout.

## Radial algebra from commutators

Write \(E_n=e^{in\theta}\partial_\theta\) in the complexified Lie algebra. For smooth radial \(f,g\),

\[
[fE_m,gE_n]=i(n-m)fg E_{m+n}.
\]

The generated complex algebra contains \(g_1E_{\pm1}\), \(g_2E_{\pm2}\), \(g_1^2E_0\) and \(g_2^2E_0\). Starting at \(n=2\), successive brackets with \(g_1E_1\) produce \(h_nE_n\) for every \(n>2\), where \(h_n\) is a positive product of the radial factors after rescaling the nonzero constant. The negative modes follow in the same way. Bracketing any nonzero mode against either zero mode repeatedly multiplies its radial coefficient by \(g_1^2\) or \(g_2^2\). Thus each nonzero mode contains \(h_n P(g_1^2,g_2^2)E_n\) for every polynomial \(P\).

On the compact interval \(I=[r_-,r_+]\), \(g_1^2\) has a positive minimum and the coordinate

\[
\rho(r)=\frac{g_2(r)^2}{g_1(r)^2}=\frac{r^2}{1+r^2}
\]

has a smooth inverse on a neighborhood of its image. Every smooth coefficient \(f(r)/h_n(r)\) is a smooth function of \(\rho\). To get \(C^m\) approximation by polynomials of \(g_1^2,g_2^2\), first approximate this function in \(C^m\) on the compact ratio interval by a univariate polynomial in \(\rho\). Polynomial approximation with derivatives follows by approximating the \(m\)-th derivative uniformly and integrating, fixing the \(m\) initial values. For each of its finitely many monomials, approximate the needed negative power of \(g_1^2\) by a polynomial on the strictly positive range of \(g_1^2\), again in \(C^m\). Composition and multiplication give the desired joint radial derivative control.

For \(n=0\), bracket an approximant of \((f/g_1)E_1\) with \(g_1E_{-1}\), absorbing the constant \(-2i\). Smooth real fields are limits of Fourier truncations with their derivatives on the compact annulus. Taking real parts inside the complexified algebra gives real approximants, since the four generating real fields already define its real form. Thus the real Lie algebra is dense in smooth vertical fields in every finite \(C^m\) norm.

## Passage from fields to maps

The closure of the finite compositions contains the small-time flows of sums and brackets of any fields whose flows it already contains. For sums, the two-flow splitting approximates one step to \(O(t^2)\). For brackets, the four-flow commutator is \(\mathrm{id}+t^2[V,W]+O(t^3)\) in each finite \(C^m\) norm, up to swapping the order for the sign. Use \(n\) steps with \(t=\sqrt{|\tau|/n}\) to approximate the bracket flow for time \(\tau\). These local Taylor estimates can be differentiated on the compact annulus. Applying the same jet recursion as above gives the convergence of the repetitions. Parameter \(t\), input derivative order \(m\), and number of tracked derivatives can be chosen separately for each desired approximation. Finite products of approximants remain approximants by continuity of smooth composition. ODE dependence on the vector field in \(C^{s+1}\) then gives the flows of all smooth vertical fields in the \(C^s\) closure.

For a smooth radius-preserving \(H\), choose its smooth lift \(\widetilde H(r,\theta)\) over the contractible radial interval, with \(\widetilde H(r,\theta+2\pi)=\widetilde H(r,\theta)+2\pi\). The angular lifts \((1-t)\theta+t\widetilde H(r,\theta)\) have strictly positive angular derivative and form a smooth isotopy. The boundary circles may rotate during this isotopy. The associated time-dependent angular velocity is smooth and vertical. Freezing it on a refining time partition yields the isotopy endpoint in \(C^s\), and each frozen stage is in the approximate flow closure just proved.

## Constructive witness and scope

The weighted sine and cosine fields at harmonics one and two give

\[
[g_1\sin\theta\,\partial_\theta,g_2\sin2\theta\,\partial_\theta]-
[g_1\cos\theta\,\partial_\theta,g_2\cos2\theta\,\partial_\theta]
=g_1g_2\sin3\theta\,\partial_\theta .
\]

This cancellation supplies a concrete third-harmonic direction through eight exact layers at second order. On six radii from 0.15 to 8, dividing angular displacement and logdet by the squared step gives decreasing error against the third-harmonic field and its derivative. At step 0.000625 the maximum discrepancies are \(1.72\times10^{-4}\) and \(2.55\times10^{-4}\). Direct radius error is at most \(1.78\times10^{-15}\), and both round trips match within \(4.44\times10^{-16}\). [Executable witness](../../experiments/harmonic_annulus_closure_checks.py) · [Results](../../experiments/results/harmonic_annulus_closure_checks_v1.json)

Each pure angular branch has its own strict obstruction. The first alone preserves the cross-ratio of every distinct quadruple on each circle at every depth. That identity persists under uniform limits whose output points are distinct, and fails for general smooth circle diffeomorphisms. The second alone commutes with the antipodal flip and hence has only antipodally equivariant uniform limits.

There is a necessary depth bound near the ends of the radial domain. For admissible center bounds \(A_1,A_2\), the absolute geodesic angular change of one pure hybrid is bounded by \(2\arcsin(A_1g_1(r))+\arcsin(A_2g_2(r))\). Each argument is bounded by the tangent angle of its disk around 1, and both stages preserve radius. The angular changes add by the triangle inequality at fixed radius. At both ends this per-layer bound tends to zero as \(O(r)\) or \(O(r^{-1})\), respectively. Approximating a fixed nonzero rotation to any uniform angular error smaller than half its geodesic size therefore requires depth \(\Omega(r^{-1})\) near zero and \(\Omega(r)\) near infinity within this subfamily. The compact approximation theorem leaves upper depth estimates, coupled angles and arbitrary contextual Cartesian diffeomorphisms open.

Fixed-circle Lie generation from distinct Fourier modes has established precedents. Li and Khaneja use bracket-generated polynomial powers of shared parameters in ensemble control. A prior construction in this project reaches coupled vertical maps on a radial box using addressable relative edges and an explicit normalized-radius value channel. Here the shared constant planar controls already provide two radial weights whose squares separate the annulus. [Glutsyuk and Rybnikov, §2](https://arxiv.org/abs/1505.06975) · [Agrachev and Sarychev, §6.2](https://arxiv.org/abs/2008.12702) · [Li and Khaneja](https://arxiv.org/abs/quant-ph/0510012) · [Rezende et al., §2](https://proceedings.mlr.press/v119/rezende20a.html) · [Earlier radial-box theorem](radial_parameter_phase_control.md)
