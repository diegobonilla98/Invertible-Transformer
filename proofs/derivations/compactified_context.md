# Compactified axial transport in an aligned companion

The [implementation](../../src/candidates/compactified_context.py) compands a bounded companion, applies an explicit scalar action along a context-selected axis, and returns to the ball. It changes the Cartesian companion radius and direction jointly while retaining the aligned chart's recovered controls. In the compactified coordinates it is a scalar monotone coupling with an unchanged transverse component. The scoped contribution is its regular ambient extension, direct inverse, exact density and matched separations.

## Local map and inverse

Let \(x\in B^d=\{x\in\mathbb R^d:\|x\|<1\}\), \(d\ge2\), and fix a unit direction \(e\) derived from a recoverable external signature. Define

\[
t=1-\|x\|^2,\qquad w=\Psi(x)=x/t,\qquad q=e^{\mathsf T}w,\qquad u=w-qe.
\]

The inverse compactification is \(2w/(1+\sqrt{1+4\|w\|^2})\). Choose a width \(\tau>0\), cap \(0<\mu<1\), and shift cap \(\beta\ge0\), with \(\beta+\tau\mu<1\). Given recovered scalars \(c_0,d_0\) with \(|c_0|\le2\tau\mu\) and \(|d_0|\le\beta\), set \(c=c_0/(1+\|u\|^2)\), \(b=d_0/(1+\|u\|^2)\). Move just the axial coordinate in this chart:

\[
w'=u+e\{f_c(q)+b\},\qquad
f_c(q)=\operatorname{sgn}(q)\left(\sqrt{(|q|+\tau)^2+c|q|}-\tau\right).
\]

For \(r=|q|\) its derivative is

\[
f_c'(q)=\frac{r+\tau+c/2}{\sqrt{(r+\tau)^2+cr}} .
\]

The expression extends at \(q=0\) with slope \(1+c/(2\tau)\). Its square is \(1+(\tau c+c^2/4)/[(r+\tau)^2+cr]\). Thus the slope lies between \(1\) and \(1+c/(2\tau)\) and is in \([1-\mu,1+\mu]\). The map is a monotone \(C^1\) bijection of \(\mathbb R\), with a bounded displacement and a changed local scale. Its displacement is

\[
f_c(q)-q=\frac{cq}{\sqrt{(|q|+\tau)^2+c|q|}+|q|+\tau},
\qquad |f_c(q)-q|\le |c|/2.
\]

To invert, recover \(u\) by projection of \(w'\), remove \(b\) from its axial coordinate, and write \(z=|e^{\mathsf T}w'-b|\). The input magnitude is

\[
|q|=\frac{2z(z+2\tau)}
 {\,2\tau+c+\sqrt{(2\tau+c)^2+4z(z+2\tau)}\,}.
\]

The sign is the sign of \(e^{\mathsf T}w'-b\). No fixed-point step or cached activation is involved. Both normalized scalar formulas can be evaluated after multiplying the coordinates and roots by \(t\), without explicitly constructing \(w\). In particular the displacement expression uses \(q\) in its signed numerator, preserving its derivative at zero.

The Torch aligned model uses the same four output logits as the existing four-dimensional ball companion. Two select \(c_0,d_0\); the remaining two select the unit axis proportional to \((1,\tanh a_1,\tanh a_2,\tanh a_1\tanh a_2)\). This restricts the available contextual axes to a two-dimensional family. No new parameter tensor is required. The inherited orthogonal frame supplies a data-dependent raw write direction. The two token rows can both change through the companion difference even when the anchor is fixed during this substage.

## Complete determinant and stable evaluation

Let \(\delta=f_c(q)-q+b\) and \(U=t e\delta\). Direct decompactification yields

\[
D=\frac{t+\sqrt{t^2+4\|x+U\|^2}}2,\qquad
x'=(x+U)/D,\qquad t'=t/D.
\]

Compute \(D-1\) through

\[
D-1=\frac{2J}{\sqrt{(2-t)^2+4J}+2-t},\qquad
J=U^{\mathsf T}(2x+U).
\]

The Cartesian displacement \((U-(D-1)x)/D\) is then exactly zero at zero gain in working arithmetic. At fixed signature and axis the unbounded chart is triangular in \((u,q)\), with determinant \(f_c'(q)\). Since \(\det D\Psi(x)=(2-t)t^{-(d+1)}\), the local Cartesian logdet is

\[
\log f'_c(q)-(d+1)\log D+\log\!\frac{2-t}{2-t'} .
\]

The inverse evaluates the negative axial term at its recovered scalar source and its own signed compactification ratio. The ambient aligned-chart determinant adds this term to the existing signed scalar and anchor-volume terms. While the companion moves, the latent payload stays in the open unit ball, inside the aligned chart's inner coordinate box, so all of its old tail summaries are zero. Elsewhere this companion substage is identity. The recovered anchor and signatures retain the directional parameters, and the recovered \(u\) supplies the transverse attenuation. Derivatives of the external controller enter off the corresponding conditional Jacobian blocks.

## The entire sphere is a valid identity seam

Extend the local map by \(x'=x\) on and outside \(\|x\|=1\). Fix compact bounds on the width margins and on derivatives of all control fields. The following estimates apply both with frozen controls and through bounded derivatives of a recoverable contextual axis. Set \(s=e^{\mathsf T}x\), \(p=x-se\), \(P=\sqrt{t^2+\|p\|^2}\), and \(h=t^2/P^2\). The coefficients \(c,b\) are their bounded raw values multiplied by \(h\). Write \(O(t^k)\) for estimates uniform over all approach directions to the unit sphere.

The axial correction has \(|\delta|\le C h\), \(\left|\partial_q(f_c(q)-q)\right|\le C h/(1+q^2)\), and a bounded derivative with respect to \(c\). Near the boundary, at least one of \(s^2,\|p\|^2\) is bounded away from zero, and

\[
\frac{h}{1+q^2}=
\frac{t^4}{(t^2+\|p\|^2)(t^2+s^2)}=O(t^2).
\]

The \(O(t^{-2})\) derivative of \(q=s/t\) therefore contributes a bounded term to \(D\delta\). The remaining nonuniform derivative of \(h\) is at most \(C/P\) by differentiation of \((t/P)^2\). Hence \(D\delta=O(1+1/P)\). This yields \(U=O(t)\) and bounded \(DU\) since \(P\ge t\). Both the forward and inverse axial warps satisfy these estimates. The inverse differs from its observed axial coordinate by a bounded amount and its derivative uses the same strictly positive slope margin.

Let \(D-1=\delta_D\) and \(E=\delta_D-x^{\mathsf T}U\). The quadratic for \(D\) gives

\[
E=\tfrac12(t\delta_D+\|U\|^2-\delta_D^2).
\]

Thus \(E=O(t^2)\), \(DE=O(t)\) and \(\delta_D,D\delta_D\) are bounded near the seam. The displacement can be written

\[
x'-x=\frac{t\delta(e-sx)-Ex}{1+\delta_D},\qquad
\|e-sx\|^2=t^2+(1+t)\|p\|^2\le2P^2.
\]

It follows that \(\|x'-x\|=O(t^2)\) since \(hP=t^2/P\le t\). When differentiating the numerator, the potentially singular term \(tD\delta(e-sx)\) is \(O(t)\) by the bound on \(D\delta\) and \(\|e-sx\|\le\sqrt2 P\). The other terms are \(O(t)\) as well. This proves the \(C^1\) identity continuation for both directions. On the fixed compact interior away from the seam the derivative and inverse derivative are bounded using the local positive slope and denominator margins. The full layer inherits finite bounds if the recovered controller and chart have bounded derivatives in the relevant regions.

Both safeguards have independent failure modes. If the transverse attenuation is removed from a translated unbounded axis, then along a boundary ray orthogonal to the axis the Cartesian displacement is \(tb e+O(t^2)\), giving an interior normal-to-tangent derivative of \(-2b\) that the exterior identity cannot match. A bare axial multiplicative scale \(\lambda q\), even with transverse attenuation when \(u=0\), gives an interior normal derivative \(\lambda^{-1}\) on the axial boundary instead of one. The implemented axial scale changes its near-zero slope while its large-\(|q|\) slope tends to one. The two failures are reproduced in the audit.

## Conditional density witness

Use the uniform four-dimensional ball as a base for one frozen companion. In compactified coordinates its density is proportional to \(t(w)^{d+1}/(2-t(w))\), which is strictly decreasing with \(\|w\|\). Given \(u\), the axial law is therefore symmetric and strictly unimodal. Set \(c_0=0\), \(d_0=0.82\). Then moving \(q\) to \(q+b(u)\) strictly increases the chance that \(|q|\) lies outside any fixed centered interval. Indeed translating a centered interval away from the mode strictly decreases its mass under the conditional unimodal law. This increases the radius in stochastic order after decompactification. Any control preserving the base payload radius has a strictly positive KL cost by data processing. Its optimal possible score among all densities with that same radius law leaves the target radial KL, even with an oracle angular law.

The transformed conditional median of the unbounded axial coordinate is \(b(u)=0.82/(1+\|u\|^2)\). Every full-density elliptically contoured law in the same unbounded coordinates has an affine conditional axial median, by completing the conditional quadratic form. The target's conditional medians at \(u=-v,0,v\), with unit \(v\perp e\), are \(0.41,0.82,0.41\). This is an exact representation obstruction for that elliptical comparison class. It does not claim an unrestricted positive KL gap against arbitrary mixtures of elliptical densities. Moreover under a conventional \(c_0\ne0\) the odd monotone axial scaling leaves this median argument intact.

The [CPU witness](../../experiments/compactified_context_checks.py) estimates payload radial second moment \(0.679761\) versus \(2/3\), giving a bounded-statistic KL lower bound of \(0.000343\) nats. Independent quadrature estimates the full radial KL at \(0.016592\) nats and the target KL to the uniform ball at \(0.113772\). These are estimates for the explicit normalized conditional example. No natural-image likelihood conclusion follows from them.

The FP64 aligned audit verified both inverse directions, full Jacobians and input or parameter derivatives. The tested FP32 states included distances down to \(10^{-7}\) from the limiting sphere, with maximum bidirectional state error \(1.20\times10^{-7}\) and logdet closure \(4.77\times10^{-7}\). [Raw output](../../experiments/results/compactified_context_checks.json)

Compactification, scalar monotone coupling and recovering an external orthogonal frame have established antecedents. The current action should be treated as a narrow norm-changing control in that geometry. Its computational and density witnesses do not establish an unrestricted Transformer or a new coupling principle. [Related ball compactification](joint_angular.md) · [Aligned chart](orthogonal_anchor_transport.md) · [Nonlinear coupling context](https://proceedings.mlr.press/v97/ho19a.html)
