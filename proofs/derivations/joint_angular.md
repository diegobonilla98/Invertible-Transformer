# A recoverable phase-conditioned multivariate ball

The [implementation](../../src/candidates/joint_angular.py) uses a two-dimensional anchor and a \(d\)-dimensional moving payload, \(d\ge2\). It performs one contextual readout and a translation followed by a radial twist in an explicitly compactified chart. Both elementary maps have direct inverses. The construction changes directions and radii inside the ball while giving a globally regular Cartesian lift.

## Ball coordinates and recoverable controls

For \(Z=(z,w)\in\mathbb R^2\times\mathbb R^d\), use

\[
r=\|Z\|,\quad x=w/r,\quad t=1-\|x\|^2=\|z/r\|^2,\quad
\theta=z/\|z\|.
\]

At \(r>0,z\ne0\), these are coordinates \((r,\theta,x)\in(0,\infty)\times S^1\times B^d\). At fixed \(r\) a group is parameterized on its unit sphere by \((\sqrt t\,\theta,x)\). The squared metric determinant of the \(x\)-block is the determinant of \(I+xx^{\mathsf T}/t\), equal to \(1/t\). The metric of the orthogonal \(S^1\) component contributes \(t\), so the surface volume element is \(dx\,d\theta\). Ambient volume is proportional to \(r^{d+1}dr\,dx\,d\theta\). Thus a spherical isotropic group has a uniform conditional ball \(x\) when the total radius and anchor phase are fixed.

Preserve \(r,\theta\). For many groups let \(\rho_i=r_i^2/(1+r_i^2)\); a noncausal differentiable readout sees the whole vector of \(\rho_i\) and fixed positions. Group \(i\) uses only its own anchor phase \(\theta_i\) in its final combination of these readout vectors. Let

\[
a_i=\lambda g(r_i)c_i(\theta_i,\rho),\qquad
\kappa_i=\tau g(r_i)b_i(\theta_i,\rho),\qquad
g(r)=\frac{r}{1+r^2}.
\]

Here \(0<\lambda<1\), \(0\le\tau<\infty\), \(\|c_i\|\le1\), and \(|b_i|\le1\). The controls are recovered from the output, including the same contextual radii. They may change all components of the payload jointly. At \(x=0\), varying the translation in \(d\) independent directions changes all \(d\) ball directions locally, because the inverse compactification below is a diffeomorphism. The anchor need not remain fixed as a Cartesian vector: its magnitude changes whenever the ball radius changes.

## Explicit map, inverse and determinant

Use the radial compactification

\[
\Psi(x)=\frac{x}{1-\|x\|^2},\qquad
\Psi^{-1}(v)=\frac{2v}{1+\sqrt{1+4\|v\|^2}} .
\]

Its derivatives at \(t=1-\|x\|^2>0\) satisfy

\[
D\Psi(x)=t^{-1}I+2t^{-2}xx^{\mathsf T},\qquad
\det D\Psi(x)=(2-t)t^{-(d+1)}.
\]

For translation by \(a\) in the \(v\) coordinates, put \(u=x+t a\) and \(D=(t+\sqrt{t^2+4\|u\|^2})/2\). The exact normalized update is \(x'=u/D,\ t'=t/D\), so in ambient coordinates

\[
z'=z/\sqrt D,\qquad
w'=(w+r t a)/D .
\]

The inverse has the same formula with \(-a\), evaluated at the output, and needs neither division by small \(t\) nor an unbounded intermediate vector. A stable calculation uses \(\Delta=t(2x^{\mathsf T}a+t\|a\|^2)\) and

\[
D-1=\frac{2\Delta}{\sqrt{(2-t)^2+4\Delta}+2-t}.
\]

After translation, rotate two selected payload coordinates by angle \(\kappa (t')^2\). The rotation leaves \(t',r,\theta\) fixed. The inverse undoes the rotation using the observed anchor mass and only then subtracts the translation. A radial twist in \(v\)-space preserves \(\|v\|\). For fixed radius, its sphere action is a rotation, so its determinant is one in \(v\)-space and also in the ball under radial compactification. Equivalently the twist is triangular in radius and angles, with identity radial block and angular determinant one.

The entire ambient log-Jacobian for a group is therefore

\[
\log|\det DF|=-(d+1)\log D+\log\!\frac{2-t}{2-t/D}.
\]

In the chart \((r_i,\theta_i,x_i)_i\), list recoverable variables first. The derivatives through all contextual controls are off the active determinant block. The radius and phase measure factors cancel, while the ball translation contributes the stated ratio of compactification Jacobians. These proofs also give exact density evaluation with a uniform conditional ball base, by applying the inverse logdet to the constant log-density. The computational cost beyond the contextual readout is \(O(d)\) per group, with one square root and optional two-dimensional rotation for the local ball action.

## Collapsed phases and conditioning

A Lorentz boost gives a natural but insufficient alternative on the same chart. Its projective action on \(B^d\) extends to a usually nonidentity map of \(S^{d-1}\). At a fixed \(r>0\), the states \((r\sqrt t\,\theta,r\sqrt{1-t}\,n)\) converge to the same Cartesian input for every \(\theta\) as \(t\downarrow0\). If the chosen ball Lorentz map varies with the anchor phase, the limiting payload is \(r\) times its boundary action on \(n\). Continuity requires those boundary actions to agree pointwise. For \(d\ge2\) the proper orthochronous Lorentz action on the projectivized null cone is faithful. Indeed, if \(M(1,n)=c(n)(1,n)\) for every \(n\in S^{d-1}\), applying the equation to \(n,-n\) gives that the spatial part of \(M(1,0)\) is parallel to every \(n\), hence zero. Thus \(c(n)=c(-n)\) and \(c(n)\) is constant. The vectors \((1,n)\) span the ambient Lorentz space, so \(M\) is scalar and preservation of the form and time orientation give \(M=I\). Distinct phase-dependent boosts therefore fail the collapsed-phase continuity test. A pair of boosts of rapidities \(\pm\beta\) along the first axis yields limiting separation \(2r\tanh\beta\) at the payload direction \(e_2\).

For the translation above, \(D\) is 1-Lipschitz in \(u\) at fixed \(t\), so \(|D-1|\le t\|a\|\). The normalized translation correction is \(O(t\|a\|)\). More precisely let \(s=z/r\) and \(A_*=\sup_i\|a_i\|<1/2\). Then \(D>1/2\), and \(M=2D-t=\sqrt{t^2+4\|u\|^2}\) satisfies \(M\ge\max(t,2-t(1+2A_*))\ge1/(1+A_*)\). The derivative with respect to \(a\) satisfies \(\|D_aD\|\le t\) directly. At fixed \(a\), differentiation along the unit sphere uses \(2x^{\mathsf T}dx=-dt\), giving

\[
M\,dD=(D-1+2u^{\mathsf T}a)\,dt+2t\,a^{\mathsf T}dx .
\]

Since \(|dt|\le 2\sqrt t\,\|ds\|\), one obtains \(\|D_{s,x}D\|\le15 A_*\sqrt t\). Apply these bounds to the normalized residual \(R=(s/\sqrt D,u/D)-(s,x)\), with \(d(D^{-1/2})/dD\) bounded by \(\sqrt2\) and \(D^{-1}\le2\). They give, for example,

\[
\|R\|\le6 A_*t,\qquad
\|D_aR\|\le6t,\qquad
\|D_{s,x}R\|\le60 A_*\sqrt t .
\]

The last derivative is restricted to sphere tangents and holds with the local \(\|a_i\|\) in place of \(A_*\). For the ambient correction \(rR\), the normalized chart derivative has norm \(1/r\), and the own phase derivative has norm \(1/(r\sqrt t)\). The resulting phase term is \(O(\sqrt t\,g(r))\) and tends to zero as the anchor collapses; radius-readout terms in the same receiving group have an explicit factor \(t\). This proves identity extension and continuity of the derivative at its collapsed anchor. At the Cartesian origin, \(g(r)=O(r)\) gives an \(O(r^2)\) correction with vanishing derivative. A donor group with zero or collapsed anchor sends only its smooth radius descriptor to remote receivers. Giving another group an undamped donor phase would introduce a separate boundary discontinuity, so the proof specifically assumes phase use is local.

For a quantitative ambient estimate, assume \(\|D_{\rho}c\|_{\rm op}\le L_c\) and a per-group phase derivative bound \(K_c\), uniformly in group count. We have \(\|D_Z\rho\|\le1\), \(rg(r)\le1\), \(r|g'(r)|\le1/2\), and \(g(r)\le1/2\). Multiplying these row-local factors before applying the controller operator norm bounds the contextual term \(\|\operatorname{diag}(r_i t_i)D_Z a\|\) by \(\lambda(1/2+L_c+K_c/2)\). The translation and its inverse therefore have ambient derivative norms at most \(1+66 A_*+6\lambda(1/2+L_c+K_c/2)\). All bounds use direct-sum norms for local operations. The bounded positive attention in the implementation supplies a length-independent \(L_c\) at fixed head widths and parameter norms.

Similarly, for the twist angle \(\kappa t^2\), define \(L_b,K_b\) for the corresponding dimensionless \(b\). The extra rotation derivative has norm at most \(\|\operatorname{diag}(r_i)D_Z(\kappa_i t_i^2)\|\). Since \(r\|D_Z t^2\|\le4t^{3/2}\), this is at most \(\tau(5/2+L_b+K_b/2)\). The twist and inverse act by blockwise isometries plus this bounded term. These translation and twist bounds multiply, yielding global bi-Lipschitz estimates for the composition. Each factor extends with continuous derivatives at its degenerate strata. Dropping \(g(r)\) permits remote context derivatives growing like \(r\) even at \(x=0\), where the derivative of the ball update in \(a\) is the identity.

For the implemented phase controls \(c=c_0+c_1\theta_1+c_2\theta_2\) and likewise for \(b\), all phase-dependent occurrences can be evaluated without division by anchor length. The weighted phase vector is \(t(1,\theta)=(\|s\|^2,\|s\|s)\). It is \(C^1\), including at zero anchor, and the twist has an additional factor \(t\). This also avoids constructing an ill-conditioned phase representation in finite precision.

## An exact conditional density beyond affine transport

Under a uniform ball base the unbounded compactification \(v=\Psi(x)\) has normalized density proportional to \(t(v)^{d+1}/(2-t(v))\), with \(t(v)=2/(1+\sqrt{1+4\|v\|^2})\). Its log-density near zero is a constant minus \((d+2)\|v\|^2+O(\|v\|^4)\). A bounded affine change of coordinates would give an elliptically contoured law in this same unbounded chart.

In contrast, choose a nonzero translation \(a=s_0e_1\) and nonzero twist \(\kappa\). The resulting unbounded map is \(v\mapsto R_{\beta(\|v+a\|)}(v+a)\), with \(\beta(s)=\kappa\, t(s)^2\). It has a unique density mode at \(R_{\beta(s_0)}a\), since the twist preserves volume and the base density decreases strictly with radius. Rotate coordinates by the constant inverse rotation at this mode and inspect the line \(a+h e_2\). Its radius is \(s_0+h^2/(2s_0)+O(h^4)\). Undoing the variable rotation and translation gives squared base-coordinate radius

\[
h^2-\beta'(s_0)h^3+O(h^4).
\]

Thus along this mode-centered line the third derivative of log-density is \(6(d+2)\beta'(s_0)\ne0\), which excludes central symmetry around the unique mode. This proves that the family reaches a smooth, normalized multivariate law inaccessible to any affine transform of this symmetric base in the same compactification. The pure projective normalized linear pair map in the existing repository has a separate antipodal restriction and lacks this local phase-collapse mechanism.

Fixed recoverable grouping still matters. For an independent isotropic base, conditioned on all group radii and anchor phases, this single layer and a pure stack with the same grouping and anchor indices have independent payload distributions across groups. Global radii change their laws but do not alone couple conditional phase noise. Changing feature anchors or packing several tokens into one group changes these premises. No universality or likelihood advantage follows from the joint-density witness.

Radial compactification predates this use, and direct Möbius sphere transforms and sphere product flows are established. The scoped distinction is the phase-selective Cartesian lift fixing the collapsed boundary, the exact determinant with a uniform ball fibre, and the non-elliptical conditional law from a second local operation with unit determinant. [Radial compactification](https://math.mit.edu/~rbm/papers/HMV1proc.pdf#page=2) · [Flows on tori and spheres](https://proceedings.mlr.press/v119/rezende20a.html) · [Existing projective pair](projective_pair.md) · [Existing Lorentz action](recoverable_actions.md)

The [CPU audit](../../experiments/joint_angular_checks.py) verifies the stable implementation against independent unbounded-chart evaluation, both reconstruction directions, full Jacobians and parameter derivatives at collapsed and zero targets, fixed-radius density normalization, the cubic witness and two conditioning adversaries. [Raw output](../../experiments/results/joint_angular_checks.json)
