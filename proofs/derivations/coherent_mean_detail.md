# Coherence-preserving signed mean/detail transport

A matched pair of planar vectors admits a signed recoverable descriptor that stays informative when the two vectors coincide. Its transverse scale can change at first order on that coherent diagonal. Away from the diagonal the same layer can change both the mean and detail and uses no copied linear half of the pair when its radial response is nontrivial and \(\beta\ne0\).

## Global chart and inverse

Regard each physical vector as a complex number and use the orthogonal Haar coordinates
\[
u=(z+w)/\sqrt2,\qquad v=(z-w)/\sqrt2,\qquad E=|v|^2/2.
\]
Let \(\beta\ge-1\) be finite, \(t=E/(1+E)\), \(i=(1+E)^{-1}\), and \(h(E)=1+\beta t=i+(1+\beta)t\). The channelwise change
\[
T(u,v)=(q,v),\qquad q=h(E)u
\]
is a global smooth diffeomorphism with inverse \(u=q/h(E)\). This holds at \(\beta=-1\), where \(h(E)>0\) for all finite states and tends to zero at infinity. For \(\beta<-1\), \(h\) vanishes at \(E=-1/(1+\beta)>0\), so this chart fails there.

On disjoint matched pairs, use all the recovered \(q_i\) to produce bounded radial and angular controls \(a_i,c_i\). The source uses a compact signature
\[
x_i=\chi(|q_i|^2)\frac{q_i}{\sqrt{1+|q_i|^2}}
\]
and fixed positional modes, with \(C^1\) cutoff \(\chi\) equal to one for \(|q|\le Q_1\) and to zero for \(|q|\ge Q_2>Q_1>0\). The normalized self-excluded kernel from [monomial transport](monomial_fibre.md) supplies a noncausal conditioner. Multiply the final controls by the same cutoff, so they vanish outside support. Assume \(|a_i|\le A<1\), \(|c_i|\le C<2\), and bounded first derivatives of the projections on the compact descriptor range. A simultaneous sign reversal of a pair flips \(q_i\) and \(x_i\). It preserves the squared-signature magnitude and positional query/key features. Replacing signed values by \(x_i^2\) produces an exact parity-even remote control.

In the chart apply the radial law
\[
E'=f_a(E)=E(1+a/(1+E)),\qquad f'_a(E)=1+a/(1+E)^2,
\]
and multiply \(v\) by \(\sqrt{1+a/(1+E)}\). The law is strictly increasing from \([0,\infty)\) onto itself. For the inverse its energy solves
\[
E^2+(1+a-E')E-E'=0.
\]
Equivalently, if \(i'=(1+E')^{-1}\) and \(t'=E'/(1+E')\), recover the bounded quantities by
\[
t=\frac{2t'}{1+a i'+\sqrt{(1+a i')^2-4a i't'}},\quad
i=\frac{i'}{1-a t i'}.
\]
The discriminant is bounded away from zero under the stated strength margin. Indeed its positive square root equals \(1+a i'(1-2t)\ge1-A\) at the unique recovered energy. The reverse radial scale is the reciprocal of the forward scale at \(E\).

At the new radial vector \(\tilde v\), apply the circle Möbius map with center \(b=c|\tilde v|/(1+|\tilde v|^2)\). With \(S=c\overline{\tilde v}/(1+|\tilde v|^2)\), its rotation factor is \((1+S)/(1+\bar S)\). The input angle has derivative \((1-|S|^2)/|1+S|^2\). The map is invertible at every radius since \(|S|\le C/2<1\), and it fixes zero with derivative \(I\) since \(S\) is analytic in the Cartesian coordinates and vanishes at zero. Reverse the angle with \(-c\) at the output radius, then use the inverse radial scale. In either direction, simply recompute \(q=h(E)u\) from that direction's input, since the learned directional operation is
\[
F=T^{-1}\circ[(q,v)\mapsto(q,\Pi_q(v))]\circ T.
\]
At the end, recover the mean as \(q/h(E')\) and undo the orthogonal mean/detail transform. This works in all fibres and at zero detail, with no axis-degenerate chart, iterative solve or cached input. The inverse uses the same fixed learned controls recomputed on the recovered invariant.

## Ambient determinant and conditioning

The determinant of \(T\) is \(h(E)^2\); derivatives of \(q\) through \(v\) are in an off-diagonal block. At fixed \(q\) the matched detail updates are independent two-dimensional maps. All remote derivatives therefore occur in the block from unchanged \(q\) to updated details. The radial measure in a complex plane is \(dE\,d\theta\), so the radial factor is \(f'_a(E)\). Including the angular derivative and the inverse chart, the complete forward contribution per pair is
\[
\log|\det DF|=\log(1+a i^2)+\log(1-|S|^2)-2\log|1+S|
+2\log\frac{h(E)}{h(E')}.
\]
The reverse uses negative radial and chart forward terms at reconstructed energies and the angle term evaluated at the output with center \(-c\). The orthogonal pair chart contributes absolute determinant one. The expression is valid at zero and the cutoff seams by continuity. The factored normalized kernel and fixed-width projections use \(O(P)\) work and storage for a fixed choice of head count and width on \(P\) pairs. The forward and reverse each use a fixed number of parallel pair operations and the same conditioner.

An unbounded norm of the isolated chart derivative would not directly imply unbounded conditioning of the conjugate map. A useful cancellation controls the composition. Set
\[
p(E)=\frac{i}{h(E)}=\frac1{1+(1+\beta)E}\in(0,1],\qquad
t'-t=a\,t\,i\,i'.
\]
The exact mean change is
\[
u'-u=-\beta\,a\,t\,q\,p(E)p(E').
\]
Consequently, the layer has globally bounded mean displacement even when \(\beta=-1\) and \(h\) tends to zero. At that endpoint, \(\Delta u=a t q\). The input signature derivative is bounded wherever the gate is active, since
\[
D_u q=h(E)I,\qquad D_vq=q\,\beta\,i\,p(E)v^{\mathsf T},
\]
\(|v|i\le1/\sqrt2\), \(h\le\max(1,1+\beta)\) and \(|q|\le Q_2\). Outside support the signature derivative vanishes. The mean derivative follows by differentiating its bounded coefficient times \(q\), with \(t,p\) and first derivatives in physical detail coordinates bounded; \(p'(E)=-(1+\beta)p(E)^2\) for \(\beta>-1\), and \(p=1\) at \(\beta=-1\). The same holds for the composed image energies since \(1+E\) and \(1+E'\) are comparable, \(f'_a(E)\ge1-A\), and \(|\partial_a f_a(E)|=t\le1\).

At fixed controls the direct details and their Cartesian Jacobians are bounded perturbations of the identity. For the radial change, \(|v|i\) is bounded and the radial energy derivative is bounded both ways. For the angle, \(|v|\cdot|v|/(1+|v|^2)\le1\), which bounds both the angular displacement and its derivative with respect to the center. Derivatives through the softened vector \(v/(1+|v|^2)\), even multiplied by \(|v|\), are bounded. The positive denominator margin is uniform for fixed maximum \(|c|\). Thus both recipient control derivatives and donor feature derivatives are bounded, including for \(\beta=-1\).

The row normalization in the attention bounds each off-diagonal weight and its derivative in another donor's feature by a constant times \(1/(P-1)\) for \(P\ge2\). The own-query derivative is bounded after summing the weights. The block row and column sums of the end-to-end derivatives in both directions are uniformly bounded in length. This proves uniform upper bounds on \(\|DF\|\) and \(\|DF^{-1}\|\), hence a positive lower bound on the smallest singular value. The constants depend on the fixed cutoff, coefficient caps, widths and descriptor weights. They apply in exact arithmetic and do not control cancellation in the floating-point subtraction \((z-w)/\sqrt2\), particularly when \(\beta=-1\) and large comparable physical endpoints encode a much smaller detail.

## Coherent diagonal, linear projection and density scope

The layer fixes every paired coherent input \(z=w\) at that pair, for all states of the other pairs. At \(v=0\) the recovered donor is still \(q=u\). Its occurrence as a donor can therefore change other pairs, even though its own output is unchanged. The intrinsic local differential in \((u,v)\) has blocks
\[
D_{u}u'=I,\qquad D_vu'=0,\qquad D_{u}v'=0,\qquad D_v v'=\sqrt{1+a(q)}\,I.
\]
Other-pair derivatives into this fixed output also vanish there. Its diagonal contribution to the Jacobian determinant is \(1+a(q)\), so a fixed coherent input can have changed density through a transverse volume change. A composition of shifted examples still fixes globally constant sequences whenever each layer uses only this transformation. The norm-shifting and mean-shifting optional prefixes used elsewhere are separate operations.

For comparison, a nonzero diagonal point \(z=w\) under the cubic lift \((s\rho z,s^{-2}\rho^2w)\) stays diagonal only if \(s=1,\rho=1\). If its two multipliers depend solely on \(q=z^2\bar w\), and all diagonal points must remain diagonal, they must be identity on the whole layer, because \(z\mapsto |z|^2z\) is onto. A state-dependent within-fibre cubic law can avoid this obstruction by separately turning off the diagonal action. The particular guarded cubic comparator does not do so on the recorded fixture. The mean/detail design enforces coherence by its geometry instead.

Suppose \(\beta\ne0\) and each matched pair has nonzero radial control on an open set of joint invariants. A common preserved linear projection on the matched span would be a sum of covectors in means and details. Fix all invariants and all other pair states, and vary one pair's detail angle on the circle at a radius that changes under the radial law. Its input and output detail covector ranges have widths \(2\|\ell_v\|\,|v|\) and \(2\|\ell_v\|\,|v'|\). Contributions from other pairs and the tested mean are constant over the angle. Equality of ranges therefore forces \(\ell_v=0\). Repeating for each active pair eliminates all detail covectors. Now vary one radius at fixed \(q_i\) to compare \(E=0\) with \(E>0\), keeping the other states fixed. The mean displacement is a nonzero scalar times \(q_i\) away from zero. Since \(q_i\) can be varied on an open set, the mean covector must vanish as well. This result excludes intentionally inactive and unmatched slots and the \(\beta=0\) control.

Individual directions of the mean and the prescribed nonlinear invariants are preserved for a fixed matching. Setting \(\beta=0\) fixes every matched mean, which separates the models on laws requiring a change of that mean marginal. For instance, feed a circular Gaussian per pair, choose \(\beta>0\) and a positive constant radial strength multiplied by the cutoff. The mean magnitude weakly decreases everywhere and strictly decreases on a positive-measure set. A \(\beta=0\) layer or fixed-matching stack cannot match that mean marginal from the same base. Different matchings can break those fixed-matching restrictions.

Every finite stack of these layers differs from the identity by a bounded displacement in a fixed-dimensional physical space. With \(\beta>-1\), an active mean is also bounded uniformly because \(h(E)\) has a positive infimum; the detail squared-energy shift is bounded by \(A\). Therefore the change in total squared norm and absolute log determinant are uniformly bounded in a fixed layer or finite stack, and the density ratio to an isotropic Gaussian base is bounded above and below. This last energy argument fails at \(\beta=-1\): along fixed nonzero \(q\), \(u=(1+E)q\) and \(\Delta u=a t q\), producing a squared-mean shift \(2aE|q|^2+O(1)\). These statements do not imply unrestricted density approximation or asymptotic changes to the quadratic Gaussian rate.

## Evidence and relation to prior constructions

The CPU audit uses independent complex angular and uncompactified quadratic formulas with the same frozen controls, plus full ambient autodiff. Across five \(\beta\) values including \(-1\) and \(0\), both closure directions, zero details and both cutoff seams, the maximum FP64 state closure error is \(4.5\times10^{-16}\), analytic versus ambient autodiff log-determinant error \(1.2\times10^{-15}\), and error from the independent state formula \(1.8\times10^{-15}\). A centered finite-difference control derivative check agrees within \(1.8\times10^{-11}\). [Executable audit](../../experiments/coherent_mean_detail_checks.py) · [Raw output](../../experiments/results/coherent_mean_detail_checks.json)

The coherent fixture is unchanged bitwise, with transverse scales about \(1.3123,1.3099,1.2976\). The active cubic comparator yields a detail norm of \(0.10808\) on a coherent pair. Reversing a coherent remote donor changes another recipient by \(0.03016\) in the maximum component under signed attention and gives bitwise zero under the parity-even control. The mean changes by up to \(0.03044\) with \(\beta=.55\), versus \(5.6\times10^{-17}\) with \(\beta=0\) at the same weights. At fixed \(q\) and detail scale \(10^6\), observed singular-value bounds are approximately \([.75220,1.32943]\) for \(\beta=.55\), and \([.9999986,1.0000012]\) for \(\beta=-1\). These synthetic outcomes verify the implemented mechanism without estimating its practical utility on wind.

The Haar mean/detail coordinates, circle Möbius law and triangular-chart determinant are established tools. The specific application studied here is the scaled mean descriptor with a radial control that retains nonzero transverse first-order density response on the coherent stratum, a uniform physical conditioning proof, and a distinct fixed-\(q\) tail regime at \(\beta=-1\). The construction is triangular in its nonlinear recoverable chart, which delimits any comparison with existing coupling layers. Priority for the family and competitive likelihood remain open. [Haar and detail signals, Mallat](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf) · [Circle flows, Rezende et al.](https://proceedings.mlr.press/v119/rezende20a.html) · [Implementation](../../src/candidates/coherent_mean_detail.py)
