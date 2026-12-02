# Contextual projective attention on pairs

The static pairing and per-head grouping follow [complementary radial attention](radial_pair.md). For one group of two matched endpoint vectors of dimension \(d\), write \(z=(x,y)\in\mathbb R^{m}\), \(m=2d\), \(S=\|z\|^2\), and \(\rho=S/(1+S)\). Let \(a,b\in\mathbb R^m\) be learned directions of norm at most one. A bounded noncausal attention over all invariant group totals produces \(c\) with \(|c|\leq\gamma_0<1\). Its rank-one linear operator is

\[
L=I+\gamma a b^\top,\qquad \gamma=\rho c.
\]

The directions can have nonzero entries at both endpoints. The prototype learns them per feature group and conditions \(\gamma\) on all group totals. Unmatched endpoints can contribute fixed totals and are copied. For an active pair define

\[
\begin{aligned}
\widetilde a &=\frac{a^\top z}{\sqrt{1+S}},&
\widetilde b &=\frac{b^\top z}{\sqrt{1+S}},\\
B&=1+2c\widetilde a\widetilde b+\rho c^2\|a\|^2\widetilde b^2,&
z'&=Lz/\sqrt B.
\end{aligned}
\]

At \(S>0\), \(B=\|Lz\|^2/S\). The formula above is also valid at zero and is smooth in all coordinates and parameters. Since \(\|\gamma a b^\top\|\leq\gamma_0\), the smallest singular value of \(L\) is at least \(1-\gamma_0\), and \(B\) is positive. The implementation uses a scaled sum of squares. It evaluates an algebraically equivalent norm ratio on groups away from zero to reduce cancellation. The origin formula establishes real differentiability across zero regardless of the computational branch.

## Inverse

The squared norm of \(z'\) equals \(S\), so all group contexts can be recomputed at the output. The Sherman–Morrison formula gives

\[
L^{-1}=I+\gamma' a b^\top,\qquad
\gamma'=-\frac{\gamma}{1+\gamma b^\top a}.
\]

Apply the projective action of \(L^{-1}\) on \(z'\) using the same stable origin formula with \(c'=-c/(1+\gamma b^\top a)\). The positivity of the inverse denominator follows from \(|\gamma b^\top a|\leq\gamma_0<1\). Normalized linear actions compose as the product of their operators. The formula therefore gives an exact inverse independently in each fixed matched group and throughout the ambient Euclidean space.

## Full determinant

At fixed \(S>0\) write \(\omega=z/\sqrt S\). The angular map is \(\phi(\omega)=L\omega/\|L\omega\|\). Let \(e_2,\ldots,e_m\) be an orthonormal tangent basis at \(\omega\). The oriented angular determinant is the determinant of the columns consisting of the output radial unit vector and the mapped tangents. Use

\[
D\phi(\omega)[e_j]
=\frac{(I-\phi(\omega)\phi(\omega)^\top)Le_j}{\|L\omega\|}.
\]

Subtracting multiples of the radial column preserves the determinant. The resulting determinant is \(\det L/\|L\omega\|^m\). The radial volume factors cancel because the radii of every group are unchanged. Listing all group radii before the angles makes the full Jacobian block triangular. Every derivative through the attention conditioner belongs to the lower block. The forward log-determinant for one pair group is

\[
\log(1+\gamma b^\top a)-\frac m2\log B.
\]

The inverse uses the negative of the first logarithm and computes its normalization factor at \(z'\) and \(L^{-1}\). Sum over the groups. Continuity extends the determinant to paired origins. The determinant stays positive, because \(1+\gamma b^\top a\geq1-\gamma_0\).

## Conditioning

For the damped implementation use the same coefficient

\[
c_i=\gamma_0\tanh(b_i^{\mathrm{loc}}+w_i\rho_i+\eta_i h_i(\rho)),\qquad
\eta_i=(1+S_i)^{-1/2},\quad |w_i|\leq1
\]

as in [the radial derivation](radial_pair.md#conditioning). Write \(R_i=\sqrt{S_i}\). With \(L_h\) the Lipschitz bound on the contextual readout, \(\|\operatorname{diag}(R)D\gamma\|\leq\gamma_0(2+L_h)\). The attention kernels give a bound on \(L_h\) independent of length for fixed feature widths and weights.

For a nonzero pair, differentiate \(z'_i=R_i L_i z_i/\|L_i z_i\|\), viewing the normalized vector and \(R_i\) as separate factors. The operator norm for the normalized-vector derivative inserts the reciprocal \(\|L_i z_i\|^{-1}\) and an orthogonal projector of norm at most one. With \(\|L_i\|\leq1+\gamma_0\) and \(\|L_i^{-1}\|\leq(1-\gamma_0)^{-1}\), a global bound is

\[
\|DF\|\leq1+\frac{1+\gamma_0}{1-\gamma_0}
+\frac{\gamma_0(2+L_h)}{1-\gamma_0}.
\]

The first term comes from \(DR_i\), the second from multiplying by the fixed linear operator, and the third from the contextual operator derivative. For inversion use \(D_{\gamma_i}L_i^{-1}=-L_i^{-1} a_i b_i^\top L_i^{-1}\). Its norm is at most \((1-\gamma_0)^{-2}\), while the minimum singular value of \(L_i^{-1}\) is at least \((1+\gamma_0)^{-1}\). This yields

\[
\|DF^{-1}\|\leq1+\frac{1+\gamma_0}{1-\gamma_0}
+\frac{(1+\gamma_0)\gamma_0(2+L_h)}{(1-\gamma_0)^2}.
\]

The bounds extend to zero by continuity and yield a positive lower bound for all singular values. They are per-layer statements. In the undamped variant a remote perturbation can change \(\gamma_i\) by a fixed amount while \(R_i\) grows, so the third term can grow with the input. The executable counterexample exercises the actual conditioner and shows the gap between the variants.

## Expressivity and scope

The rank-one update can move energy to an originally zero endpoint when its partner has a nonzero read projection, and a contextual perturbation in a separate matched pair can change this transfer. This preserves neither individual endpoint magnitudes nor directions. It does preserve the combined energy of each matched group and the full sequence energy. A fixed pairing gives the projective group on a family of spheres over these conserved totals. At fixed learned directions, a single update stays in the span of \(z\) and its write direction \(a\). Compositions with changing learned directions can expand that span. With fixed grouping and pairing, any deep composition still reduces on each fixed-total fibre to one projective linear operator. Shifting pairings, rotating feature groups, using angular edge nonlinearities, and including separate norm-changing feature maps remove premises of that restriction.

The prior normalized linear action on a sphere and its determinant occur in the angular central Gaussian construction, including modeling work on spherical flows. The research question here concerns using an exactly recoverable noncausal contextual coefficient, handling the Cartesian origin smoothly, bounding the global nonlinear Jacobian, and gaining practical amplitude and directional exchange. [Fisher-Bingham-like normalizing flows, §3.2](https://arxiv.org/html/2510.04762v1#S3.SS2)

[Implementation](../../src/candidates/projective_pair.py) · [Executable checks](../../experiments/projective_pair_checks.py) · [Raw evidence](../../experiments/results/projective_pair_checks.json)
