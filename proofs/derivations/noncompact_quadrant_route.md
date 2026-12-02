# Noncompact quadrant routing with exact volume change

This construction gives output-recomputable path matching, full-rank exchange of two selected token rows, and nonzero ambient logdet on unbounded regions. It uses no upper energy collar or half-line chart. A width-independent global distortion bound follows by damping the responses to route and radius variations. The bound preserves full derivative rank at ordinary input scales. A separate lower bound limits how strongly this rank can be used across a fixed-width selector transition.

## Route and pair action

Take a path on \(N\ge1\) token positions with feature dimension \(D\ge2\). Edge priorities alternate high and low. Let \(\tau>0\). Define a \(C^1\) token label \(s_i=(3z_i-z_i^3)/2\) with \(z_i=\operatorname{clamp}_{[-1,1]}(x_{i1}/\tau)\). In particular \(s_i=\operatorname{sign}(x_{i1})\) when \(|x_{i1}|\ge\tau\), with zero derivative on both plateaus. Put \(c_{ij}=(1+s_i s_j)/2\). Write \(H_{a,b}\) for the cubic smoothstep on \([a,b]\), constant outside the interval. Use eligibility \(B_e=H_{3/4,1}(c_e)\) and blocking \(O_e=H_{1/2,3/4}(c_e)\). A high edge has gate \(g_e=B_e\). A low edge has gate \(g_e=B_e\prod_{f\sim e}(1-O_f)\) over its adjacent high edges. The high edges are disjoint, as are the low edges. When a high edge is eligible its blocking is one, so two gates incident to one vertex cannot both be positive. The gate rule is smooth and independent of all vertices outside those local conflicts.

An eligible pair can move only when both first features satisfy \(|x_{i1}|,|x_{j1}|>\tau\). On that branch they have the same plateau sign. Put \(\sigma_i=\operatorname{sign}(x_{i1})\), \(\sigma_j=\operatorname{sign}(x_{j1})\), and use Euclidean affine coordinates

\[
(r,s)=(\sigma_i x_{i1}-\tau,\ \sigma_j x_{j1}-\tau),\qquad
(r,s)=R(\cos\theta,\sin\theta),\quad R>0,\quad 0<\theta<\pi/2.
\]

Write \(u,v\in\mathbb R^{D-1}\) for the remaining features of the two tokens and \(Q=\sqrt{\|u\|^2+\|v\|^2}\). Fix \(0<A<B<\pi/4\), \(R_0,q_0>0\), \(|a|<A/2\) and \(0\le\beta_0\le\pi/2\). Let \(b(t)=1-2t^2\) for \(|t|\le1/2\), \(b(t)=2(1-|t|)^2\) for \(1/2<|t|\le1\), and zero otherwise. Use

\[
\begin{aligned}
t&=(\theta-\pi/4)/A,&
\chi(\theta)&=1-H_{A,B}(|\theta-\pi/4|),\\
\rho(R)&=\frac{2RR_0}{R_0^2+R^2},&
h(R)&=H_{0,R_0}(R),&
d(Q)&=\frac{q_0}{\sqrt{q_0^2+Q^2}} .
\end{aligned}
\]

The pair retains \(R\), sends \(\theta\) to \(\theta'=\theta+a g_e\rho(R)b(t)\), and rotates its payload by

\[
(u',v')=(\cos\beta\,u+\sin\beta\,v,\ -\sin\beta\,u+\cos\beta\,v),\qquad
\beta=\beta_0 g_e h(R)\chi(\theta)d(Q).
\]

Reconstruct the first features with the same signs, at \(\tau+R\cos\theta'\) and \(\tau+R\sin\theta'\) in magnitude. Zero-gate or unsupported branches are identity. The optional learnable gains use \(|a|\le0.49A\) and \(0<\beta_0<\pi/2\) under bounded scalar parametrizations. [Prototype](../../src/candidates/noncompact_quadrant_route.py)

## Global inverse, boundary regularity and ambient logdet

For each fixed \(R,g_e\), the angular derivative is \(m=1+a g_e\rho(R)b'(t)/A\ge1-2|a|/A>0\). The angle map fixes the complement of \([\pi/4-A,\pi/4+A]\) and maps that interval onto itself. It preserves the whole positive quadrant and the angular guard \(\chi\), which is constant on the moved interval. Payload rotation preserves \(Q\). A moved token's first feature keeps its original sign and still has magnitude greater than \(\tau\), so all plateau labels and all route gates are unchanged. Other tokens keep all coordinates. Thus the inverse recomputes \(g_e,R,Q,\chi\) from its own input, reverses the payload rotation, and solves the independent scalar angular inverse on each selected pair.

In normalized angle units, write \(k=a g_e\rho(R)/A\), so the scalar law is \(t'=t+kb(t)\). The input knots are \((-1,-1/2,1/2,1)\) with output knots \((-1,-1/2+k/2,1/2+k/2,1)\). On the three bins with lower input knot \(t_j\) and output knot \(y_j\), write \(l=t-t_j\) and \(t'-y_j=m_jl+q_jl^2\). The two coefficients are respectively \((1,2k)\), \((1+2k,-2k)\), and \((1-2k,2k)\). With the output bin located by these knots, the inverse is

\[
l=\frac{2(t'-y_j)}{m_j+\sqrt{m_j^2+4q_j(t'-y_j)}}.
\]

All forward slopes are positive, the formula also covers \(k=0\), and it is identity outside the three bins. The inverse uses the same matched pairs and controls, which proves both compositions.

Both corrections are \(C^1\) in the interior positive quadrant, including across angle and taper joins. If exactly one of \(r,s\) reaches zero at a fixed point with \(R>0\), then both angular controls are zero in a neighborhood, since the polar angle is then separated from both angular supports. As \(r,s\to0\) together, \(\rho=O(R)\), \(h=O(R^2)\), and \(Qd(Q)\le q_0\). The first-feature and payload corrections are \(O(R^2)\), and their derivatives tend to zero. This follows by the polar gradients \(\|DR\|=1\), \(\|D\theta\|=1/R\) and the bounded radial damping derivatives. The inverse enjoys the same estimates by the fixed positive angular slope margin. At a zero route gate, \(Dg_e=0\) since the gate is nonnegative and \(C^1\). The disjoint pointwise sum of edge corrections therefore extends by identity to a global \(C^1\) diffeomorphism. The losing edge is permitted to compute unrelated descriptors when its correction is zero. Such a descriptor cannot independently be passed to another controller without first making it recoverable.

At any state, final first features of a moving pair lie on plateau labels. The derivative of the gates with respect to the coordinates of **any** moving token is zero. Inactive rows have identity output and identity derivative there. Thus ordering inactive coordinates before active pairs makes all derivatives through gates off-diagonal. For one held-gate pair, polar volume in the first two coordinates is \(R\,dR\,d\theta\). The radius is unchanged, so the first coordinate Jacobian is \(m\). The payload map, with the first-feature coordinates held fixed, is a rotation with angle depending on its norm \(Q\). The fixed-angle derivative is orthogonal with determinant one. The angle-gradient correction is a rank-one shear because \(Q\) is invariant along the rotation direction. It has determinant one as well. The first feature map does not read the payload, so derivatives of payload through first features are triangular. The affine signs and translations have matching absolute Jacobians in both directions. The full ambient logdet is therefore

\[
\log|\det DF|=\sum_{\mathrm{supported}\ e}\log\left(1+a g_e \rho(R_e)b'(t_e)/A\right).
\]

The inverse negates it at the reconstructed coordinates. At \(\theta=\pi/4+A/4\), \(a>0\) and \(g_e=1\), the pair logdet is \(\log(1-a\rho(R)/A)<0\) for every finite \(R>0\). This exhibits volume change on an unbounded region. Along this ray the first-feature displacement tends to \(2|a|R_0 b(1/4)>0\).

## Dimension-independent bounds and a width trade-off

Use the full Euclidean tensor norm and induced operator norms. It is enough to bound \(Dg\) on the rows for pairs that can actually act. For a high active edge, both endpoints are on a plateau and \(Dg_e=0\). For a low active edge the derivative depends on at most the two outside endpoints of its incident high edges. Each absolute coefficient is bounded by \((\sup |H_{1/2,3/4}'|)/2\) times \(\sup |s_i'|\), namely \(9/(2\tau)\). Each vertex is an outside endpoint for at most one low edge on the alternating path. Hence

\[
L_g=\frac{9}{\sqrt2\,\tau}
\]

bounds the Euclidean Jacobian of the relevant gate rows uniformly in \(N\). At zero action rows there is no derivative contribution from a changing edge.

Write \(p=2/A\), \(q=3/[2(B-A)]\), and \(m_*=1-|a|p>0\). On the first-feature pair, the frozen \(\theta\)-shift is an isometry; differentiating its selected angle produces a correction with norm bounded by

\[
C_1=|a|\left(\sqrt{1+p^2}+2R_0 L_g\right).
\]

Indeed \(R|\rho'|\le1\) and \(R\rho\le2R_0\). The radial and angular gradients are orthogonal, so the product of their resulting local dual norm with \(R\) is at most \(|a|\sqrt{1+p^2}\). The gate term supplies \(2|a|R_0 L_g\) by disjoint pair supports. For inverse differentiation, the correction is divided by \(m_*\) in the bound. More explicitly if \(\delta(\theta,R,g)=a g\rho(R)b((\theta-\pi/4)/A)\), the inverse angle difference has differential

\[
d(\theta-\theta')=-\frac{\partial_\theta\delta\,d\theta'
+\partial_R\delta\,dR+\partial_g\delta\,dg}{1+\partial_\theta\delta}.
\]

The same angular and radial geometry holds at the inverse input.

For the payload correction use \(Qd(Q)\le q_0\), \(Q|d'(Q)|\le2/(3\sqrt3)\), \(\sup |h'|\le3/(2R_0)\), and \(\sup h(R)/R\le9/(8R_0)\). The last follows by maximizing \(3l-2l^2\) for \(l=R/R_0\in[0,1]\). The derivative through the selected angle therefore has norm at most

\[
C_2=\beta_0\left[q_0\left(L_g+
\sqrt{(3/(2R_0))^2+(9q/(8R_0))^2}\right)+2/(3\sqrt3)\right].
\]

In the inverse, \(\chi\) is evaluated from the output angle and remains an invariant, so this same bound applies directly. Combining the row-block residual estimates after the frozen orthogonal actions gives

\[
\|DF\|\le1+\sqrt{C_1^2+C_2^2},\qquad
\|DF^{-1}\|\le1+\sqrt{(C_1/m_*)^2+C_2^2}.
\]

These are global Lipschitz bounds by straight-line integration. They are independent of \(N,D\) at fixed positive \(R_0,q_0,\tau\), with no imposed upper limit on pair norms. They tend to one as \(a,\beta_0\to0\). The optional learnable gains have fixed bounds independent of width. Both directions use \(O(ND)\) work and storage at path degree two, and all pair operations occur in parallel. On a finite simple graph of bounded degree \(\Delta\), the same proof uses a public proper edge coloring with an ordering of colors. Let each edge read the blocking factors of all higher-color adjacent edges. In the supported rows, each such factor differentiates through at most one outside endpoint with absolute contribution at most \(k=9/(2\tau)\). There are at most \(2(\Delta-1)\) terms per row and at most \(\Delta\) terms per outside vertex column, since the moving endpoints form a matching. Thus \(L_g\le k\sqrt{2\Delta(\Delta-1)}\), still independent of \(N,D\). This extension has a proof and the implementation uses the path.

At \(R=R_0,\ \theta=\pi/4,\ Q=0,\ g_e=1\), both angular and radial partial derivatives of the first-feature shift vanish. The first-feature derivative is an ordinary planar rotation through \(a\). The payload derivative is the ordinary rotation through \(\beta_0\), and the cross-coordinate derivative into the payload vanishes at \(Q=0\). The Cartesian cross-token Jacobian block has singular values \(|\sin a|\) and \(\sin\beta_0\) repeated \(D-1\) times. This gives full rank when \(a,\beta_0>0\), with exact quarter-turn payload exchange for \(\beta_0=\pi/2\). For three tokens, patterns \((+,+,-)\) and \((-,+,+)\) actually switch the donor of token 1 between the two neighbors at the same receiver state. The first feature magnitude is \(\tau+R_0/\sqrt2\); it need not grow with the total feature count or sequence length.

A width-independent bound does impose a strength trade-off for this desired routing behavior. Use the low edge \((0,1)\), put payload \(v\) of norm \(Q\) at token 1 and zero payload at token 0, and let their first features have \(\theta=\pi/4,\ R=R_0\). Compare competitor token 2 with first feature zero or \(+\tau\). The low edge is fully on at zero and fully blocked at \(+\tau\), so the change in token 0 output payload has norm \(Q\sin(\beta_0d(Q))\). The full input change has norm \(\tau\). Any global Lipschitz constant is at least \(Q\sin(\beta_0d(Q))/\tau\). To retain a nonvanishing rotation angle at payload size \(Q=\Theta(\sqrt D)\) under this fixed-width selector change, the bound must grow at least as \(\sqrt D/\tau\). The same consequence holds for any other map realizing these two transfers. With fixed \(q_0\), the displacement stays bounded and the tail angle shrinks. Thus full derivative rank and strong all-feature transport have distinct width behavior.

## Scoped population identifiability

Fix a source law whose payloads are independent centered isotropic Gaussians with **distinct known variances across token positions**, independent of the first features. As one concrete absolutely continuous law, choose independent signs with positive probabilities and positive first-feature distances with densities on an interval around \(R_0/\sqrt2\). Use a sufficiently narrow interval for the first-feature pair angles to be in the inner guard for either compatible edge. Work conditional on any observed vector of plateau signs \(s\in\{-1,+1\}^N\) with positive probability. The labels are unchanged and the matching is fixed within this conditional law. The following claims concern that law and the stated family of transforms.

For an active pair \(i,j\) and fixed \(Q>0\), the source angular law on the sphere has independent sign symmetries within each token, and the per-coordinate variances are \(\lambda_i(Q)\) and \(\lambda_j(Q)\) with zero cross covariance. The share \(\|u\|^2/Q^2\) has beta law with parameters \(((D-1)/2,(D-1)/2)\), exponentially tilted by

\[
\kappa=\tfrac12Q^2(\sigma_j^{-2}-\sigma_i^{-2}),
\]

where \(\sigma_i^2,\sigma_j^2\) are the two known source variances. This follows by writing the angular Gaussian density on a sphere. The share's mean is \(1/2\) at zero tilt, and its derivative in tilt is its strictly positive variance. Thus \(\lambda_i-\lambda_j\) has the sign of \(\sigma_i^2-\sigma_j^2\) at every \(Q>0\).

Conditional on the recoverable \(R,Q,\chi\) and sign labels, the payload angle \(\beta\) is fixed. The off-diagonal per-coordinate covariance within a selected pair is \((\lambda_j-\lambda_i)\sin(2\beta)/2\). Since \(Q>0\) almost surely and \(\beta_0\le\pi/2\), this has a strict constant sign on the event of positive action and is zero otherwise. Averaging over the first-feature radii and \(Q\) retains that sign whenever the pair has positive probability of acting. Across distinct selected pairs or an unmatched token, the independent input sign symmetries on each whole payload pair give zero cross covariance even after averaging. Thus the support of the conditional cross covariance identifies exactly the selected edges with positive probability of payload rotation. This is a population result for a known anisotropic base. Equal endpoint variances make the payload angle unidentifiable through this argument, since the conditional spherical law is then rotation invariant.

This identifies the effective matching even if the relation between the observed labels and unknown edges is withheld. With known path, phase and gate formula the conditional covariance is a validation witness. After identifying a pair, let \(\Sigma\) be its observed per-coordinate bivariate covariance conditional on \(R,Q,\chi,s\). Then

\[
(\Sigma_{11}-\Sigma_{22},-2\Sigma_{12})
=(\lambda_i-\lambda_j)(\cos2\beta,\sin2\beta).
\]

The known sign of \(\lambda_i-\lambda_j\) and angle range uniquely determine \(\beta\) on these strata. Conditional distributions are interpreted almost everywhere in the invariants. Separately, on a stratum with \(\chi=1\) and positive density of the input angle, the increasing first-feature scalar map is the unique monotone quantile transport \(F_{\theta'\mid S}^{-1}\circ F_{\theta\mid S}\) with \(S=(R,Q,\chi,s)\) and known base law. Outside its active support the angle is fixed by definition. Thus both the payload action and angular volume warp have scoped density-identifiability witnesses. Their scope is conditional on the specified known base and architectural class.

The scalar angular chart uses established constructions for exact flows on intervals and circles. Local competition and the compactly supported rotation both have precedents. The comparison here concerns simultaneous recomputation, volume change and width-uniform conditioning on a noncompact route region. Broader priority remains open. [Flows on tori and spheres](https://proceedings.mlr.press/v119/rezende20a.html) · [Local weighted matching](https://arxiv.org/abs/cs/0410047) · [Compact route construction](localized_chamber_transport.md)

## CPU audit

The FP64 prototype checks both inverse compositions on independent inputs, explicit Jacobian logdet in both directions, parameter and input derivatives against finite differences, and batched execution. The cross-token block had minimum singular value \(\sin(0.1)=0.0998334\) and maximum one for two donor choices at widths 2, 4, 12 and 32. The selector magnitude was 1.1071. At the two-endpoint boundary, the measured residual derivative scales linearly with \(R\) down to \(10^{-8}\) and the correction scales quadratically. At a single-axis boundary the output and Jacobian are exact identity. The unbounded support fixture measures first-feature displacement 0.174952 at \(R=10^{12}\), consistent with the analytic limit 0.175. At \(10^{200}\) this displacement is below FP64 output resolution. The logdet remains finite in that fixture. The full fractional-gate Jacobian agreed within \(9\times10^{-16}\), and its finite-difference input and parameter discrepancies were below \(2\times10^{-10}\). A negative learned gain with angular slope 0.02000022 gave logdet closure within \(3.84\times10^{-13}\) and sampled condition 50.39.

A small-gain example with \(\tau=0.6,R_0=0.5,q_0=0.8,A=0.45,B=0.73,a=0.02,\beta_0=0.035\) certifies forward and inverse norms below 1.725 and 1.738. The six competitor-transition probes gave maximum norm 1.071. This example certifies full rank at ordinary coordinate scales and limited transfer amplitude. The higher-gain fractional gate fixture had sampled condition 21.90. No trained density, learned-route or GPU result is claimed.

Run \(\texttt{python -m experiments.noncompact_quadrant_route_checks}\). [Executable checks](../../experiments/noncompact_quadrant_route_checks.py) · [Raw JSON](../../experiments/results/noncompact_quadrant_route_checks.json)
