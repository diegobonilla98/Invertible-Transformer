# Finite-depth obstructions for matching phase flows

## Phase locality at fixed recoverable radii

Let \(V\) index complex planes. The generative map fixes the complete positive radius vector \(r\) and acts on \(\theta\in\mathbb T^V\). In layer \(\ell\), each block of a matching \(\mathcal M_\ell(r)\), including unmatched singletons, undergoes a two-sided diffeomorphism of just the phases in that block. Both the matching and every parameter may be arbitrary deterministic functions of the whole radius vector. In particular, radius-only global attention has no restriction on its readout dimension in this argument. Fix \(r\) throughout each conditional analysis. The initial phases are independent, with Haar law unless stated otherwise.

For \(S\subseteq V\), let \(E_\ell(S)\) be the union of blocks of \(\mathcal M_\ell(r)\) intersecting \(S\). Define the backward phase cone

\[
C_L(S)=E_1(E_2(\cdots E_L(S)\cdots)).
\]

It contains all initial phases read by the output on \(S\). Conditional on \(r\), two output groups \(A,B\) with \(C_L(A)\cap C_L(B)=\varnothing\) are independent. This follows by composing local dependency supports and using independence of the disjoint sets of initial phases. When all matching edges are in an undirected graph \(G\), a stronger-than-ball criterion is

\[
\operatorname{dist}_G(A,B)>2L-1,\qquad L\ge1.
\]

If a common initial variable influences two output vertices, there are two time-respecting paths from that vertex to the outputs. The paths first separate when one stays and one uses a matching edge. At the separation their distance is at most one, since a matching has at most one partner at any vertex. Afterwards, their distance can grow at most two per layer. This proves the claimed bound, including vertex paths with self steps. For \(L=0\) the outputs are the base. Actual backward cones can give a stronger obstruction than distance alone because the availability of the edges depends on their order. When all edges have physical separation at most \(R\), the same proof gives a gap above \(R(2L-1)\) in physical distance.

The matching separation criterion gives a sharp depth threshold for *the existence of phase dependence on a path*, in the class allowing the choice of schedule at each depth. Endpoints at distance \(d\) need at least \(\lfloor d/2\rfloor+1\) matching layers. For a witness with that many layers, all planes have unit radii. Apply the symmetric relative phase map on the middle edge first, then simultaneously apply the two outward edges of the path in each layer until the endpoints are reached. At any matched pair with incoming unit phasors \(u,v\), use the map

\[
\eta=\frac{1+b\overline u v}{|1+b\overline u v|},\qquad (u',v')=(u\eta,v\overline\eta).
\]

This is the equal-radius case of the reversible relative map. The seed relative moment \(E[u'\overline{v'}]\) is \(b_0\) for its gain \(b_0>0\). For a later branch, one carrier phasor \(U\) is paired with an untouched independent Haar phasor \(V\). The conditional mean of the fresh endpoint after the action is \(\kappa(b)U\) regardless of its orientation in the pair, where for Haar \(Z\)

\[
\kappa(b)=E\frac{Z+b}{|1+bZ|}
=\frac{d}{db}E|Z+b|>0,\qquad 0<b<1.
\]

The imaginary part vanishes by conjugation symmetry. The real derivative is strictly increasing, since the second derivative of the last expectation for \(b<1\) is \(E[(\operatorname{Im} Z)^2/|Z+b|^3]>0\) and the first derivative at zero vanishes. Taking successive conditional means along both branches gives the endpoint relative moment \(b_0\kappa(b)^{d-1}\). Common rotation symmetry keeps the endpoint marginals Haar. This attains the earliest possible depth for nonzero dependence. The strength of this single-pass witness decays with distance. Indeed \(\kappa(b)<\kappa(1)=2/\pi\) by dominated convergence at \(b=1\). This is a calculation for this witness, with no upper bound asserted for all schedules at the threshold. In the actual adjacent implementation an even-length cyclic shift can pair the first and last vertices directly. An ordinary path, an odd-length alternating path, and an even-length ring have different cones. [Relative map](edge.md)

## Phase likelihood factors and an exact population floor

Assume the conditional maps are \(C^1\) diffeomorphisms of the phase torus. Denote by \(\theta_t\) the phases at generative time \(t\), and by \(\Phi_{t,U}\) the inverse logdet term in layer \(t\) for block \(U\) at that layer's output. The within-fibre inverse Jacobian is block diagonal. Its log determinant therefore sums the block terms. In the full Cartesian likelihood the polar volume cancels in the conditional angular density because the radii stay fixed.

The density on the final phases has additive log-potentials

\[
\log q(\theta_L\mid r)=
\log q_0(\theta_0\mid r) + \sum_{t=1}^{L}\sum_{U\in\mathcal M_t(r)}
                         \Phi_{t,U}(\theta_{t,U};r).
\]

Here \(\theta_t\) is recovered by the inverse of the layers after \(t\). Substituting those inverses expands each term's possible final-coordinate support to \(E_L(\cdots E_{t+2}(E_{t+1}(U))\cdots)\). For an independent nonuniform base, the base log terms start from singleton phase supports at time zero. With Haar base those terms are constant. On the layer \(t\) term, at most \(L-t\) further expansions are made from a block of at most two. Therefore its support has at most \(2^{L-t+1}\) phases and graph diameter at most \(2(L-t)+1\). A term known to be constant or to have a smaller support can be removed or tightened. The generative schedule, rather than the likelihood program's traversal order, supplies the depth bounds.

This gives a distinct conditional independence statement. If no final log-potential support meets both \(A\) and \(B\), their phases are independent **conditional on the complement and on \(r\)**. Indeed the conditional log density splits into a sum of one function of \(A\) and one of \(B\). For example, with four path vertices an early center pair can be volume preserving, followed by two volume-changing endpoint pairs. The forward cones of vertices zero and three overlap. The Haar-base final law nevertheless factors between the two endpoint blocks because the center supplies no logdet term. More generally the log potential supports use only the suffixes of stages with nonconstant logdet. This conditional result does not rely on the marginal independence criterion.

Let the target on a fibre have density \(P_r\) relative to Haar proportional to

\[
w_\rho\!\left(\textstyle\sum_{j\in S} k_j\theta_j\right),\qquad
w_\rho(\psi)=\frac{1-|\rho|^2}{|1-\overline\rho e^{i\psi}|^2},
\quad 0<|\rho|<1,\quad k_j\in\mathbb Z\setminus\{0\}.
\]

The normalization is one. Integrating out any coordinate of \(S\) gives the Haar marginal on all remaining phases, even if \(|k_j|>1\), by the integer covering of the circle. The linear combination of phases has the wrapped Cauchy law. Its \(n\)-th nonnegative complex moment is \(\rho^n\). Expanding \(\log(1-\overline\rho e^{i\psi})\) in its absolutely convergent series gives

\[
D(P_r\|H)=-\log(1-|\rho|^2)
\]

for Haar phase law \(H\). If at least one \(k_j=1\), this teacher admits an independent elementary exact sampler. Transform the combination of phases by a circle Möbius map of parameter \(\rho\) and place the resulting phase increment into that pivot coordinate alone. For fixed other phases this changes just one circle coordinate by a diffeomorphism. The pivot recovers by the inverse Möbius, the unchanged phases retain Haar law independently of the transformed combination, and the full angular logdet is the scalar Möbius log slope. This teacher may read phases outside the model's available matching.

If no model log-potential support contains the full set \(S\), each log-potential has the same expectation under \(P_r\) as under Haar. Hence, for any such matching-flow density,

\[
D(P_r\|Q_r)=-\log(1-|\rho|^2)+D(H\|Q_r).
\]

Haar is the unique phase density attaining the floor, and the identity attains it whenever included in the model. The entire population phase likelihood objective agrees with the Haar objective up to the target-dependent constant in the KL decomposition. For \(L\) unrestricted-distance matching layers all potential supports contain at most \(2^L\) coordinates, so a teacher mode on more than \(2^L\) coordinates remains invisible to this objective. For nearest-neighbor matchings, any \(S\) with diameter greater than \(2L-1\) similarly cannot occur inside a factor. The same identity is valid without the global bound on graph distance if one checks the support sets of the actual schedule. This argument also treats high-order targets whose marginal pair correlations are all zero.

For simultaneous target interactions on disjoint sets \(S_1,\dots,S_k\), their density is the product of those wrapped Cauchy factors. Let \(P^*_r\) discard precisely the target factors whose sets \(S_j\) are not contained in any model log-potential support. Every model factor sees the same marginal under \(P_r\) and \(P^*_r\). The retained factors in \(\log p_r^*\) also have the same expectation under both. The resulting decomposition is

\[
D(P_r\|Q_r)=\sum_{j\text{ discarded}}-\log(1-|\rho_j|^2)+D(P^*_r\|Q_r).
\]

The sets and amplitudes may depend on \(r\). Integrate the exact identity against the target radial law and add its KL to the model radial law. With the common radial law and all factors discarded, the identity is globally sharp. With only some factors discarded, the rightmost term can be positive if the remaining target law is still unrepresentable. Disjointness matters. Products of overlapping phase factors can induce lower-order marginals by cancellation of Fourier frequencies.

Another bound addresses general targets without the wrapped phase structure. If two output groups have disjoint backward cones, their model conditional law is a product. For any target with finite KL, projecting to the two groups and using the product KL decomposition gives

\[
D(P\|Q)\ \ge\ D(P_R\|Q_R)+
\int_{\{r:C_L(A)\cap C_L(B)=\varnothing\}} I_{P_r}(\Theta_A;\Theta_B)\,dP_R(r).
\]

Group-level independence makes the mutual information across multiple disjoint target pairs additive when their component pair laws are independent. Pairwise independence statements alone do not generally justify adding separate marginal KL bounds. The factor-support argument above gives an additive result when its separate hypotheses hold.

## Balanced hyperedges realize the high-order target

On a hyperedge of \(m\) positive planes let \(u_i=z_i/r_i\) and \(q=\prod_i u_i^{k_i}\), for nonzero integers \(k_i\). Let \(A\) be a function of recoverable radii with \(|A|\le \rho<1\). Choose a radius-dependent real split \(\alpha\) with \(k^\top\alpha=1\) and every entry nonzero. A constant split \(\alpha=v/(k^\top v)\) for such a vector \(v\) is one option. Set

\[
\Delta=-2\arg(1+\overline A q),\qquad z'_i=z_i e^{i\alpha_i\Delta}.
\]

The argument has a smooth right-half-plane branch because \(\operatorname{Re}(1+\overline A q)\ge1-\rho\). It does not involve taking an ambiguous root of \(q\). The output character satisfies \(q'=q e^{i\Delta}=M_A(q)\) and

\[
1-\overline A q'=\frac{1-|A|^2}{1+\overline A q}.
\]

The backward argument is the negative of the forward argument on the same branch. The split and the gain magnitude recover from the unchanged radii. Negating \(A\) and repeating gives the inverse. Holding the radii fixed, the angle Jacobian is \(I+\alpha k^\top\partial_\psi\Delta\), with \(\psi=\arg q\) a local coordinate. The determinant lemma gives the full Cartesian determinant

\[
1+\partial_\psi\Delta=\frac{1-|A|^2}{|1+\overline A q|^2}.
\]

The radial block is identity, with only off-diagonal derivatives through the radius controls. The input and output polar factors cancel. For Haar phase input, the inverse slope is exactly \(w_A(\sum k_i\theta'_i)\), so this achieves the high-order wrapped teacher directly. No pivot with \(k_i=1\) is needed. Every plane generically changes both Cartesian coordinates, while their radii remain invariant. A product guard \(A=\rho C(t(r))\prod_i g(r_i)\) with \(t(r)=r^2/(1+r^2)\), \(g(r)=4t(r)(1-t(r))\) and bounded \(C^1\) control \(C\) gives a global \(C^1\) extension with a constant split. At any zero-radius plane \(s\), \(A\) vanishes as \(O(r_s^2)\). The possible \(1/r_i\) singularities in the derivative of \(q\) are canceled by that plane's quadratic guard, including simultaneous zeros. The correction \(F(z)-z\) and its first derivative tend to zero at a singular hyperedge, so it extends there by identity, in both directions. The product guard can become very small for large hyperedges.

A radius-adaptive split avoids this attenuation while retaining a uniform single-layer conditioning guarantee. Put

\[
T=\sum_i k_i^2 r_i^{-2},\qquad \alpha_i=\frac{k_i r_i^{-2}}{T},\qquad
S_-=\frac1m\sum_i r_i^{-1},\quad S_+=\frac1m\sum_i r_i^2,\quad
G=\frac{1}{1+\eta(S_-+S_+)},\quad A=\rho G C,
\]

with \(\eta>0\). The radius conditioned control \(C\) has norm at most one and an ambient derivative operator bound \(L_C\). The physical norm of the split is \(\|\operatorname{diag}(r)\alpha\|=1/\sqrt T\), and \(\|Dq\|=\sqrt T\), so their product is exactly one. Let \(w_i=k_i^2 r_i^{-2}/T\). The radius derivative of the split is

\[
\bigl(\operatorname{diag}(r)D_r\alpha\bigr)_{ij}
=-2\alpha_i\delta_{ij}+2r_i\alpha_i w_j/r_j .
\]

Its norm is at most four. The diagonal part has norm at most two because \(|k_i|\ge1\). The rank-one part has norm at most two since \(\|w/r\|^2=\sum_i k_i^4 r_i^{-6}/T^2\le T\). Also

\[
\frac{\|\nabla S_-\|}{\sqrt T}\le S_-,\qquad
\frac{\|\nabla S_+\|}{\sqrt T}\le 2 S_+/m,\qquad
\frac G{\sqrt T}\le \frac{G\sqrt{S_+}}{\sqrt m}\le\frac{1}{2\sqrt{\eta m}}.
\]

These follow from \(\max_i r_i^{-1}\le m S_-\) and Cauchy–Schwarz. Thus

\[
\frac{\|D A\|}{\sqrt T}\le
\rho \bigl[\eta G^2(S_-+2S_+/m)+G L_C/\sqrt T\bigr].
\]

Differentiating the phase correction adds at most \(4|\Delta|+2(\|DA\|/\sqrt T+|A|)/(1-\rho)\) to the norm of the frozen rotations. Since \(|\Delta|\le 2|A|/(1-\rho)\), both ambient derivative norms are bounded above by

\[
1+\frac{2\rho}{1-\rho}\left(\frac{11}{2}+\frac{L_C}{2\sqrt{\eta}}\right).
\]

The bound does not depend on the order of the hyperedge. Simultaneous disjoint hyperedges preserve it when \(L_C\) is the Euclidean operator bound for the joint controller. The split and phase terms act blockwise, and the controller term is multiplied by a block diagonal operator with largest block norm \(G/\sqrt T\). For the implemented signed radius attention, the group summary \(m^{-1}\sum_i(t_i,t_i^2,k_it_i)\) has operator norm at most \(\sqrt6\) in the \(t\) coordinates for \(k_i=\pm1\), and \(t(r)\) has uniformly bounded Cartesian derivative. At fixed head count and width, the same signed factor attention bound as in the compact radial chart controls the full controller derivative independently of the number and order of groups.

As any radius in a given hyperedge vanishes, \(G\le m r_s/\eta\) and \(1/\sqrt T\le r_s\). Its displacement has norm bounded by \(|\Delta|/\sqrt T=O(r_s^2)\) for fixed \(m\), and its Jacobian correction tends to zero by the sharper bounds before taking the uniform maxima. This gives the \(C^1\) extension by identity on every zero-radius stratum, even though \(\alpha\) separately need not have a unique limit when several radii vanish. Radii from another frozen group enter the controller through the smooth \(t\). If positive radii are independent with a common distribution and both \(E[R^{-1}]\) and \(E[R^2]\) finite, \(G\) converges in probability to \([1+\eta(E[R^{-1}]+E[R^2])]^{-1}>0\) as the hyperedge grows. For a Rayleigh scale of one this limit is \([1+\eta(\sqrt{\pi/2}+2)]^{-1}\). Per-plane angular changes can still shrink because the split assigns a total signed phase change of order one across the hyperedge. The scalar likelihood gain for an individual high-order relation remains of order one, so this construction alone gives no extensive per-plane density gain as the order grows.

The implementation uses signs \(k_i=\pm1\), arbitrary leading batch dimensions, even feature dimension, and disjoint contiguous groups of complex planes. A real pairwise product has \(O(m)\) arithmetic and \(O(\log m)\) reduction depth per hyperedge. Relative radius ratios avoid materializing very large inverse squares. Whole-group radius statistics use an algebraically canceled common scale. Groupwise angle factors have one direct branch-safe \(\operatorname{atan2}\) evaluation per group, with no numerical inversion. These details concern the candidate, while the independent evaluator tests its finite-precision behavior. Higher-order oscillator interactions already use linear combinations of phases. The contribution examined here is their exact finite invertible angular transport with a recovered adaptive split, a tractable ambient determinant, and a size-uniform derivative bound. [Implementation](../../src/candidates/adaptive_hyperedge_phase.py) · [Audit](../../experiments/adaptive_hyperedge_phase_checks.py) · [Higher-order phase interaction precedent](https://arxiv.org/abs/2503.21587) · [Controller bound](compact_pair_radial.md#cartesian-conditioning)

## Scope and robustness

The results allow an intervening deterministic radius-only update if the full original radii remain functions of the final radii. Conditioning on the latter then fixes every intermediate radius and any radius-dependent schedule. Arbitrary Cartesian feature mixing, angle-dependent radius updates, or phase-dependent routing can add dependencies or cause conditioning on output radii to introduce correlations. A phase-sensitive global summary can bypass the depth bound even in one stage. For example, broadcasting the unmodified unit phase \(u_j\) and applying \(u_i\mapsto M_{\rho u_j}(u_i)\) creates the wrapped pair density conditional on radii, although there is no local edge. The relevant graph for that operation includes a phase communication path from \(j\) to \(i\). A phase-correlated base also invalidates the stated Haar-base floor. A zero radius carries no phase randomness. For the relative maps the edge gain is zero if either radius vanishes, and one can delete such edges on the corresponding fibre. The conditional angular statements then concern the positive planes.

If only a noisy radius observation \(\widetilde R\) is conditioned on, exact conditional independence given \(R\) need not survive. For noise generated independently of the output phases given \(R\), if a group's cones are disjoint at every radius in question then \(\Theta_A,R,\Theta_B\) form a conditional Markov chain given \(\widetilde R\). Consequently the residual model mutual information is at most the smaller of \(I_Q(\Theta_A;R\mid\widetilde R)\) and \(I_Q(\Theta_B;R\mid\widetilde R)\). An invertible phase-dependent radius such as multiplying a positive radius by \(\exp[\lambda(\cos\theta_i+\cos\theta_j)]\) can instead change what conditioning means, even if the two phases themselves are never updated.

A weaker population robustness bound uses conditional phasor displacement. At fixed exact radii let \(W_i,W_j\) have an independent ideal model law, coupled to approximate implementation phasors \(V_i,V_j\). Write \(e_i=E|V_i-W_i|\) and \(e_j=E|V_j-W_j|\), with all phasors unit. If the target has zero marginal first moments and \(E_P[U_i\overline U_j]=\rho\), and \(\tau=\operatorname{TV}(P_{ij},Q_{ij})\), then

\[
|\rho|\ \le\ 2\tau+e_i+e_j+(2\tau+e_i)(2\tau+e_j).
\]

For the proof, \(|E W_h|\le 2\tau+e_h\) at either endpoint \(h\) by the total variation bound on bounded test integrals. The product test \(V_i\overline V_j\) differs in expectation from \(W_i\overline W_j\) by at most \(e_i+e_j\), and the ideal moment factors. Combining these two bounds yields the inequality. Any resulting lower bound on \(\tau\) yields a KL floor by Pinsker's inequality. This is a statement under a displacement hypothesis, not a floating-point certificate for the implemented models.

The locality premise relates to round-radius locality and finite-range factors of independent variables. Existing flow depth bounds use other architecture classes and assumptions. The contribution examined here is the matching-specific separation, the inverse likelihood factor calculation with an attaining conditional phase target, and their application to radius-only contextual flow. [Linial, distributed locality](https://epubs.siam.org/doi/10.1137/0221015) · [Holroyd and Liggett, block factors](https://arxiv.org/abs/1403.2448) · [Koehler et al., flow depth and conditioning](https://proceedings.mlr.press/v139/koehler21a.html) · [Bhattacharyya et al., alternatives for long-range flows](https://openaccess.thecvf.com/content_CVPR_2020/papers/Bhattacharyya_Normalizing_Flows_With_Multi-Scale_Autoregressive_Priors_CVPR_2020_paper.pdf)

[Executable matching, quadrature and propagation checks](../../experiments/phase_graph_depth_checks.py) · [Raw JSON](../../experiments/results/phase_graph_depth_checks.json)
