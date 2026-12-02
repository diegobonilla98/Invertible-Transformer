# Exact route switching on overlapping candidate edges

A single globally invertible layer can select a matching from a fixed bounded-degree candidate graph, move both Cartesian endpoints with full-rank exchange, and taper each edge on its own switching boundaries. Recoverable plateau labels supply the local competition. A compact energy collar acts separately on each candidate pair. Neither an unrelated token's sign wall nor its latent energy disables the layer elsewhere. The construction gives a one-pass matching and permits unmatched vertices.

## Local competition and charts

Fix \(D\ge1\) and a finite simple graph on the token indices, of maximum degree \(\Delta\). Orient each candidate edge by a public order. For an edge \(e=(i,j)\), write \(f\sim e\) when a different candidate edge intersects \(e\). Let \(H_{a,b}\) be the \(C^1\) cubic smoothstep from 0 to 1 on \([a,b]\), constant outside the interval. Fix \(\tau>0\). Define the recoverable soft sign, compatibility and competition scores by

\[
s_i(X)=\operatorname{sign}(x_{i1})H_{\tau/2,\tau}(|x_{i1}|),\qquad
c_e=\frac{1+s_i s_j}{2},\qquad w_e=c_e+p_e,
\]

where \(p_e\) is a fixed public priority. The label is globally \(C^1\), including at zero where it vanishes on an open neighborhood. Use a fixed margin \(\delta>0\) and set

\[
g_e=H_{3/4,7/8}(c_e)\prod_{f\sim e}H_{\delta,2\delta}(w_e-w_f).
\]

If \(g_e>0\), then \(w_e>w_f+\delta\) for every \(f\sim e\). Two intersecting edges cannot both have positive gates. The set \(M(X)=\{e:g_e>0\}\) is therefore a matching. Gate \(g_e\) depends on the endpoints and the competing edges' endpoints. In particular a change of state at a vertex outside that neighborhood leaves it unchanged. An edge whose gate is positive can still lose its own action to its energy collar, leaving its endpoints idle while blocking competitors.

At a nonzero first feature, write \(\sigma_i=\operatorname{sign}(x_{i1})\) and use a local chart

\[
h_\sigma(z)=(\sigma f(z_1), z_2,\ldots,z_D).
\]

Require \(f\) to be an explicitly invertible, increasing \(C^1\) scalar diffeomorphism on a neighborhood of \([-\sqrt B,\sqrt B]\), with \(f(z_1)\ge\tau\) on this interval, for fixed \(0<A<B<\infty\). For example use softplus with \(\tau=\operatorname{softplus}(-\sqrt B)\), \(f(t)=c+\operatorname{arsinh}t\) with \(c>\tau+\operatorname{arsinh}\sqrt B\), or \(f(t)=c+t\) with \(c>\tau+\sqrt B\). The latter two define a local chart near each of two translated centers. They need no chart approaching a sign wall. The compact support condition below permits the chart to be undefined for other magnitudes.

For \(e=(i,j)\), let \(Z_e\) be the two decoded rows, \(E_e=\|Z_e\|_F^2\), and \(G_e=Z_e^\top Z_e\). With a \(C^1\) function \(\chi\) into \([0,1]\) equal to 1 for \(E\le A\) and zero for \(E\ge B\), choose the angle

\[
\theta_e=g_e\chi(E_e)
\left[\frac\pi2+\eta\tanh\left(\langle w,\operatorname{diag}G_e\rangle\right)\right],
\qquad \|w\|\le1,\quad 0\le\eta<\frac\pi2.
\]

Rotate the pair by \((z_i',z_j')=(\cos\theta_e z_i+\sin\theta_e z_j,-\sin\theta_e z_i+\cos\theta_e z_j)\), and reconstruct it in the same charts. A pair with \(g_e=0\) or lying outside the chart support \(E_e<B\) contributes zero correction. Compute all edge corrections in parallel and add each to its two public endpoint slots. The corrections in a given state have disjoint support, so this is the same update as explicitly gathering the selected matching.

## Inverse, gluing and exact determinant

If an edge moves, the latent rotation preserves \(E_e,G_e\). Its two output first features stay in the same sign class, with magnitudes at least \(\tau\), as both output latent rows remain in \(E_e<B\). Thus each moving endpoint has the same plateau sign \(s_i=\sigma_i\) before and after the action. Every other endpoint is unchanged. The global soft sign vector, all edge scores, all gates and the selected matching are consequently invariant. The inverse recomputes them from its input, recomputes \(E_e,G_e\) on the same selected edges, and reverses the angles. The two compositions follow. A losing overlapping edge's energy can change, so its unweighted energy cannot be included among recoverable controls.

Each pair correction is a \(C^1\) function where its charts are defined. The chart support closure is compact in the two row variables and lies away from the zero-magnitude sign wall. At its outer boundary \(\chi=\chi'=0\). The correction and its first derivative vanish there, so define it to be zero outside. Where a competition gate is zero, \(Dg_e=0\) since the gate is nonnegative and differentiable on the full domain. The corresponding edge correction and derivative vanish there, including tied scores and switches. The sum of the edge corrections therefore defines a global \(C^1\) diffeomorphism in both directions. No chart is differentiated at a sign wall.

For the derivative at a state, use the local chart on all pairs with \(g_e\chi(E_e)>0\) and the original coordinates at all other vertices. Let \(R\) be the direct sum of the frozen rotations and identities. Let \(V\) send angle perturbations to their infinitesimal rotations of the respective latent pairs. The full derivative in these local coordinates is \(R(I+VD\theta)\). Each relative guard and learned angle statistic is invariant under every independent rotation of the selected pairs. This includes the raw edge gates, since the soft signs stay on the plateau along such rotations. Thus \(D\theta\,V=0\) and \((VD\theta)^2=0\). The chart determinant is one and the ambient determinant is

\[
\log|\det DF|=\sum_{i\text{ in supported pairs}}\big[\log f'(z'_{i1})-\log f'(z_{i1})\big].
\]

The expression accounts for derivatives through competitors, even when a competitor's endpoint is stationary and inside the soft-label ramp. The endpoint remains fixed and its derivative enters an off-diagonal block. Reversing the angles changes the sign of the logdet along the inverse. Identity-boundary points extend by continuity.

The optional global controller uses fixed edge slots with state signature \(T_e=m_e(1,\operatorname{diag}G_e/B)\), where \(m_e=g_e\chi(E_e)\). It appends optional fixed harmonic positions. It applies positive normalized factored multihead attention, and adds a scalar readout of that edge's attended vector to the local Gram score inside its tanh. Inactive edge slots have zero state signature. The other slots retain the same energy and Gram under their own disjoint rotations, so the complete attention readout is invariant. The router and the zero conditions still use only local conflicts. Remote states may influence a recipient through its one angle, giving a cross-pair derivative rank of at most one in a single stage even with many heads. Inactive fixed slots can supply deterministic key and value contributions through projected biases and positions. Changing the number of such slots can change attention normalization.

## Rank, locality and the need to examine competitors

On a path take \(p_e=1/8\) on alternating edges and zero on the others, with \(\delta=1/32\). A high-priority edge whose endpoints have the same plateau sign wins with gate one regardless of its competitors, because their priority is lower and their compatibility is at most one. A low-priority edge wins with gate one if its endpoints share a plateau sign and the other endpoints of its competitors have the opposite plateau sign. Thus every path edge can be active, and no partition into fixed bounded disjoint groups can contain all possible direct exchanges on a connected growing path.

At \(Z_e=0\) for a winning edge with gate one, its angle is \(\pi/2\), both endpoints have the same sign, and the chart factors cancel across the pair. The two off-token Jacobian blocks are \(I_D\) and \(-I_D\). For tokens \(0,1,2\) take edge \((0,1)\) of low priority and \((1,2)\) of high priority. Sign patterns \((+,+,-)\) and \((-,+,+)\) switch the donor of token 1 between 0 and 2, with token 1 held at exactly the same state. The unused competing donor block is zero in these plateau witnesses. The smooth labels have zero derivative at the moved tokens, meeting the [regular local-key obstruction](local_routing_key_obstruction.md). A smooth label varying on an actively moved receiver would impose the corresponding rank loss.

There is a necessary dependence on competitors in this gate class. Suppose instead each gate \(g_{ij}\) depends only on \((x_i,x_j)\) and the positive gates form a matching for every input in the full Cartesian space. Fix a receiver state \(x_i=a\). If two distinct donors \(j,k\) could be selected at that same receiver state, there would exist \(b,c\) with \(g_{ij}(a,b)>0\) and \(g_{ik}(a,c)>0\). Putting both donor states in a single input activates both edges, a contradiction. Receiver-fixed, donor-dependent switching in a simultaneous matching therefore requires at least some competitor information. It need not use the rest of the sequence.

Two shortcuts fail even on a three-token path. A raw hard sign can make the higher-priority edge \((1,2)\) suppress \((0,1)\) as token 2 crosses zero, although the newly winning edge's own energy collar forces it to be identity near that wall. The original edge's nonzero movement jumps to zero. Alternatively, ranking edges by their latent pair energies is not recoverable in general. With scalar latent values \((1,0,1/2)\), the two candidate energies are \(1\) and \(1/4\). A quarter-turn of the winning first pair gives latent values \((0,-1,1/2)\) and the rival energy becomes \(5/4\), switching the route. Soft labels remove the first failure, and restricting the score to invariant labels removes the second.

## Length, distortion and activation

Routing uses \(O(N\Delta^2)\) work from the conflict products. The local diagonal-Gram actions use \(O(N\Delta D)\) work and tensor storage, in both directions. Graph adjacency data take at most \(O(N\Delta^2)\) space. Both computations are linear in length at fixed degree and feature size, and the path version uses neighboring vector operations. A selected matching need not be maximal, and its direct value paths are limited to public candidate edges. Changing the graph between layers permits other direct paths. The original [discrete chamber](discrete_chamber_matching.md) can pair distant like signs in its public order but collects a collar over a whole chamber or group. [Sorted routing](sorted_routing.md) can also create distant edges and locally suppress tied endpoints. It pays for sorting all keys and assumes the keys survive the pair action. The local competition construction replaces sorting and groupwide gating with overlapping fixed-degree candidate sets, and exchanges every Cartesian feature on its selected plateaus.

For explicit derivative bounds let \(L_c=\sup |H_{3/4,7/8}'|\), \(L_m=\sup |H_{\delta,2\delta}'|\), and \(M=\pi/2+\eta\). The soft labels have ambient derivative norm at most \(3/\tau\). The edge-by-vertex derivative of compatibility with respect to the labels has absolute row sums at most one and column sums at most \(\Delta/2\). The gate derivative with respect to the compatibilities has both absolute row and column sums bounded by \(L_c+4(\Delta-1)L_m\), by differentiating each conflict factor and using \(2(\Delta-1)\) as the maximum conflict count. Hence the entire gate vector has derivative norm at most

\[
L_g=\frac{3}{\tau}\sqrt{\Delta/2}\,[L_c+4(\Delta-1)L_m].
\]

For charts with \(m_h\le f'\le1\) on \([-\sqrt B,\sqrt B]\), a pair's held-gate derivative norm in either direction is at most \([1+2B(M\sup|\chi'|+\eta)]/m_h\). This follows from \(\|V\|\le\sqrt B\) and the pair norms \(\|DE_e\|,\|D\operatorname{diag}G_e\|\le2\sqrt B\). The product of held-gate pair maps has this same bound, since the supported pairs are disjoint. The derivative through route gates adds at most \(M\sqrt B L_g\) by the same disjoint-support norm for gain-to-output variations. For the softplus chart, \(m_h=\operatorname{sigmoid}(-\sqrt B)\) and \(\tau=\operatorname{softplus}(-\sqrt B)\). For translated asinh, \(m_h=(1+B)^{-1/2}\) and \(\tau\) can be chosen independently of \(B\).

For the optional context let \(L_\chi=\sup|\chi'|\). On a supported pair, \(\|(1,\operatorname{diag}G_e/B)\|\le\sqrt2\). The direct-sum bounds on the gradient of its energy and Gram diagonal in ambient coordinates are \(2\sqrt B/m_h\). Tapering and the previously bounded gate derivative give

\[
L_T=\sqrt2\left(L_g+\frac{2\sqrt B\,L_\chi}{m_h}\right)+\frac{2}{m_h\sqrt B}
\]

as a derivative bound on the complete fixed-slot signature array. At zero support \(Dm_e=0\) and the corresponding descriptor has zero derivative. For the effective normalized projections \(W_p,W_o\), the context readout derivative in \(T\) is at most \(L_C=\sqrt{3+4c_0^2}\|W_p\|_2\|W_o\|_2\) by the bounded-positive-kernel estimate with \(c_0=\tfrac53(4-2\sqrt3)\). The added ambient derivative norm in either direction is at most \(\eta\sqrt B\,L_C L_T\). Indeed the direct-sum mapping from angle variations to the supported outputs has norm at most \(\sqrt B\), and the post-readout tanh has slope at most one. These are length-uniform real-arithmetic bounds. Fixed attention widths add linear work and storage in the number of candidate edges. [Positive-kernel derivative proof](budgeted_fit.md#theorem-d2-an-explicit-bound-for-paired-kernel-attention)

The factor \(1/\tau\) captures real conditioning pressure. With \(\eta=0\), fix the two latent rows of the low-priority edge near zero, with a nonzero payload \(p\) in the second feature of its donor and zero in that feature of the receiver. Move the competitor's first feature from \(\tau/2\) to \(\tau\) with positive sign. At the first state the original low-priority edge wins and sends the payload \(p\). At the second it is suppressed. The two inputs differ by \(\tau/2\), so any global Lipschitz bound is at least \(2|p|/\tau\) for this choice. In the softplus chart this grows exponentially in \(\sqrt B\). The translated chart removes the imposed link between the wall width and support radius, at a cost in ambient chart-center placement.

There is also a concrete activation guarantee. Sample jointly independent equiprobable signs \(\sigma_i\) and \(Z_i\sim N(0,I_D)\), then generate ambient rows from the formula \(x_i=(\sigma_i f(Z_{i1}),Z_{i,2:D})\), using any measurable extension of \(f\) beyond its chart domain. On a high-priority edge whose sampled latent energy is at most \(A\), the two chart signs are realized, independently of other tokens. Each high-priority edge therefore has probability at least

\[
\tfrac12\Pr(\chi^2_{2D}\le A)
\]

of gate one and energy at most \(A\). These sufficient events are independent over disjoint high-priority edges. Their expected fraction stays positive at growing length, and the probability that none occurs decreases exponentially. For the translated-chart sampler, raw ambient distributions depend on the chosen chart centers. This is a fixed latent-law statement and supplies no positive activity guarantee for arbitrary ambient distributions.

## Quarter-turn exchange at an arbitrary distortion budget

Take the translated affine chart, the constant base angle \(M=\pi/2\), and the slower collar

\[
\chi(E)=1-H_{\log A,\log B}(\log E)\quad(E>0),\qquad \chi(0)=1.
\]

Then \(\sup_{E>0} E|\chi'(E)|\le 3/[2\log(B/A)]\). In the chart differential \(R(I+S)\), the frozen ambient chart derivative is an isometry and \(S=VD\theta\) is square-zero. The derivative through energy has norm bounded by \(2M\sup E|\chi'(E)|\), using local pair norms on each block. The derivative through all route gates contributes at most \(M\sqrt B L_g\) as above. Thus

\[
\|S\|\le \frac\pi2\left[\frac{3}{\log(B/A)}+\sqrt B L_g\right],\qquad
\|DF\|,\|DF^{-1}\|\le\exp\left(\operatorname{arsinh}\frac{\|S\|_{\rm bound}}2\right).
\]

The last line uses the exact singular-value formula for a square-zero shear after an isometry. For any prescribed \(b>0\), choose \(B/A\) large enough for the first term, then choose \(\tau/\sqrt B\) large enough for the second, and put the chart centers outside the label ramp by more than \(\sqrt B\). This gives both global norm bounds \(e^b\) while retaining the two exact full-rank quarter-turn witnesses. For a volume-changing version, replace \(t\) by \(f_\varepsilon(t)-c=\operatorname{arsinh}(\varepsilon t)/\varepsilon\) with \(\varepsilon>0\). The chart norm factor is at most \(\sqrt{1+\varepsilon^2 B}\), and the same square-zero estimate applies in chart variables because the chart derivative has norm at most one. Allocate half the norm budget to this factor by taking \(\varepsilon\) sufficiently small and use half for the shear. At a nontrivial intermediate angle a pair starting with one nonzero first latent coordinate generally has nonzero logdet under this chart. This remains an existence result. Its very large radial supports and chart separation are relevant to conditioning and useful activity on actual inputs. [Shear singular-value proof](budgeted_fit.md#theorem-d1-isometric-recoverable-actions-are-exact-shears-in-the-differential)

## Prior art and CPU evidence

Local weighted matching by mutually top-ranked edges is established. Reversible cellular automata also use compositions of blockwise reversible rules on changing public partitions. This result uses a single smooth real-valued conditional matching action with output-recoverable plateau labels and an exact full Jacobian through all competition gates. This targeted comparison leaves priority open. [Hoepman, distributed weighted matching](https://arxiv.org/abs/cs/0410047) · [Margolus, physics-like models of computation](https://fab.cba.mit.edu/classes/862.19/notes/computation/Margolus-1984.pdf)

The CPU FP64 path prototype gives exact signed \(I_4\) exchange blocks for both donors and a zero difference in an unaffected active pair's outputs and Jacobian rows through an unrelated sign wall. Both composition directions and complete logdet checks passed on seven main fixtures, including an independently sampled output and an amplitude of \(10^{200}\) on an unrelated pair. Maximum full logdet discrepancy was \(1.56\times10^{-15}\). In the matched competitor fixture, softplus and translated asinh had condition numbers \(91{,}158\) and \(472\), respectively. The translated-asinh volume-change witness had logdet \(-0.07137\). The sampled fractions of high-priority edges with full activity were about 8.7% through length 1024 under the stated latent sampling procedure. The affine log-energy fixture has certified bilateral norm at most 1.2091 and sampled maximum 1.0524, with outer-to-inner energy ratio \(7.90\times10^{13}\) and label plateau \(4.46\times10^{10}\).

The opt-in two-head context produced bidirectional remote Jacobian blocks of norms \(4.54\times10^{-4}\) and \(2.16\times10^{-4}\) between tokens 1 and 6 on an eight-token path. The no-context comparison gave zero for both. Zeroing query projections with the same keys, values and readout changed the outputs by \(4.18\times10^{-7}\) in this fixture. Perturbing features by 500 at the losing unmatched vertex had exactly zero effect on all other output states. FP64 full logdet checks across the controlled and positional fractional-gate fixtures agreed within \(1.62\times10^{-15}\) in forward, inverse and independently supplied inverse audits. The positional fixture also checks gradients through inputs and parameters and recomputation over a batch. These numerical results are finite checks. No routing or density-learning experiment was run. [Global context checks](../../experiments/localized_chamber_global_context_checks.py) · [Global context raw JSON](../../experiments/results/localized_chamber_global_context_checks.json)

Run \(\texttt{python -m experiments.localized_chamber_transport_checks}\). [Prototype](../../src/candidates/localized_chamber_transport.py) · [Executable checks](../../experiments/localized_chamber_transport_checks.py) · [Raw JSON](../../experiments/results/localized_chamber_transport_checks.json)
