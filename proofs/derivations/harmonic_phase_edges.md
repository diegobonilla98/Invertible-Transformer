# Exact harmonic relative phase transport with recoverable matchings

## Layer on a fixed matching

Treat adjacent real feature coordinates in each token as complex planes. Let \(z=r u\) and \(w=s v\) be two planes in the same feature position of a matched token pair. For \(r,s>0\), \(u,v\) have unit modulus. Set \(t(r)=r^2/(1+r^2)\), \(g(r)=4t(r)(1-t(r))\). A field \(C_e\) with \(|C_e|\le1\) is computed from all normalized radii and positions. It can use query-dependent noncausal attention across every matched pair, jointly reading all complex feature planes and emitting a different output per physical plane. Choose \(\rho<1\) and \(A=\rho g(r)g(s) C_e\). Write \(U=u\overline v\) and \(D=1+\overline A U^k\). Then

\[
\Delta=-\frac2k\arg D,\qquad
(z',w')=(z e^{i\Delta/2},w e^{-i\Delta/2}).
\]

Both Cartesian endpoints move. In the corresponding angle coupling control the entire increment goes to the first endpoint and the second remains unchanged. The relative increment is the same in either case. The real part of \(D\) is positive. Its relative action is the identity-connected circle lift \(U'=U e^{i\Delta}\), with \((U')^k=M_A(U^k)\). Since \(1-\overline A (U')^k=(1-|A|^2)/D\), the inverse evaluates the same map at \(-A\) and exactly negates the increment. All the old radii and the attention controls are recomputed from the output, including controls for planes that are not locally active. The two implemented harmonic factors use the normalized complex denominator for order one and its positive-real half-angle factor at order two. Thus neither branch uses an angular unwrap, iteration or saved activations.

At fixed radii the relative angle derivative is the circle Möbius slope \(J=(1-|A|^2)/|D|^2\). The angle sum is fixed for balanced transport, and the second angle is fixed for the coupling control. Local angle coordinates therefore give the same determinant \(J\) for both. In common polar coordinates over all planes, radii are fixed and every cross-pair or cross-feature derivative of the conditioner lies in the radial-to-angular block. The independent matched actions form the other diagonal block. Cartesian polar volume factors cancel, giving the full log determinant as the sum of \(\log J\) over pairs and planes. A zero radius makes its guard zero. The same holds for the reverse map, so density evaluation remains explicit at zeros.

Near either zero radius the guarded harmonic offset is \(O(r^2)\) in that radius, and its phase derivative in Cartesian coordinates is \(O(r)\) there because \(\|D\arg z\|=1/r\) away from zero. The guarded score and its Cartesian derivative extend by zero, and each map extends by identity on those pairs. The controller reads the smooth normalized radius at zero. This proves global \(C^1\) regularity including where any subset of input planes vanishes.

## Bounds and complexity

On the regular set define \(R=\sqrt{r^2+s^2}\) for each pair and plane. The correction to the frozen orthogonal derivative is bounded by the differential of the angle increment times \(R\) in the two Cartesian endpoints, with an additional factor one half for the balanced split. At fixed \(A\), differentiation of the argument has bound \(2|A|/(1-\rho)\) with respect to the relative angle. The weighted Cartesian factor \(R g(r)g(s)\sqrt{r^{-2}+s^{-2}}\) is bounded by

\[
g(r)g(s)(r/s+s/r)\le 2\big(\sup_t t g(t)\big)\big(\sup_t g(t)/t\big).
\]

This bounds the angular derivative without a lower or upper radius cutoff. For radial derivatives the weight \(R g(r)g(s)\) is at most \(2\sup_t t g(t)\). The local derivative of the guard has \(R\|\nabla[g(r)g(s)]\|\) at most \(2[\sup_t |t g'(t)|+\sup_t t g(t)\sup_t|g'(t)|]\). Each is finite for the given rational guard. If \(L_C\) bounds the conditioner in the Euclidean norm from the full radii to all complex \(C_e\), its contribution is at most \(2\sup_t t g(t)\,L_C\) before the constant argument derivative \(2\rho/[k(1-\rho)]\). Disjoint pair operations let these constants carry over to the full operator norm. The inverse uses the same estimates with the negated field, proving global bi-Lipschitz continuity.

The factored signed kernel's margin and bounded values give a Euclidean derivative bound independent of pair count. Normalizing the projections by descriptor size and the multi-plane readout by both input width and count of physical planes gives a bound independent of the number of planes, at fixed head widths, harmonic order and readout scale. The full phase work and activation storage are linear in sequence length at fixed widths, and both directions run the same operations. A particular matching and normalized descriptor can still bottleneck phase exchange through low-dimensional summaries and finite-depth angular support. [Finite-depth likelihood proof](phase_graph_depth.md)

## A radius-recoverable topology switch

Choose two fixed butterfly labelings \(M_-\) and \(M_+\), a trainable threshold \(\tau\in(0,1)\), and a collar width \(h>0\). Compute

\[
d=\frac1N\sum_{j=1}^N t(r_j)-\tau,\qquad G(d)=\frac{d^2}{h^2+d^2}.
\]

Apply the matching selected by \(\operatorname{sign}(d)\) and multiply every phase amplitude by \(G(d)\). At a ragged length both candidates retain their common smaller number of complete pairs, leaving the other rows fixed. Selection uses only the unchanged radii. The hard choice therefore recomputes from any output, the inverse still negates its amplitudes, and the ambient determinant formula still applies. At the seam \(d=0\) the two state maps agree with identity and all first derivatives of their displacements vanish. To see the latter, each smooth branch displacement is \(O(G(d))\) on bounded neighborhoods, and its derivatives have a term \(O(G'(d))\) that tends to zero as well. This also covers derivatives with respect to the threshold. No discrete branch value is passed to the inverse.

The extra derivative term has a length-independent bound. The score derivative scales as \(\sup|t'|/\sqrt N\), while fanout to the matched planes multiplies this bound by at most \(\sqrt{N/2}\) in the one-plane switch. Each pair's physical guard budget is bounded as above and \(G'\) is bounded for \(h>0\). The batched implementation constructs two public index tables and uses one gather, one phase action and one scatter for each state. There is one selected matching per example and an exact \(C^1\) switch, with no dense attention matrix. This construction selects among a supplied graph set. The all-pair statistical diagnostic under the separate teacher can infer its graph without that set. [Dynamic learning protocol](../../research/radial_topology_learning_protocol.md)

The circle and covering actions have classical precedents, as do locally invertible domain partitions. The specific experiments here combine a globally invertible chart, one selected long matching, and output-recoverable noncausal conditioning. [Circle flows](https://proceedings.mlr.press/v119/rezende20a.html) · [Higher harmonic phase dynamics](https://arxiv.org/abs/1909.07718) · [Domain partition methods](https://arxiv.org/abs/1903.07714)
