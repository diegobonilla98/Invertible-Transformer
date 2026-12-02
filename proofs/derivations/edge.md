# Matched complex phase transport

## P1. Three global Euclidean diffeomorphisms

Fix a sequence length and an even feature dimension. Identify real feature pairs with complex numbers. In each head choose a static ordered matching of these complex slots. The endpoints of an edge are \(z,w\in\mathbb C\), with radii \(r=|z|\), \(s=|w|\). Each slot is paired at most once in the layer. The matching may differ across heads. An unmatched slot is unchanged and may supply its radius to the controller.

Write \(a_r=\sqrt{1+r^2}\), \(a_s=\sqrt{1+s^2}\). The basic invariant observations are the normalized powers \(r^2/a_r^2,s^2/a_s^2\). The first two modes additionally use the normalized joint product \(zw/(a_r a_s)\). A jointly learned smooth readout \(C\) of all observations yields one complex value per edge. Assume \(|C_e|\le L<2\) everywhere. The readout may depend globally on edges and heads. Applying pair directions jointly is admissible because all observations fed to that readout are preserved by all pair maps. The optional right-radius damping replaces \(C\) with \(C/a_s\).

In the active-angle mode use \(d=\overline C z/a_r^2\) and

\[
u=\frac{1+\bar d}{1+d},\qquad (z',w')=(zu,w\bar u).
\]

Here \(zw\), \(r\) and \(s\) are conserved. With \(r>0\), the map on \(\zeta=z/r\) is the disk automorphism

\[
M_b(\zeta)=\frac{\zeta+b}{1+\bar b\zeta},\qquad b=C r/a_r^2.
\]

It obeys \(M_b^{-1}=M_{-b}\), and \(|b|\le L/2<1\). The first endpoint therefore inverts by negating \(C\), and the reverse unit rotation restores the second endpoint. At \(r=0\), \(u=1\) and the pair is fixed. For \(w=0\) there is still a valid circle update of any nonzero first endpoint.

The symmetric relative-angle mode uses instead

\[
d=C\,\frac{\bar z w}{a_r^2a_s},\qquad
\eta=\frac{1+d}{|1+d|},\qquad (z',w')=(z\eta,w\bar\eta).
\]

It also preserves \(zw,r,s\). For \(r,s>0\), put \(e^{i\delta}=z\bar w/(rs)\). Then \(e^{i\delta'}=M_b(e^{i\delta})\) for \(b=C rs/(a_r^2a_s)\). Direct reconstruction needs no choice of square root branch. In fact,

\[
d' = d\frac{1+\bar d}{1+d},\qquad
1-d'=\frac{1-|d|^2}{1+d}.
\]

Here \(d'\) is computed with \(C\) unchanged at the output, before negating \(C\). Thus the direction \((1-d')/|1-d'|\) inverts \(\eta\). At either zero endpoint, \(d=0\) gives the identity.

The radius-balanced relative-angle mode uses the same \(d\) and distributes the angular shift \(\alpha=\arg(1+d)\) as

\[
\lambda=\frac{a_s}{a_r+a_s},\qquad
(z',w')=\left(z\,e^{2i\lambda\alpha},\,w\,e^{-2i(1-\lambda)\alpha}\right).
\]

The same relative angle update \(M_b\) results. The radii are conserved and generally \(zw\) changes, so the readout in this mode depends on radii and fixed positional information. The identity for \(1-d'\) still holds, and \(\arg(1-d')=-\alpha\) because \(1+d\) and \(1-d'\) have positive real part. Since \(\lambda\) depends on the preserved radii, negating \(C\) again gives the exact inverse.

All three maps and these inverses are globally \(C^\infty\) for a smooth bounded readout, including when a radius vanishes. All Cartesian expressions have positive denominators, and in the balanced mode \(\arg(1+d)\) is smooth on the open right half-plane. The head updates are performed in parallel using the same readout in both directions. No input activation or phase is saved.

## P2. Full Cartesian determinant

The positive per-edge factor in all modes is

\[
J_e=\frac{1-|d_e|^2}{|1+d_e|^2},\qquad
\log\det DF=\sum_e\left[\log(1-|d_e|^2)-2\log|1+d_e|\right].
\]

To prove it away from coordinate zeros, write the angular variables as \((\theta_z,\theta_w)\). In the active-angle mode replace them locally by \((\sigma,\theta_z)\), where \(\sigma=\theta_z+\theta_w\). Since all controllers depend only on radii and these sums, holding them fixed makes the updated \(\theta_z\) derivative equal the circle automorphism derivative. In the symmetric relative-angle mode use \((\sigma,\delta)\) with \(\delta=\theta_z-\theta_w\). Again \(\sigma\) and all radii are invariant, and each transformed \(\delta\) is a scalar automorphism at fixed invariant data. The local change of angular coordinates has constant determinant and cancels between input and output.

For the balanced mode use \((\theta_w,\delta)\) at each edge, and order all radii first, all \(\delta\) second, and all \(\theta_w\) last. The radii are unchanged. Each relative output angle at fixed radii depends only on its own \(\delta\). Each \(\theta_w\) changes by a translation that depends on radii and its relative angle. Thus the full angular derivative is block triangular with the circle slopes and nuisance-angle ones on the diagonal. In all modes unmatched coordinates contribute identity diagonal factors. Each original polar volume contributes \(rs\), which cancels because the two radii are separately preserved. Differentiating \((\zeta+b)/(1+\bar b\zeta)\) at \(|\zeta|=1\) gives the positive angular slope \((1-|b|^2)/|1+\bar b\zeta|^2\), which is the formula displayed above in every mode. This argument includes the derivatives through the attention and matching observations. Those derivatives affect off-diagonal blocks of the full Jacobian.

The Cartesian maps and determinant expressions are continuous at the omitted radius-zero set, which has empty interior. The identity therefore holds there as well, including on all intersections of zero strata. Nonzero \(C\) can give nonunit slopes for positive radii. For example take nonzero \(d\) real and positive, for which \(J_e=(1-d)/(1+d)\). The inverse determinant uses the same formula with negated \(C\) at its input.

## P3. Conditioning and the radius-balanced split

Write \(g_z=1/a_r\), \(h_z=z/a_r^2\), \(v_z=z/a_r\) and use the same definitions for \(w\). The elementary derivative bounds are

\[
|h_z|\le\tfrac12,\quad r|h_z|\le1,\quad
\|Dh_z\|\le a_r^{-2},\quad
\|Dg_z\|\le a_r^{-2},\quad
\|Dv_z\|\le a_r^{-1}.
\]

The product or radial descriptors used by the readout are bounded and uniformly Lipschitz. Let \(L_C\) bound the operator norm of the full derivative of the readout from input coordinates, and set \(\varepsilon=1-L/2>0\). Since \(|d|\le L/2\), \(|1+d|\ge\varepsilon\) and \(|D\arg(1+d)|\le \varepsilon^{-1}|Dd|\). The scalar slope \(J_e\) is bounded between \((1-L/2)/(1+L/2)\) and its reciprocal. The following claims concern the full Jacobian, not just those scalar slopes.

For the active-angle and symmetric relative-angle modes with damping, \(d=\overline C h_z g_w\) and \(d=C\bar h_z h_w\), respectively. In either mode, multiply the differential of \(d\) by \(r+s\) and bound each of its three product-rule coefficients by \(3/2\) using the displayed bounds. For example \((r+s)g_w|h_z|\le 1+1/2\), \((r+s)g_w\|Dh_z\|\le 1/2+1\), and \((r+s)|h_z|\|Dg_w\|\le1+1/4\). The relative-mode coefficients are bounded by replacing \(g_w\) by \(h_w\) and using \(s|h_w|\le1\). Rotation phases change by either \(\pm2\arg(1+d)\) or \(\pm\arg(1+d)\). The direct derivative holding rotations fixed has norm one in the Cartesian coordinates. Across disjoint edges, the resulting full operator norm bound in each direction is

\[
\|DF^{\pm1}\|_2\ \le\ 1+\frac{3}{\varepsilon}(L_C+2L).
\]

The undamped relative mode can have unbounded distortion even with constant \(C>0\). Take \(z=e^{i\theta}\) and \(w=R>0\). At \(\theta=0\), \(d=\nu=C R/(2\sqrt{1+R^2})\) and \(\partial_\theta\arg(1+d)=-\nu/(1+\nu)\). The derivative of the second output has magnitude \(R\nu/(1+\nu)\) along this unit-speed perturbation, and tends to infinity with \(R\). A bounded angular slope does not prevent this failure.

The radius-balanced mode controls the same amplification without imposing right-radius damping on the relative-angle action. Let \(d=C\bar h_z v_w\). Then \(a_r|Dd|\le |DC|+L|Dz|+L|Dw|\). Also \(r\lambda\le a_r\) and \(s(1-\lambda)\le a_r\). Consequently the derivative of the two rotations due to their common \(\alpha\) is bounded by the coefficient \(2\sqrt2 a_r\) times \(|D\alpha|\). For the derivative of \(\lambda\) itself, write

\[
D\lambda=\frac{a_r Da_s-a_s Da_r}{(a_r+a_s)^2}.
\]

Each \(a\) has gradient norm at most one. Since \(r+s\le a_r+a_s\), \((r+s)|D\lambda|\le (|Dz|^2+|Dw|^2)^{1/2}\). Multiplication by \(2|\alpha|\le\pi\) bounds this second contribution. Under the readout derivative bound above, a full operator bound in either direction is therefore

\[
\|DF^{\pm1}\|_2\ \le\ 1+\pi+
\frac{2\sqrt2}{\varepsilon}(L_C+2L).
\]

Optional extra damping in this mode preserves bijectivity and the determinant and also preserves a uniform bound, at the cost of changing the relative-angle strength. Uniform derivative and inverse derivative bounds imply global Euclidean bi-Lipschitz continuity by integration along line segments.

In the prototype, \(L_C\) can be bounded independently of sequence length for fixed feature count, attention width and learned parameter norms. Tanh-bounded query, key and value components in \([-1,1]\) make each softmax weight at most \(e^{2\sqrt{w}}/P\), for width \(w\) and edge count \(P\). The weight matrix has row sums one and column sums at most \(e^{2\sqrt w}\). Its \(\ell_2\) operator norm is therefore at most \(e^{\sqrt w}\). Differentiating each weighted value mixture \(m_i\) gives

\[
Dm_i=\sum_j A_{ij}Dv_j
+\sum_j A_{ij}(v_j-m_i)\,
\frac{(Dq_i)^\top k_j+q_i^\top Dk_j}{\sqrt w}.
\]

Bounding the three terms by the same weight matrix on value and key increments, and a row-local operator on the query increments, controls the derivative independently of \(P\). For the linear kernel \(1+q_i^\top k_j/(2w)\in[1/2,3/2]\), its normalized weights are at most \(3/P\) and its log-kernel derivatives are uniformly bounded. The same argument applies. Pointwise linear projections, saturation of the complex readout, and fixed positional clocks add fixed factors. These bounds are not uniform in learned parameter norms or depth.

## P4. Exactly representing the controlled phase density

The [phase teacher](../../src/evaluators/phase_teacher.py) holds \(w\) fixed and applies the active-angle automorphism to \(z\) with \(C_{\mathrm{teacher}}=K w/a_s\), for a constant real \(K\in(-2,2)\). Its active relative phase \(\delta=\theta_z-\theta_w\) is therefore mapped by \(M_b\) with \(b=Krs/(a_r^2a_s)\). The symmetric and balanced relative-angle modes with \(C=K\) and no damping apply the same map to \(\delta\).

For a standard Gaussian base in the Cartesian slots, condition on the radii. The input angles are independent uniform on the two-torus. The integer change of angles \((\theta_z,\theta_w)\mapsto(\delta,\theta_w)\) has determinant one and retains uniform independent angles. All three constructions transform \(\delta\) identically. Holding the radii and \(\delta\) fixed, the second angle is unchanged by the teacher and translated by a deterministic angle by each of the two-sided maps. Its conditional output law is still uniform. Thus all three maps give exactly the same joint output law, including their common radii. This equality holds across all edges because the teacher matches disjoint complex slots, including its feature-pair rotation across endpoint features. Unmatched slots have the same identity law. It follows that the inverse exact log densities agree pointwise. One may also see this directly since each inverse retrieves the same radii, relative angles and scalar inverse determinant, and the Gaussian base log density depends only on radii. Paired samples for a fixed base input ordinarily differ.

The conditional law argument extends to any joint law of radii with independent uniform phases given those radii, including correlated radial laws. It also permits a different complex \(C_e\) at each edge, as long as all these coefficients depend only on the radii and both constructions use the same coefficients. Arbitrary base phase dependence needs a separate analysis.

The class RelativePhaseOracle matches the teacher's bipartite token alignment and roll by one complex feature slot, and has zero learned parameters. Its positive strength direction pushes the Gaussian to the teacher law. A negative strength of the same magnitude evaluates the density in the forward-normalizing convention. The balanced default satisfies the Euclidean Jacobian bound above, even though its target map moves both endpoints. This is a structure-matched oracle: its matching and dependence on the relative phase are known from the data-generating process, and its success does not establish that topology or interaction is learned from general sequences.

## P5. Context, orbits and implementation

The learned EdgeAttention keeps the matched phases coupled in the Cartesian state. The normalized joint product used in its active-angle and symmetric relative-angle modes contains phase sums. For example, with three edges, set the query constant, choose key and value to be increasing functions of the imaginary phase-sum descriptor, and read the attended value as the imaginary component of \(C\). At all input phases zero and all radii one, changing one remote source's phase changes that descriptor to first order. The corresponding change of two output phases on a separate edge has opposite signed nonzero derivatives. The shared softmax or positive kernel is genuinely query-dependent for general parameters, and all edges enter its context. The balanced radius-only mode can use global radial context while transferring phase directly between the endpoints of its matching. It has no direct phase-context influence between distinct edges in one fixed-matching layer.

In any stack of these primitives at fixed complex coordinates, every original slot radius remains invariant even when matchings change. Both modes based on inverse endpoint rotations preserve the product of all complex values in every connected component of the union of used edges. At a fixed matching the individual paired products are retained, and one edge only moves along its fixed-sum circle. Changing the matching enlarges the available directions, without breaking the component product invariants. Feature transport or layout changes that mix the actual Cartesian coordinates can break the fixed-radius obstruction.

For positive fixed radii, the balanced mode moves the angular pair along the straight direction \((\lambda,-(1-\lambda))\) modulo \(2\pi\). Under unrestricted complex \(C\) in a neighborhood of zero, every sufficiently small signed displacement in this direction is achievable at every starting phase. Indeed choose \(C\) of appropriate argument so that \(d\) is purely imaginary, and vary its magnitude. The allowable displacement interval depends only on the fixed positive radii. Finite compositions therefore give the image of the whole real line in this direction. If \(\lambda/(1-\lambda)\) is rational the orbit is a closed circle. If this ratio is irrational it is dense in the two-torus, by irrational rotation on a return to the first phase. Such radii occur off a countable union of codimension-one sets. Every continuous angular invariant common to the controlled family is constant there by continuity. This does not give exact pointwise reach beyond the one-dimensional orbit, and uses arbitrary choices of \(C\) rather than one learned shared readout.

The radius-balanced mode remains equivariant under rotating both endpoints of every used edge by the same phase, since \(\bar z w\) and its radial observations are unchanged. In a stack the common rotation can be chosen independently per connected component of the union of used edges. This equivariance is distinct from a pointwise angular invariant. With a rotationally invariant Gaussian base, the output law inherits those common-rotation symmetries.

The implementation takes batched tensors of shape \((\ldots,N,D)\) with \(D\) divisible by twice the head count. Heads use staggered token matchings. The adjacent arrangement pairs successive positions after a cyclic shift. The bipartite arrangement pairs corresponding indices from two halves. Each head may roll the second endpoint's feature planes by the configured offset. Odd lengths have one unchanged complex slot per feature plane in each head, which supplies its normalized radius to its descriptor row. At length one the entire layer is identity. Static matching itself restricts token permutation equivariance to permutations compatible with the matching, ordering and positional observations. There is no required autoregressive order and no frozen input coordinate on a generic fully matched sequence.

For \(P=\lceil N/2\rceil\), head count \(H\), width \(w\), and fixed shape parameters, the pair maps take \(O(ND)\) work and memory. The projection and readout take \(O(P D H w+P D^2)\) work and \(O(P(D+Hw))\) intermediate space. Dense softmax attention uses \(O(HP^2w)\) attention arithmetic; memory depends on the scaled-dot-product attention kernel. For the linear kernel, the numerator and denominator use shared sums with \(\sum_j k_j v_j^\top\), \(\sum_j k_j\), \(\sum_j v_j\), giving \(O(PHw^2)\) additional work without an edge-pair score matrix. The inverse repeats the same computations with the final readout sign reversed. There is no operation of comparable cost to a full Cartesian Jacobian.

The local and pooled ablations retain exactly the same learned projections, head dimensions and readout. Local replaces the attention output by \((q_i+k_i+v_i)/3\). Pool replaces it by \((q_i+k_i)/4+\overline v/2\), using one common mean of all values. Both preserve the same inverse and Jacobian identity, because the observations entering the readout are unchanged. Run-to-run differences can still involve optimization, since these four readouts have different structures.

The optional off-diagonal setting excludes each query's own value in the attention component. Softmax masks the diagonal, the linear kernel subtracts its exact diagonal term from the factored numerator and denominator, and pool uses the leave-one-out mean. With a single edge the remote component is defined to be zero. The local ablation and the local descriptor supplied directly to the learned readout are retained. The factored linear method still avoids a score matrix. This setting changes the controller only and preserves the same inverse and determinant formula.

## P6. Numerical audit and prior work

An independent PyTorch CPU FP64 audit with initial seed 20261202 used the existing explicit differentiated Jacobian, finite differences and independently drawn outputs. Cases included \(N,D,H=(2,2,1),(3,4,2),(6,4,2),(5,8,2)\), both kernels, adjacent and bipartite layouts, feature roll, all three angle modes, one zero input complex slot and multiple batch dimensions. The local and pooled controls added \(N,D,H=(4,4,2)\) cases. The maximum over both roundtrip directions, forward and inverse logdet discrepancies, and inverse Jacobian product discrepancy was \(1.43\times10^{-15}\). The maximum two-direction input or parameter directional derivative discrepancy was \(4.79\times10^{-10}\).

A deterministic pure-phase witness with six tokens, \(D=2\), three edges and width one gave derivatives \(+0.1767766953\) and \(-0.1767766953\) from source token four to the two target endpoints at tokens zero and one, for both kernels. The local derivatives were zero and the pooled derivatives were \(\pm0.08838834765\). Each mode had 27 parameters. Tokens use zero-based indexing.

For \(N=2,5,12,24\), \(D=6\), 300 samples per length, the symmetric and balanced exact oracles gave teacher log densities with maximum absolute error \(7.11\times10^{-14}\). The outputs were distinct under shared latents. A separate \(D=2\) explicit Jacobian audit at source magnitudes \(1,10,100,10^4,10^8\), holding the active radius at one, found maximum singular value \(1.625\) at magnitude \(10^8\) for the balanced oracle. The undamped symmetric oracle gave \(4.52\times10^7\). These are small numerical checks on the analytical formulas and counterexample. Training evidence and comparisons against topology-unmatched baselines are separate research outputs. [Executable checks](../../experiments/edge_checks.py) · [Raw evidence](../../experiments/results/edge_checks.json)

Circle Möbius layers and their angular determinants are established in prior normalizing flows. Bivariate toroidal distributions constructed from circular Möbius transforms are also established. A different classical construction acts by a common Möbius group element on phases of sinusoidally coupled oscillators and preserves cross ratios. The specific recovering attention modes, two-ended Euclidean lift and radius-dependent redistribution of angle are the constructions characterized here. Priority of these combinations is open. [Rezende et al., Normalizing Flows on Tori and Spheres](https://proceedings.mlr.press/v119/rezende20a.html). [Möbius Transformation-Induced Distributions Provide Better Modelling for Protein Architecture](https://www.mdpi.com/2227-7390/9/21/2749). [Marvel, Mirollo and Strogatz, Phase oscillators with global sinusoidal coupling evolve by Möbius group action](https://arxiv.org/abs/0904.1680).

## P7. Input-dependent matching with invariant radial keys

The sorted version chooses a scalar key per token and head. In head \(h\) the key is \(k_{ih}=\sum_c \kappa_{hc} r_{ihc}^2/(1+r_{ihc}^2)\), where the weights \(\kappa_{hc}\) are learned. Every key is invariant because all complex slot radii are preserved, even when the source features are rolled. Sort each head independently into increasing key order. Pair ranks \((0,1),(2,3),\ldots\), with the first endpoint active and the second the source. The odd largest rank is unmatched. To avoid a discontinuous edge switch, use the [smooth all-neighbor isolation gates](sorted_routing.md) at absolute cutoff \(\Delta=c/N\) with \(c>0\). The default is \(c=0.25\).

An edge's gate has two uses. Multiply its observed descriptor by the gate before concatenation across heads and any positional clock or attention. Multiply the final output direction by the same gate. An unmatched descriptor is excluded from the sorted conditioner. This first gating matters because applying a gate only at the output would leave the changing descriptor on a switched edge visible to all other edges.

On each region where the order is locally constant, gradients with respect to the key weights act through the gate values. The neighbour-isolation steps are flat outside their transition interval. The routing-weight gradient can therefore vanish at some inputs, including parameter points with all edges inactive. Smoothness establishes compatibility with gradient-based training and does not guarantee discovery of a target matching.

On an ordering region, both gates and keys are functions of invariant radii. All descriptors fed to the attention are therefore invariant under the chosen mode. Its inverse recomputes the original keys, order, gates and attention exactly and negates the action parameters. For smoothness, fix a state with tied keys and choose a neighborhood in which each tied cluster is isolated in rank from all originally distinct clusters and has internal gaps below \(\Delta\). All edges incident to a tied cluster have gate zero throughout this neighborhood. Each affected descriptor at those ranks is identically zero, independently of the tie-breaking and before joint attention. Each remaining labelled edge is fixed, and its gate is a smooth symmetric product of all labelled keys. Its positional clock depends only on its fixed rank. Thus all outputs and their recovered directions in the fixed original coordinates have a smooth formula throughout this neighborhood. Applying the same argument to the inverse proves a globally smooth diffeomorphism. The ordering is a calculation of the matching. It is not a causal token order. The entire construction is permutation equivariant without fixed original token positions, since labelled keys and observations relabel together and zero-gated slots make exact tie-breaking irrelevant. Positional clocks indexed by sorted rank retain this property.

The logdet formula of P2 holds on every fixed-order region because the key, gate and pre-attention masking derivatives all enter invariant-coordinate blocks. At a tie, the smooth local formula just described contains only the unchanged active edges and identity slots, so the same full determinant follows there as well. Undoing and redoing each head's permutation contributes inverse determinant factors, which cancel. Sorting adds \(O(HN\log N)\) comparison work and \(O(HN)\) auxiliary storage in both directions. The positive-kernel variant remains subquadratic.

For fixed \(N\) and fixed finite parameters, the Euclidean Jacobian bounds extend with a larger value of \(L_C\) for the readout with its gates. They are no longer uniform in \(N\): the derivative of an isolation step can be proportional to \(1/\Delta\). In fact a linear-in-\(N\) sensitivity witness exists even for the radius-balanced one-head oracle. Take \(D=2\), place the lowest two keys at a fixed interior key and a gap \(1.5c/N\) above it, and put all other keys at a common much larger key. Only the lowest pair contributes. Its edge gate is the square of the isolation step, with derivative \(2/\Delta\) in the gap at the stated point. Choose the active complex coordinate positive real and the source positive imaginary. Then \(d\) is purely imaginary, and differentiation with respect to the source radius gives an angle derivative of order \(N\) through the gate, with an order-one nonzero coefficient. The source and active radii remain in a compact interval away from zero. The radius split cannot remove this routing-induced amplification. The other slots contribute identity in a neighborhood. This obstruction is distinct from the undamped far-source counterexample in P3.

At keys \(0.2\), \(0.2+1.5(0.25/N)\), and a repeated \(0.8\) for the other slots, CPU FP64 autodiff gave derivatives of the first output's imaginary component with respect to the source radius of \(12.96,48.97,192.88,768.49,3070.90\) at \(N=16,64,256,1024,4096\), respectively. The same run's total logdet stayed between \(-0.0122\) and \(-0.0108\).

To match the independent dynamic teacher, set the first radial weight to one and all remaining weights to zero. This is the default orientation, and the known-key condition for a learned model can be frozen explicitly:

~~~python
model = EdgeAttention(
    6, heads=1, topology="sorted", route_cutoff=0.25,
    kernel="linear", relative=True, balanced=True, limit=1.9,
)
with torch.no_grad():
    model.routing_weights.zero_()
    model.routing_weights[:, 0] = 1
model.routing_weights.requires_grad_(False)
~~~

RelativePhaseOracle with sorted topology has this key as a fixed buffer. The dynamic teacher uses matching source features by default, with an optional roll. Setting the oracle's feature roll to the same value matches its topology. Conditional on the entire collection of radii, the routing, gates and matched features are determined, so the same torus law argument as P4 applies with \(C_e=K g_e\). The oracle remains a different point map, with both endpoints updated, and has exactly the same Gaussian pushforward density as its matched teacher.

The CPU FP64 full-Jacobian audit at \(N=7,D=8,H=2\) tested all three angle modes, independent inverse inputs, matched feature roll, odd length and zero radius. The maximum over roundtrip, full logdet, inverse Jacobian product and token permutation errors was \(3.60\times10^{-14}\). The largest finite-difference directional discrepancy was \(5.29\times10^{-8}\), including learned routing weights. A test moving a tie across a boundary between two different rank pairs used a key perturbation \(10^{-7}\). The coordinate second difference was \(2.94\times10^{-14}\), logdet second difference was zero at reported precision, and exact ties were permutation consistent in this test. The tests used PyTorch CPU and seed 20261202.

An independently implemented dense [dynamic teacher](../../src/evaluators/sorted_teacher.py) was checked against the routed oracle on \(D=6\) for \(N=1,2,5,12,25,64,256\), both with and without a feature roll. The batches included exact ties and a zero key at every applicable length. Orders agreed and maximum absolute gate difference was \(1.26\times10^{-12}\). Across these sizes the maximum forward logdet difference was \(5.63\times10^{-12}\), the maximum pointwise log density difference was \(5.49\times10^{-12}\), and maximum reconstruction error was \(1.63\times10^{-12}\). A pure FP32 CPU run at \(D=6\) and batch eight gave relative reconstruction errors \(4.65\times10^{-7}\), \(2.72\times10^{-5}\), and \(3.98\times10^{-4}\) at lengths 12, 256, and 4096. At length 4096 mean absolute determinant cancellation was \(2.79\times10^{-6}\) nats per coordinate. These finite-precision errors qualify the exact real-arithmetic inverse and length-scaling guarantees.
