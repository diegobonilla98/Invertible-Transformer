# Missing likelihood derivatives near identity on a phase graph

## Assumptions and conclusion

Fix positive radii and a finite time-ordered schedule of disjoint phase matches. At fixed radii, each match affects just its two endpoints and has a smooth density factor there. Give every edge occurrence an independent amplitude scalar \(\epsilon_e\) and require that its state map is the identity when \(\epsilon_e=0\). Other parameters or controls may depend arbitrarily on fixed radii. Let \(q_\epsilon\) be the model's density relative to uniform phases \(U\).

Let \(P\) be a target with independent Haar marginal on every set of coordinates omitting at least one member of a set \(S\). More generally take a product of disjoint such interactions. Let \(d\) be the smallest number of edges in a connected subgraph of the schedule union spanning one of those target support sets. In particular for a target pair \(d\) is its graph distance. Then

\[
E_P\log q_\epsilon-E_U\log q_\epsilon=O(\|\epsilon\|^d)
\]

at the identity. All mixed partial derivatives of total degree below \(d\) vanish. The claim is about the population likelihood signal from the target and is stronger than vanishing of the first gradient.

## Proof

Take a Taylor monomial and let \(A\) contain its distinct edge occurrences. Its coefficient is unchanged if every occurrence outside \(A\) is first set to zero. On that coordinate subspace the inverse factors into maps of the connected components of the active edge union. From independent uniform base phases its log density is a sum of functions of those components. If the total Taylor degree is below \(d\), the graph on \(A\) has fewer than \(d\) distinct edges, so no component contains a complete target interaction. Every active component marginal under \(P\) is then the same as under \(U\). Thus the difference in expected log density vanishes identically on this subspace. This proves that the coefficient of the selected monomial is zero. Compactness of the angular torus and smooth edge maps justify interchanging derivatives and integration. Taylor's estimate gives the bound.

Weight tying and an attention controller do not invalidate this conclusion if they parameterize the same local family smoothly through zero amplitudes on the fixed radial chart. One can expand first in independent real control coordinates for each occurrence and then substitute the shared amplitudes. The order can persist in an averaged comparison over radii when the Taylor bound is integrable. The result requires fixed matching support near the expansion point. Phase-visible global controllers or radius-changing stages fall outside the hypothesis.

Since

\[
\operatorname{KL}(P\|Q_\epsilon)-\operatorname{KL}(P\|U)
=\operatorname{KL}(U\|Q_\epsilon)
 -(E_P-E_U)\log q_\epsilon ,
\]

the local objective initially sees the cost of departing from uniform phases. If the model restricted to a parametrization subspace has a positive-definite uniform Fisher matrix at identity, the first term grows at least quadratically there. For \(d>2\), the identity is a strict local minimum on that subspace. Exact ties, opposite updates and other singular parameter directions can give a degenerate Fisher matrix. The result makes no general local-minimum claim in those directions, and finite minibatch gradients need not vanish.

This concerns one neighborhood of the optimizer and is distinct from the architecture's exact suffix-scope likelihood floor. A deeper schedule can have sufficient inverse density support yet receive no first-order learning signal from a distant target at identity. [Exact finite-depth density scope](phase_graph_depth.md)

## Numerical check

An independent circle calculation uses paths of lengths two and three, a wrapped endpoint target with Haar proper marginals, and sequential sweeps of the exact symmetric relative phase maps. Tensor-product periodic quadrature measures the target-specific gain along a shared small amplitude. Reducing the amplitude recovers the predicted leading orders when their coefficients are nonzero. The check tests expected log likelihood with a different data measure, rather than approximating the score derivative by training. [Runner](../../experiments/phase_initialization_checks.py) · [Raw JSON](../../experiments/results/phase_initialization_checks.json)
