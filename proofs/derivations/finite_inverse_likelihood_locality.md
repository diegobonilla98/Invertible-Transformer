# Finite-depth inverse locality determines which marginals likelihood can use

## Conditional comparison

Work on the \(P\)-angle torus with normalized Haar product measure \(U\). Fix the entire recovered quotient \(Q\), with a base angular law \(U\) independent of that quotient. The quotient path in the inverse is determined by the output quotient alone. At fixed \(Q\), every layer consists of disjoint matching operations on active angles, with coefficients that may be arbitrary functions of the whole quotient. We allow the matchings to depend on \(Q\). Assume each angular operation is an orientation-preserving \(C^1\) diffeomorphism and has its exact scalar or two-site Jacobian factor. Restrict attention to finitely many layers and positive smooth target densities.

Fix a fitted flow and condition on an output quotient. For the matching factor at a given inverse step, define its footprint to be the subset of output angles from which its arguments can be computed. The full conditional log-density is a sum of functions of these footprints. Indeed, the angular base log-density relative to Haar is constant, and the logdet sum follows from the chain rule. Earlier inverse steps determine the arguments of each later inverse factor. The dependence of the learned weights on the output quotient disappears when taking these conditional expectations.

**Likelihood locality theorem.** Suppose a target \(p\) has Haar marginals on every inverse-factor footprint of an admissible model \(q\). Then
\[
\mathbb E_p\log q=\mathbb E_U\log q,\qquad
D(p\Vert q)=D(p\Vert U)+D(U\Vert q).
\]
The first identity is linearity of expectation on the factor log-densities. The second follows by writing out the three integrals. Hence \(U\) is a conditional optimum for any class of such flows containing identity, regardless of contextual parameter capacity. The identity concerns score observability. It can rule out a likelihood gain even when the fitted family can create some other dependence between coordinates. The information-projection identity is standard. Here the architectural inverse footprints specify exactly which marginal constraints are sufficient. [Csiszár and Matúš](https://cs.nyu.edu/home/people/in_memoriam/roweis/csc412-2006/extras/csiszar.pdf)

The same statement holds after averaging over a shared quotient distribution. If the learned quotient distribution is also fitted, its discrepancy contributes an additional nonnegative marginal KL.

## Sharp path and disconnected-component consequences

For nearest-neighbor matchings on a path, the arguments of an edge logdet at inverse step \(j\) each depend on angles within graph distance \(j-1\) of its own endpoint. Their union has diameter at most \(2j-1\). The identity therefore holds for any depth \(D\) if every consecutive window of length \(2D\) has product-Haar marginal. This condition is sufficient and can be weakened to the actual edge footprints. If the union graph splits into components, each footprint belongs to a single component at any depth. Product Haar on every component implies the same loss floor.

As an example, let the teacher couple disjoint pairs, with the density on a pair equal to \(P_b(\theta_i-\theta_j)\), the Poisson kernel with center \(b\). The paired density has Haar singleton marginals. On any subset containing at most one endpoint from each teacher edge, the joint marginal is product Haar, since the teacher pairs are independent. If the pairs have distances greater than \(2D-1\), every footprint of a nearest-neighbor depth-\(D\) model meets this condition. The exact best loss is
\[
D(p\Vert U)=\sum_{\text{teacher edges }e}-\log(1-|b_e|^2).
\]
This follows from independence across pairs and the Poisson-kernel entropy. It counts every target edge, even when shorter separation arguments can only certify a subset of pairwise dependencies.

## A finite 32-plane switching benchmark

The target switches between two fixed long matchings using two non-overlapping smooth functions of a continuous observed quotient: \(\theta_i\) is paired with \(\theta_{i\oplus16}\) or with \(\theta_{i\oplus17}\), for \(0\le i<16\). Each matching has a separately parameterized center; the amplitude vanishes in a small range around the switching boundary. The truth is a product of 16 conditional Poisson pair laws at each quotient. Both angular endpoints move, using the existing balanced exact primitive at unit radii.

At five nearest-neighbor layers all target dependencies are outside the inverse footprints. The static multiscale control has strides \(16,16,8,4,2\), so its inverse footprints remain within even or odd positions. It can exactly represent the \(16\)-pair case. All its footprints miss cross-parity coupling in the \(17\)-pair case. Consequently its minimum loss equals the entropy contribution from the switched contexts alone. Replacing the second long edge with stride \(17\) leaves the same number of 40 scalar readout weights and matching passes. Both teacher rules are then realizable by choosing the known class's centers. Which long matching carries the dependence depends on the recovered quotient; the model inserts differentiable controls into two supplied matching templates. The test does not infer a new unknown matching.

All three fits use the exact Cartesian relative primitive and the same feature inputs, optimizer schedule and training samples. The test compares their held log-densities with independent NumPy target generation and with deterministic population floors from split Gauss–Legendre quadrature. A separate autograd pass checks that each complete inverse determinant term has zero derivative outside its predicted footprint. [Pinned experiment](../../experiments/relative_topology_switching.py) · [Results](../../experiments/results/relative_topology_switching_v1.json)

Angle-dependent global controllers, an output quotient that does not recover the preceding quotient path, or shifts that mix the physical mean and detail charts change the theorem's assumptions. The result gives no population-likelihood restriction for arbitrary invertible Transformer stacks.
