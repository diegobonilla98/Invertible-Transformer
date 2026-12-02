# Identifying an off-axis chamber direction from Gram invariants

Let \(k\) be the fixed unit sign projection and \(P=I-kk^\top\). A grouped chamber layer rotates two rows by a common angle in chart coordinates and changes the physical first coordinate through a sign chart. In \(k^\perp\) the chart is orthogonal and its reconstruction is linear. Therefore

\[
P(Y^\top Y-X^\top X)P=0
\]

for every paired example \(X,Y\), even when the matching, angle and group collar depend on the input. This also holds for a stack using the very same projection and orthogonal pair action on \(k^\perp\). A stack with different projections need not satisfy this identity.

## Paired observations

For \(M=Y^\top Y-X^\top X\), symmetry and the identity above give \(M=\alpha kk^\top+kb^\top+bk^\top\) with \(b=PMk\). If \(b=0\) and \(M\ne0\), its rank-one range is the line of \(k\). If \(b\ne0\), the restriction to \(\operatorname{span}(k,b)\) has determinant \(-\|b\|^2<0\), and \(\operatorname{range} M=\operatorname{span}(k,b)\). Two such matrices with linearly independent \(b\)'s identify \(k\) up to sign by intersecting their two-dimensional ranges. This sufficient condition requires \(D\ge3\).

A numerically redundant estimator sums the orthogonal projectors onto the complements of the detected rank-two ranges and takes the smallest-eigenvalue vector. With exact data under the intersection condition this sum is positive semidefinite with kernel exactly \(\mathbb R k\). For perturbed range projectors whose sum is within \(\delta\) in operator norm, let \(g>0\) be the original smallest positive eigenvalue. The selected vector satisfies \(\sin\angle(\hat k,k)\le 2\delta/g\) when the perturbed sum has the same number of rows and \(\delta<g/2\). Indeed the perturbed smallest eigenvalue is within \(\delta\) of zero by the variational bound, so the exact sum applied to \(\hat k\) has norm at most \(2\delta\). This estimate assumes the range projectors have already been recovered stably. Nearly zero nontrivial Gram eigenvalues or nearly coincident ranges can make them sensitive.

## Unpaired observations

Now suppose the input distribution is isotropic with known coordinate variance \(\sigma^2\), and the layer in its chart is equivariant to flipping the sign of each orthogonal complement feature uniformly across tokens. The independently implemented teacher satisfies this because its sign routing reads only \(k\), and its angle and guard read squared chart coordinates. Isotropic input is invariant under those sign flips. They force the population second-moment cross terms between \(k\) and \(k^\perp\) to vanish. Taking expectations in the Gram identity gives the population second moment

\[
N^{-1}\mathbb E[Y^\top Y]=\sigma^2 I+\Delta kk^\top .
\]

If \(\Delta\ne0\), its unique most extreme eigenvalue relative to \(\sigma^2\) identifies the projective key. If the empirical second moment differs from the population by an operator error at most \(\epsilon<|\Delta|/2\), Weyl's eigenvalue bound identifies the same extreme branch. Projecting its eigenvector equation onto \(k^\perp\) yields \(\sin\angle(\hat k,k)\le \epsilon/(|\Delta|-\epsilon)\). The conclusion needs an anisotropy signal and the symmetry assumption, neither of which holds for all contextual flows. For example, a teacher preserving its full input law can have \(\Delta=0\) and a nontrivial hidden map.

On the three audited independent teacher keys, 1,536 unlabeled samples gave 89–96% directed recall at unseen length 35 with the global rule. A separate paired Gram-intersection calculation recovered each direction to FP64 precision. The actual density-training comparison used four covariance eigendirections only as a matched-budget search initialization. That version did not outperform the matched random initialization after search and training. [Teacher controls](../../research/grouped_chamber_teacher_protocol.md) · [End-to-end search](../../experiments/results/stage_e_grouped_chamber_v1/summary.json)
