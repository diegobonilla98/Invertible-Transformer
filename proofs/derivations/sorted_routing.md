# Smooth matching from invariant scalar keys

Let \(k_i(X)\) be one real, smooth scalar key per token. The matching sorts the keys increasingly and pairs ranks \((0,1),(2,3),\ldots\). The last token of an odd sequence is unpaired. Suppose the pair actions preserve the keys and the continuous statistics used by their conditioner. Fixed positions may enter as fixed public inputs.

For \(\delta>0\), let \(h(t)=\exp(-1/t)\) for \(t>0\), and let \(h(t)=0\) for \(t\leq 0\). Put

\[
\psi_\delta(d)=\frac{h(d/\delta-1)}{h(d/\delta-1)+h(2-d/\delta)},\qquad d\geq 0.
\]

This smooth step is zero for \(d\leq\delta\) and one for \(d\geq2\delta\). Define the endpoint isolation and edge gate by

\[
e_i(k)=\prod_{j\ne i}\psi_\delta(|k_i-k_j|),\qquad
g_{ij}(k)=e_i(k)e_j(k).
\]

Each \(e_i\) is smooth on all of key space. The composition with absolute value is constant zero in a neighborhood of zero, where absolute value is nonsmooth. The plateau transitions of \(\psi_\delta\) are flat.

## Extension across a pair switch

For a fixed pairing, apply a smooth pair action with parameter multiplied by \(g_{ij}\). The action at zero parameter is identity on the pair, for all input values. Let the conditioner be a smooth function of invariant per-token statistics and fixed inputs. It can combine every token's invariants. This formula excludes changes in other edges' input statistics caused by a discontinuous choice of partner.

Fix a key vector with one or more ties. Nearby, the order among the distinct tied clusters remains fixed. For every cluster of at least two tied tokens, choose the neighborhood small enough that its internal gaps are below \(\delta\). Every endpoint in that cluster then satisfies \(e_i=0\) throughout the neighborhood. All edges incident to a tied cluster are identity throughout that neighborhood, including edges whose second endpoint is in a singleton cluster. All edges between singleton clusters whose ranks are paired are fixed. Their gates are smooth symmetric products in the labelled keys, including the keys inside tied clusters. Thus the original-coordinate transformation equals one smooth formula throughout this neighborhood. This holds for any number of ties and for the unpaired last rank. For \(N=1\), the routing has no edges.

If the pair actions admit exact inverses recomputed from the same invariant data, inversion recomputes the sort, gates and conditioner, and applies the pair inverses in parallel. Arbitrary tie-breaking gives the same state transformation because all incident gates vanish. Original-coordinate log-determinants extend from distinct keys to ties by continuity when the fixed-pair map is a smooth diffeomorphism and has its determinant formula there. Sorting and unsorting amount locally to applying a permutation and its inverse. Any derivative through the gate or conditioner must be justified by the fixed-pair Jacobian argument.

When keys and conditioners are permutation covariant and the pair slot order is increasing key, the state transformation is permutation equivariant. Exact ties leave their incident states unchanged. A layer can use different disjoint token pairs on two inputs, and its input order conveys no causal precedence.

## Efficient evaluation

For a sorted key, \(e_i>0\) exactly when its immediate predecessor and successor gaps are both above \(\delta\), omitting an absent neighbor. This screen can be evaluated from consecutive sorted differences in linear work once the initial keys have been sorted. The eligible keys are separated by distances greater than \(\delta\).

For an eligible key \(k_i\), only keys within distance \(2\delta\) can contribute a nontrivial factor to \(e_i\). Instead of querying a potentially long interval around each eligible point, treat every key as a query and find the eligible points within its interval. There are at most four such points in an interval of length \(4\delta\), by strict separation, and the implementation checks five positions. Sort only the eligible centers logically by replacing every ineligible entry with positive infinity and sorting again. One lower-bound query locates the start of the eligible interval for each key. Evaluate the constant-size candidate list and scatter-add the log factors to the appropriate centers. An eligible center's self term is excluded by the strict transition test \(\delta<d<2\delta\). The factors outside the transition are either one or are already covered by the eligibility screen.

The resulting comparison complexity is \(O(N\log N)\) work and \(O(N)\) auxiliary storage per sequence. The pair transformations work in parallel after routing. The implementation uses fixed-size batched tensor operations after sorting, including a search and scatter-add. Its finite-precision CUDA reductions can vary with accumulation order. The mathematical identity, smoothness and inverse statements use real arithmetic.

## Why a nearest-neighbor gate is insufficient

Take \(\delta=0.1\) and labels with keys \((-1,0,0.15+t,0.15-t,0.6,0.9)\). The first pair remains the two labels with keys \((-1,0)\) near \(t=0\). A gate using just the nearest right neighbor of the second token is \(\psi_\delta(0.15-|t|)\). Its one-sided derivatives are \(+20\) and \(-20\), although the switching central pair is inactive. The symmetric product gives \(\psi_\delta(0.15+t)\psi_\delta(0.15-t)\). At the tie its value is \(1/4\), derivative is zero and second derivative is \(-800\).

Conversely, for keys \((-2,t,-t,2)\), the pairing changes from labels \(\{(0,1),(2,3)\}\) at negative \(t\) to \(\{(0,2),(1,3)\}\) at positive \(t\). Both changed edges are inactive throughout \(|t|<\delta/2\). The test verifies both behaviors, agreement of sparse gates and gradients with a dense product oracle, and round trips for one smooth pair rotation driven by recomputed invariant norms. [Executable checks](../../experiments/routing_checks.py) · [Raw evidence](../../experiments/results/routing_checks.json)

## Large-sequence tradeoff

If the keys are contained in \([0,1]\), a fixed \(\delta\) permits at most \(\lfloor 1/\delta\rfloor+1\) eligible tokens. It cannot activate a positive fraction of arbitrarily long sequences. For independent uniform keys on \([0,1]\), the exact positive-gate probability of a pair of ranks \((i,i+1)\) is

\[
\Pr(g_{i,i+1}>0)=(1-m_i\delta)_+^N,\qquad
m_i=1+\mathbf{1}_{i>0}+\mathbf{1}_{i+2<N}.
\]

The uniform order-statistic spacings lie uniformly on an \(N\)-dimensional simplex. Translating each of the \(m_i\) required spacings by \(\delta\) leaves a scaled simplex with side ratio \((1-m_i\delta)_+\), giving the formula. Thus an interior pair has limiting activation probability \(e^{-3c}\) when \(\delta=c/N\). A fixed \(\delta\) gives exponential decay in \(N\). Correlated or tied keys can behave differently.

Length-adaptive cutoff creates a second constraint. The derivative of \(\psi_\delta\) at \(d=1.5\delta\) is \(2/\delta\). A simple isolated pair has edge gate \(\psi_\delta^2\), whose derivative is also \(2/\delta\) at this gap. Holding a fixed transformation amplitude can therefore introduce large derivatives through the routed conditioner as \(N\) grows. Amplitude scaling, alternative key statistics and fixed-width routing restrictions remain ways to trade conditioning against activation.

## Independent density control

The sorted teacher uses an even feature width. Each token is split into complex coordinates. Its key is the square of its first complex magnitude divided by one plus that square. The teacher evaluates the endpoint products with a dense operator. The lower rank of each pair is active, and the higher rank supplies source phases. With active coordinate \(z\), source coordinate \(w\), edge gate \(g\), and strength \(0<\beta<2\), the active map is

\[
c=\frac{\beta g w}{\sqrt{1+|w|^2}},\qquad
z'=\frac{z+c|z|^2/(1+|z|^2)}{1+\overline c z/(1+|z|^2)}.
\]

The source coordinate remains fixed. For \(r=|z|>0\), the map on the unit phase \(z/r\) is a Möbius map with parameter \(a=cr/(1+r^2)\) and \(|a|<1\). All original radii remain fixed. The inverse recomputes the routing from those radii and replaces \(c\) by \(-c\). In the local polar chart, the full Jacobian is block triangular with the radial block first and the source-phase block before the active-phase block. Each active angular determinant is

\[
\frac{1-|a|^2}{|1+\overline a z/r|^2}.
\]

The Cartesian formulas extend smoothly to zero radii. The routing argument extends the Jacobian identity to exact key ties. The source-phase dependence of the active map gives the off-diagonal angular block.

Under an iid Gaussian base, the active and source phase pairs have uniform marginals conditional on the complete radial vector. The dynamic matchings and concentration magnitudes are known once that radial vector is given. The relative phase of a matched pair follows a wrapped Cauchy law centered on zero with concentration \(|a|\). Its conditional KL gain over independent uniform phases is \(-\log(1-|a|^2)\), by the same circle average as the fixed-pair [phase teacher](phase_teacher.md). Summed over the conditional matching, this is a conditional total-correlation floor for any stack that acts separately on phases given the unchanged radii.

A symmetric lift that applies the same relative phase map and shifts both endpoints by opposite half-angles has the same density under this Gaussian base. One endpoint's common phase is initially uniform and independent of the relative phase. Adding to it a function of the relative phase preserves that conditional uniform distribution. The frozen-source teacher and the symmetric lift therefore use different point maps with the same conditional phase law, when their relative phase maps agree.

With \(\delta=0.25/N\) and \(\beta=1.65\), the CPU audit observes positive gates on 43.70% of rank pairs at length 12 and 40.75% at length 256. At length 12 the conditional transport reduces oracle NLL from the Gaussian by 0.02229 nats per coordinate in 2,048 samples. Full FP64 Jacobian and inverse checks include an exact radius-key tie, a one-token sequence, odd and even lengths, and an adversarial pair switch. [Teacher implementation](../../src/evaluators/sorted_teacher.py) · [Executable checks](../../experiments/sorted_teacher_checks.py) · [Raw evidence](../../experiments/results/sorted_teacher_checks.json)
