# Live requirement matrix

Status applies to the present candidate set. **Proven** means a stated mathematical result for the named model. **Supported** means measured evidence with limited scope. **Partial** records a material qualification. **Unresolved** records an open requirement. **Incompatible** applies under the assumption named in the justification.

| # | Requirement | Status and current evidence |
|---:|---|---|
| 1 | Global bijectivity for all admissible parameters | Proven for seed, Gram-Cayley, Gram-fibre, angle and Lorentz actions and their compositions. |
| 2 | Change-of-variables regularity | Proven. Cartesian formulas cover rank and zero-radius strata. |
| 3 | Explicit inverse | Proven. One fixed-size solve for joint Cayley, signed closed forms for sphere and boost actions, scalar quadratic for feature and radial lifts. |
| 4 | Same parameters in both directions | Proven by the inverse formulas. |
| 5 | No reconstruction-only state | Proven. Statistics are recomputed from output. Hyperboloid height is a deterministic coordinate. |
| 6 | Efficient exact full logdet | Proven for all implemented candidates. Complexity includes the conditioner. |
| 7 | Strong theoretical expressivity | Proven in the fixed-size translated-seed closure. Partial for finite, shared-parameter contextual stacks. |
| 8 | Volume-preserving and changing transforms | Proven. Seed/Cayley preserve volume. The radial, feature, Lorentz and torus families can change it. |
| 9 | Conditioning and stable inverse | Partial. Bounded static balanced edges and several other primitives. Raw exponential and contextual Lorentz can have unbounded distortion. Length-adaptive sorting has a linear-in-length lower bound, and trained mean-mode torus showed condition lower bounds above 1,200 on two audited images. |
| 10 | Genuine contextual self-attention | Proven pair-dependent Q/K weights for torus. Gram-Cayley uses skew bilinear token scores. Positional fibre uses pooled weighting, Lorentz pools pair attention. |
| 11 | Global noncausal interactions | Proven receptive field; local influence depends on the admitted parameters and input. |
| 12 | No obligatory preserved conditioning partition | Proven for whole updated Cartesian token/channel groups where pairing covers all coordinates. Incompatible with any local smooth preserved coordinate for a nonstationary autonomous-flow primitive. Invariant-based constructions have local fibre splits at regular rank. |
| 13 | No autoregressive order | Proven for the implemented exact actions. |
| 14 | No mandatory iterative inversion | Proven. Bounded algebraic formulas or finite matrix solves. |
| 15 | Directly recover parameters or bypass recovery | Proven by R1 and the angular inverse derivations. |
| 16 | Joint multi-head invertibility and specialization | Proven joint invertibility. Training-only finite key selection found different routes for both heads in all three synthetic seeds, and tied keys incurred a predictable likelihood gap. Continuous gradient-only and real-data specialization remain unresolved. |
| 17 | Exchange information across tokens without irreversible averaging | Proven full-rank cross-token derivative examples for seed and mixed angular charts. Balanced edges move both endpoint phases. Reliable unrestricted routing remains open. |
| 18 | Rich contextual transformations | Supported for controlled rotations and exact relative-phase density modelling with known or recoverable synthetic routes. Broad finite-depth effectiveness remains unresolved. |
| 19 | Parallel forward and inverse | Proven within layers. Deep layers still have sequential dependency. |
| 20 | Comparable asymptotic complexity by direction | Proven. GPU timings also compare the two paths. |
| 21 | Competitive attention complexity | Partial. Theoretical advantages at fixed rank/width, with measured hardware behavior in the benchmark. |
| 22 | Linear or subquadratic sequence scaling | Proven for fixed-rank Cayley, dictionary fibre, linear torus, linear Lorentz and static linear edges. Sorted linear edges add \(O(N\log N)\) routing. Softmax paths use quadratic arithmetic. |
| 23 | Memory efficiency | Supported by GPU sweep at tested shapes. Untested at realistic training scale and model widths. |
| 24 | GPU, batching and autograd | Supported in Stage A, the GPU pilots and the latency sweep. |
| 25 | Realistic numerical depth and precision | Partial. Depth and magnitude sweeps expose trade-offs. Sorted FP32 round trip worsens with length. Elliptic repeat tests improve precision under repeated weights, leaving general deep stacks open. |
| 26 | Invertible feature mixing | Proven for the feature Cayley chart. |
| 27 | Invertible nonlinear transport | Proven for quadratic scalar, radial and angular actions. |
| 28 | Invertible residual and normalization alternatives | Partial. Analytic near-identity group actions and bounded affine features are available. Optimization benefit is unresolved. |
| 29 | Composable Transformer blocks | Supported by trained stacks with explicit layer-wise logdet sums. Their representational efficiency remains open. |
| 30 | Flexible length | Proven for the implemented layer families. Fixed-length universality has a separate scope. |
| 31 | Positions and permutation properties | Proven for position-free maps and deliberate symmetry breaking by position. For O(N)-equivariant bijections, changing token column span is incompatible. |
| 32 | Standard gradient training | Supported by finite-difference checks and GPU training. |
| 33 | Meaningful theoretical contribution | Conventional proofs and a narrow Lean formalization exist. Priority and independent review remain open. |
| 34 | Distinction from Transformer flows | Construction-level distinctions documented. The starting seed is an existing attention formula. Priority of extensions remains unresolved. |
| 35 | Credible competitive density modelling | Unresolved. The strongest direct contextual candidate reached 1.910 versus 1.851 for coupling on MNIST. The independent Fashion-MNIST confirmation also favoured coupling, at 4.119 versus 4.246. |
| 36 | General architectural primitive | Partial. The R1 identity applies across several distinct geometries. Evidence beyond synthetic sequence tasks remains unresolved. |
