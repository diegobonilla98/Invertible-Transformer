# Independent slot transport checks

The planned fixtures compare two input banks with one query and one key at each of N distinct slot centers, an all-addresses-at-one-center collision, and occupancy between those limits. Under a reverse permutation of key positions, supply query-side zero payloads and known signed donor payloads. Compare per-coordinate displacement and receive-side gain as sequence length increases, with the original whole-sequence guarded Matérn model as a separate comparator. Also record the alternating, zero-sum donor contrast when all donors share a center. Examine both inverse compositions on independent inputs, ambient Jacobians of the complete address-plus-payload mapping, input and center gradients, address-boundary cases and CPU runtime. The measured timings and spectra refer to the hardware, inputs and shapes recorded by the runner.

## What survives increasing sequence length

The slot core retained almost constant per-coordinate RMS displacement across 4–256 well-separated pairs, with a different key position for the corresponding query under the reversing permutation. To avoid a claim based on matching one sign alone, the probe also used alternating signed donor values and checked cosine alignment against reversed donor position order. Payloads were four-dimensional with norm one, unit directions along (1,1,1,1)/2, reach 3, slot spacing 12 and zero initial query payloads. The whole-sequence guarded Matérn comparator used guard radius 1, unit rotation strength and zero radial gain. This is a fixed-parameter, mechanism-level comparison.

| Fixture and payload | RMS movement at N=4 | N=32 | N=256 |
|---|---:|---:|---:|
| Separated slots, alternating donors | 0.488386 | 0.488380 | 0.488379 |
| Whole-sequence guard, same separated addresses and donors | 0.288377 | 0.121114 | 0.043965 |
| Addresses filling [−2,2], coherent donors | 0.462074 | 0.146354 | 0.020634 |
| Addresses filling [−2,2], alternating donors | 0.082828 | 0.003238 | 0.0000556 |
| All addresses at one slot, coherent donors | 0.376748 | 0.078519 | 0.010400 |
| All addresses at one slot, balanced alternating donors | 0 | 0 | 0 |

When all addresses coincide, slot memberships agree across donors. The saturator is odd, so alternating opposite donor vectors give zero aggregate in every slot. Starting with zero query values fixes the entire input exactly through the three shears. This is an exact contrast witness at fixed addresses. The output payload still carries the original donor values.

**Compact-address obstruction.** Let $p_s(a)$ be the softmax probability at center $c_s$, $W_{is}=p_s(a_i)/(1+\sum_j p_s(a_j))$ the normalized membership, and $a_i\in[-A,A]$. Both the negative-hypotenuse logit and its log normalizer have derivative bounded in absolute value by 1. Hence $|\partial_a\log p_s(a)|\le2$, and the normalizing occupancy is at least $N e^{-4A}p_s(a_i)$. Thus $W_{is}\le e^{4A}/N$ uniformly. For the centered fixed-spacing grids in the released class and all sufficiently large $N$, each point in this interval is within fixed distance of a center. The slot softmax denominator has a uniform positive lower bound, and the triangle inequality gives $W_{is}\le p_s(a_i)\le C_A e^{-|c_s|}$. Summing the smaller of the two bounds over slots gives $\sum_s W_{is}=O_{A,h}((1+\log N)/N)$ for positive fixed grid spacing $h$. Indeed, slots within $\log N$ of zero contribute at most a constant times $(1+\log N)/N$, and the two exponential tails have total order $1/N$.

Every column of the normalized key matrix has sum at most one. Nonnegativity therefore gives the same row-sum bound for the slot mixer $W_qW_k^T$. When both address banks lie in a fixed bounded interval, this applies to both directions of the cross-bank mixer. Every shear sends vectors of norm at most $R$ through it. The total displacement of each bank at each token is consequently $O_{A,h}(R(1+\log N)/N)$, even for arbitrarily large incoming payloads. The well-separated witness grows its address range proportionally to $N$. A fixed bounded input domain with fixed learned readout weights also produces bounded recoverable addresses. This establishes a length-generalization obstruction for the implemented slot **exchange path**. The complete model's pointwise stretch can still move each token substantially.

## A stability requirement for hard address retrieval

The following lower bound concerns any architecture with Euclidean inputs containing independently variable key and payload coordinates. Suppose $N>1$ distinct keys lie in a $d$-dimensional ball of radius $A>0$. A recipient may query any of them exactly, the candidate set permits arbitrary assignments of unit payloads, and an output projection of norm at most one must return the matched payload to Euclidean error at most $\epsilon<1$ on every such example. Let $\delta$ be the closest key separation. The balls of radius $\delta/2$ around the keys have disjoint interiors and lie inside radius $A+\delta/2$. Volume comparison gives $\delta\le2A/(N^{1/d}-1)$.

Assign opposite unit payloads to the closest pair, fix the query to the first address, and compare the example with one in which only those two keys trade places. The full input distance is $\sqrt2\,\delta$. The two true recipient payloads are distance two apart, so the two predicted recipient outputs must be at least $2(1-\epsilon)$ apart. Any overall Lipschitz bound therefore obeys

$$
L\ge\frac{\sqrt2(1-\epsilon)}{\delta}
  \ge\frac{(1-\epsilon)(N^{1/d}-1)}{\sqrt2 A}.
$$

A uniformly stable architecture at fixed address radius and dimension cannot perform this uniformly accurate hard retrieval for unbounded lengths. The bound also applies when invertibility is not required. The argument permits unsorted placements of the same distinct keys, holds the query fixed, and compares one recipient. Smooth routing targets, error averaged over a distribution, a promised retrieval margin, or a changing address dimension have different requirements. If an architecture normalizes keys internally, the statement concerns distances in the independently varied input coordinates, or a separately controlled embedding of those coordinates.

Hahn derives a length-dependent influence bound for a single changed input under a fixed-depth soft-attention sequence model. Kim, Papamakarios and Mnih analyze global Lipschitz properties of dot-product and distance-based self-attention. The packing argument above takes a different starting assumption, a bound on the entire model, and places the retrieval target on a continuum of interchangeable keys. None of these comparisons establishes priority. [Hahn, TACL 2020](https://aclanthology.org/2020.tacl-1.11/) · [Kim, Papamakarios and Mnih, ICML 2021](https://proceedings.mlr.press/v139/kim21i.html)

## Complete-flow and gradient audit

An independent NumPy implementation forms the dense pairwise operator and applies three saturated shears. Across forward and inverse cases, exact collisions, zero payloads, and ties at the maximum used for numerical scaling, its largest state discrepancy with production was $8.89\,10^{-16}$ in FP64. For the address-plus-payload primitive the largest full 18-dimensional Jacobian logdet error was $5.56\,10^{-16}$, and the worst center or input gradient finite-difference discrepancy was $1.64\,10^{-9}$.

For the complete six-feature flow at three tokens we measured fresh Jacobians, independently chosen state and output probes, and finite differences for all parameter groups and input coordinates. The largest ambient logdet error was $1.17\,10^{-15}$ and the largest roundtrip residual was $1.78\,10^{-15}$. Maximum gradient errors across the six fixtures were $6.55\,10^{-9}$ on inputs and $4.43\,10^{-9}$ on parameter directions. Separate probes at the stretch branch switch $x=\pm4$ and the scalar tails $x=\pm1000$ compared the reported slope with autograd. The worst discrepancy in log slope was $2.60\,10^{-16}$. These finite tests complement, and do not establish, the global analytical claims.

Eager forward CPU times at lengths 8, 32, 128 and 256 were approximately 0.37, 1.58, 4.12 and 9.92 ms with two threads. The CUDA figures were 2.55, 2.92, 1.29 and 1.98 ms on the shared RTX 4050 laptop GPU. Each measurement used batch four, eight payload features per bank, FP32 inputs, three warmups and the median of seven four-call batches. The timings depend on concurrent load and include Python dispatch. The complete table also includes the inverse and actual reconstruction errors. [Executable checks](slot_checks.py) · [Raw output and source fingerprint](slot_checks.json)
