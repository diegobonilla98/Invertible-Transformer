# Directional recovered attention and length-uniform conditioning

## Exact ordered kernel

On the \(P\) ordered pair signatures of the circular hybrid, let each attention head use normalized queries and keys with \(\|q_i\|,\|k_j\|\le1\), values \(\|v_j\|\le R\), and fixed \(0<\alpha<1\). Head one reads all earlier pairs, and head two reads all later pairs. For either chosen donor set \(J_i\), the contextual output is

\[
C_i=\frac{\sum_{j\in J_i}(1+\alpha q_i^{\mathsf T}k_j)v_j}
{\sum_{j\in J_i}(1+\alpha q_i^{\mathsf T}k_j)}.
\]

Set empty contexts to zero. A nearest-neighbor arm restricts each head to the adjacent pair on its side. A third arm blends the full and local contexts by a fixed convex coefficient. In the full arm positive kernel weights extend over both directions when heads are taken together. For a finite blend with a positive full-context coefficient, every allowed donor has positive weight.

An exclusive prefix sum forms the earlier-head statistics \(\sum v_j\), \(\sum k_j\), \(\sum k_jv_j^{\mathsf T}\), and \(|J_i|\). Reversing the sequence gives the other head by the same construction. Contraction with the receiver query reconstructs the exact numerator and denominator. For width \(d\) and fixed head count, full work is \(O(Pd^2)\), with \(O(\log P)\) dependence depth for a parallel scan and \(O(Pd^2)\) storage for its materialized accumulators. Nearest-neighbor work and storage are \(O(Pd)\). These statements describe the algorithm and do not predict GPU crossover points. Kernel prefix factorization is established in linear attention. [Katharopoulos et al., §3.3](https://proceedings.mlr.press/v119/katharopoulos20a.html)

The same strict prefix rule can use block summaries. Partition positions into blocks of size \(b\) and compute the four statistics once per block. Scan the block statistics. Compute within-block interactions as a strict triangular masked matrix product. Each receiver's strict donor set is the disjoint union of earlier complete blocks and its earlier in-block positions, so adding the two numerators and the two denominators gives the exact same normalized context. Combining normalized block averages directly would change the map unless weighted by their kernel sums. The two sets of work are \(O(Pd^2)\) for block summaries and \(O(Pbd)\) for local products. Storage is \(O(Pd+Pd^2/b+Pb)\). Choosing \(b=\min(P,d)\) gives \(O(Pd)\) storage and \(O(Pd^2)\) work, including the case \(P<d\), where one within-block product suffices. Padded positions must contribute zero to all four statistics and appear in no within-block donor set. A two-sided version applies this factorization to the reversed later head as before.

The ordering is part of the contextual evaluation over the fully recovered signature array at both ends. The same signature yields the same prefixes in both directions. The original quotient proof therefore gives independent analytic detail inverses and the same exact determinant sum, with no causal reconstruction schedule. Both pair endpoints move for general weights. An interior recipient can receive a different earlier and later value while holding its own signature fixed. With one donor on each side, swapping the donors exchanges which value is selected. An unordered equivariant attention kernel keeps the recipient's output fixed under this exchange. This supplies a strict ordered-function witness without an absolute index embedding.

## Differential bound independent of pair count

Use the Euclidean sequence norm across receivers and features. Write \(Z_i=\sum_{j\in J_i}(1+\alpha q_i^\mathsf{T}k_j)\), \(m_i=|J_i|\), \(p_{ij}=(1+\alpha q_i^\mathsf{T}k_j)/Z_i\), and \(H\) for the corresponding unweighted directional averaging matrix. For a nonempty row, \(Z_i\ge(1-\alpha)m_i\). Differentiating normalized attention gives

\[
\delta C_i=\sum_{j\in J_i}p_{ij}\delta v_j+
\frac1{Z_i}\sum_{j\in J_i}(v_j-C_i)\alpha\bigl(\delta q_i^\mathsf{T}k_j+q_i^\mathsf{T}\delta k_j\bigr).
\]

Since \(\|C_i\|\le R\) and \(\|v_j-C_i\|\le2R\), apply the triangle inequality to each row to obtain

\[
\|\delta C_i\|\le
\frac{1+\alpha}{1-\alpha}(H\|\delta v\|)_i+
\frac{2R\alpha}{1-\alpha}\bigl(\|\delta q_i\|+(H\|\delta k\|)_i\bigr).
\]

Empty rows have zero derivative. For strict earlier-prefix averaging, \(H\) is the ordinary Cesàro averaging matrix with an initial zero row and its last row removed. The discrete Hardy inequality at \(p=2\) gives \(\|H\|_{2\to2}\le2\). The later-prefix norm is the same by reversal. A one-neighbor shift has norm at most one. A convex blend of the two contextual outputs has differential norm at most the convex blend of their bounds. In particular full-prefix normalization controls the aggregate sensitivity to a donor even though it can appear in arbitrarily many receiver rows.

Row normalization alone would allow every nonempty receiver to copy the same first donor. That row-stochastic operator has norm \(\sqrt{P-1}\). At \(P=32768\), a matrix-free FP64 power iteration estimates a gain of 1.8433 for strict uniform prefixes, while the first-donor norm is 181.0166. Smaller dense SVD evaluations independently check the prefix operator. These calculations illustrate the uniform bound. They do not measure Jacobians of fitted models at these lengths. [Numerical witness](../../experiments/results/ordered_prefix_conditioning_v1.json)

The signature map and local query, key, value and readout maps have bounded derivatives at fixed weights and widths. The circular actuators have bounded derivatives through their controls in Cartesian coordinates. For the angular controls the factors \(r g_1(r)\) and \(r g_2(r)\) are bounded, and their complex denominators stay separated from zero. The radial actuator has bounded parameter derivative from \(r/(1+r^2/2)\) and its uniform slope margin. In the mean chart, only bounded mean magnitudes see the chart rotation or the mean-energy update. The recovered energy window and compactified detail energy have bounded derivatives, and their exterior maps are identities on the mean. Composing these maps with the differential bound above gives a length-independent bound for both \(\|DF\|_{2\to2}\) and \(\|DF^{-1}\|_{2\to2}\) of one block at fixed parameters. The inverse uses the same conditioner bound. As a result the smallest singular value is also bounded away from zero independently of pair count under these assumptions. Bounds for finite stacks multiply with depth.

The pair layout, orientation and ordering are structural choices. Depth-uniform certificates and control under growing learned weight norms remain open. The equivalent blocked kernel has measured GPU memory and latency differences that depend on shape. Complete-stack throughput remains open. [Blocked CUDA benchmark](../../experiments/results/benchmark_blocked_directional_cuda_v1.json)
