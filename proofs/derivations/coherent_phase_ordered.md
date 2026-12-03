# Ordered bidirectional conditioning for the coherent phase hybrid

The [implementation](../../src/candidates/coherent_phase_ordered.py) changes only the conditioner of the [coherent phase hybrid](coherent_phase_hybrid.md). The inherited chart, trainable projections, detail actuators and determinant formula are shared. It accepts exactly two heads. Head zero reads earlier pairs and head one reads later pairs, in the pair order after any configured sequence shift.

## Directional kernel and exact scan

For each head let \(q_i,k_i\) be the existing projected query and key, normalized by \(x\mapsto x/\sqrt{.25+\|x\|^2}\), and use the original positive kernel \(K_{ij}=1+.8\,q_i^\mathsf{T}k_j\). Write \(q_i,k_i\) for the normalized vectors below. At zero-based pair \(i\), the strict earlier summary is
\[
C_i=\frac{\sum_{j<i}K_{ij}v_j}{\sum_{j<i}K_{ij}}
=\frac{V_i+.8\,q_i^\mathsf{T}M_i}{i+.8\,q_i^\mathsf{T}K_i},
\qquad
(M_i,K_i,V_i)=\sum_{j<i}(k_jv_j^\mathsf{T},k_j,v_j).
\]
The empty prefix is defined to be zero. Every nonempty denominator is at least \(.2i\). The implementation concatenates the three payloads and computes an exclusive prefix scan, prepending a zero record after scanning the truncated sequence. It never uses an inclusive sum followed by subtracting the present token. Reversing the second head before and after the same operation gives strict suffix conditioning.

In the **neighbor** mode the only donor is the immediate predecessor or successor. Its positive kernel weight cancels upon normalization. The implementation uses the directional value shift with zeros at empty boundaries and no internal wrap. Query/key projections remain in the parameter layout and receive zero gradient in this arm. The **prefix_neighbor** mode mixes the two already-normalized results, \((1-\lambda)C_i+\lambda v_{\mathrm{neighbor}}\), with \(\lambda=.5\) by default. It retains all directional donor positions for \(\lambda<1\). This differs from mixing raw kernel weights before normalization.

The dependency graph is bidirectional across the two heads. Its asymmetric masks do not force a token-by-token inverse, since the base chart recovers all donor descriptors directly from the output. Both passes evaluate the same two heads from the recovered bank. Every cross derivative through those heads lies in the same determinant-excluded chart blocks as before.

For \(P\) pairs, \(H=2\) heads and widths \(d_k,d_v\), the explicit eager scan payload and its scanned record each occupy
\[
O\big(HP(d_kd_v+d_k+d_v)\big)
\]
storage per sample. Work is linear in \(P\) at fixed head widths, but this implementation materializes the key/value outer products rather than using a constant-memory streaming state. At \(d_k=d_v=20\), a payload record contains 880 scalars across the two heads for one pair; reversal, the prefix output and autograd can add further storage. Ideal parallel prefix depth is logarithmic in \(P\). The CUDA kernel schedule and runtime are separate hardware questions. Nearest-neighbor aggregation needs only \(O(HPd_v)\) direct value storage. The scan identity itself has prior use in causal linear attention. [Katharopoulos et al.](https://proceedings.mlr.press/v119/katharopoulos20a.html)

## Length-uniform derivative bound

At fixed widths, each bounded donor derivative block of the strict prefix summary is at most \(A/i\) for \(j<i\). Value derivatives are the normalized weights, which are at most \(9/i\). A variation in one key contributes through the quotient as
\[
\partial_{k_j}C_i
=\frac{\partial_{k_j}K_{ij}}{\sum_{\ell<i}K_{i\ell}}(v_j-C_i).
\]
The numerator factors are bounded. The derivative in the own query is a sum of the analogous terms over the available keys, hence is bounded independently of \(i\). The fixed projections and input guards preserve those block bounds.

Let \(H_{ij}=1_{\{j<i\}}/i\) with zero first row. The usual unweighted column sums grow logarithmically, but weighted Schur testing with \(p_i=(i+1)^{-1/2}\) gives
\[
\sum_j H_{ij}p_j\le 2\sqrt2\,p_i,\qquad
\sum_i H_{ij}p_i\le3p_j.
\]
For the first inequality compare the sum of \(1/\sqrt{j+1}\) with its integral. For the second, bound \(p_i/i\) by \(i^{-3/2}\) and sum from \(i=j+1\) using an integral plus the first term. Thus \(\|H\|_2<3\) uniformly in length. The reversed head has the same norm, and the partial shift for nearest-neighbor messages has norm at most one. These bounds, the own-query derivative and the original local actuator bounds yield length-uniform per-layer forward and inverse conditioning under the original guard hypotheses. They do not bound accumulated distortion at arbitrary depth.

## CPU verification

Dense tests materialize the masked positive kernel and compare outputs and all query/key/value gradients across multiple lengths, head widths and leading batch axes. For FP64 the maximum output and gradient differences were \(4.45\times10^{-16}\) and \(1.34\times10^{-15}\). FP32 differences were \(2.39\times10^{-7}\) and \(4.77\times10^{-7}\). The edge intervention verified the strict earlier/later directions, exact empty boundaries, masked self-edges, and retained long-range response of the blend.

Two shifted width-20 circular spans with independent axes and detail scale \(.01\) use the same 2,176-parameter layout for all three modes. They initialize at bitwise identity and zero log determinant. FP64 tests at lengths \(1,2,5,16,17\) in both directions found state reconstruction error below \(4.45\times10^{-16}\), complete ambient log-determinant disagreement below \(1.78\times10^{-15}\), and complete independent dense log-determinant disagreement below \(4.45\times10^{-16}\). An end-to-end objective gave nonzero query/key gradients for prefix and the blend, and zero gradients in the neighbor arm as predicted. [Independent CPU audit](../../experiments/coherent_phase_ordered_checks.py) · [Archived results](../../experiments/results/coherent_phase_ordered_checks.json)
