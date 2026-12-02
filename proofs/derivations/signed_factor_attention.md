# Signed factored attention with positive weights

Let \(P\) be the number of query and key slots in one head. Choose \(0\le \rho<1\) and \(\varepsilon>0\). For each query \(q_i\) and key \(k_j\), use \(a_i=q_i/\sqrt{\varepsilon^2+\|q_i\|^2}\) and \(b_j=k_j/\sqrt{\varepsilon^2+\|k_j\|^2}\). For values \(v_j\), set \(w_{ij}=1+\rho a_i^\top b_j\) and \(p_{ij}=w_{ij}/\sum_j w_{ij}\). Then \(w_{ij}\ge 1-\rho>0\), and the message is

\[
y_i=\frac{\bar v+\rho a_i^\top\overline{b v^\top}}{1+\rho a_i^\top\bar b}.
\]

Bars denote means over key slots. This is exactly kernel attention with one constant feature and a signed inner product. The formulas use only one key moment, one value moment and a small cross moment per head. The normalized kernel construction and factorization have established precedents. The sign of a component allows opposite query responses to a single key–value covariance. The constant term keeps all weights positive.

## Uniform derivative bound

Suppose \(\|v_j\|\le V\). Put \(C=(1+\rho)/(1-\rho)\), \(c=\rho/(1-\rho)\). Row stochasticity and \(p_{ij}\le C/P\) imply \(\|P_{\mathrm{weight}}\|_2\le\sqrt C\) from the maximum absolute row and column sums. For fixed values and keys, the query derivative in normalized coordinates is

\[
 D_{a_i}y_i[h]=\sum_j p_{ij}(v_j-y_i)\frac{\rho\,b_j^\top h}{w_{ij}}.
\]

Use the weighted variance bound \(\sum_j p_{ij}\|v_j-y_i\|^2\le V^2\), followed by Cauchy–Schwarz. This gives operator norm at most \(cV\) blockwise on the full query tensor. With the query fixed, the derivative through all keys has an analogous row bound \(cV(\sum_j p_{ij}\|h_j\|^2)^{1/2}\). Summing squared row bounds and using the column cap gives at most \(cV\sqrt C\) on the full key tensor. The smooth normalization has operator norm at most \(1/\varepsilon\), as seen from its tangential derivative \((\varepsilon^2+\|q\|^2)^{-1/2}\) and smaller radial derivative. Therefore the joint Frobenius operator norm on raw query, key and value variables is bounded by

\[
\sqrt{C+(cV/\varepsilon)^2(1+C)} .
\]

The estimate is independent of \(P\). It applies headwise before fixed-width projections and validity requires the stated value bound. The actual grouped-chamber production path uses bounded projections followed by tanh. Mean-query averaging followed by broadcasting has Euclidean norm one. A global bound for a complete flow still requires the tapered routing chart and an explicit depth budget. [Grouped chamber derivation](discrete_chamber_matching.md) · [Factored attention antecedent](https://proceedings.mlr.press/v119/katharopoulos20a.html)
