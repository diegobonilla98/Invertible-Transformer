# Exact differential rank of normalized attention moments

The [banded pair chart](banded_pair_polar_transport.md) bounds one remote pair's derivative through the width and active receiver coordinates. Across a cut containing multiple complete donor and receiver pairs, all indirect derivatives for one factored head pass through its shared moments. The normalized quotient can remove more directions than the count of stored moments suggests.

## Receiver restricted moment map

Let \(Q\in\mathbb R^{n\times w}\) contain the fixed receiver queries, \(E=\mathrm{im}(Q)\subseteq\mathbb R^n\), and \(r=\dim E\). The moment matrix \(T\in\mathbb R^{w\times m}\) and key moment \(k\in\mathbb R^w\) include the fixed receiver contribution and the movable donor contribution. On the open set with \(d=Qk>0\) entrywise, the head output is

\[
C_{i\ell}=\frac{(QT)_{i\ell}}{d_i}.
\]

Factors such as dividing each moment by sequence length leave this same quotient. Write the projected moment variables \(u_\ell=QT_{\cdot\ell}\in E\) and \(d\in E\). The differential from the projected variables satisfies

\[
\dot C_{\cdot\ell}=\mathrm{diag}(1/d)\big(\dot u_\ell-C_{\cdot\ell}\odot\dot d\big).
\]

Its kernel is isomorphic via \(\dot d\) to the subspace

\[
\mathcal K_C=\{z\in E:\ \mathrm{diag}(C_{\cdot\ell})z\in E,\quad 1\le\ell\le m\}.
\]

Indeed zero output derivatives require exactly \(\dot u_\ell=C_{\cdot\ell}\odot\dot d\), with each \(\dot u_\ell\) in \(E\). The ambient-to-projected moment map is surjective, so the exact rank of the differential with respect to the original moments is

\[
\operatorname{rank}D_{T,k}C=r(m+1)-\dim\mathcal K_C
\le \min\{nm,r(m+1)-1\}.
\]

The denominator \(d\in\mathcal K_C\) is nonzero, making the subtraction unavoidable. It corresponds to a common rescaling of the numerator and denominator moments. Positive denominators force \(r\ge1\). If the query rows are all proportional, then \(r=1\) and the exact rank is \(m\). If all contexts \(C_{i\ell}\) are constant in \(i\), then \(\mathcal K_C=E\) and the rank is \(rm\). If \(r=n\), the rank is \(nm\) for any admissible moments. These rank statements concern local sensitivity and make no lower bound on singular values.

The same kernel describes the global fibre at fixed \(Q\) and \(C\). Every projected preimage has \(d\in\mathcal K_C\) with all entries positive, and then \(u_\ell=d\odot C_{\cdot\ell}\) is uniquely prescribed. Conversely these formulas give a projected preimage for every positive \(d\in\mathcal K_C\). When nullity is one, fixing \(\sum_i d_i=1\) makes the projected moments uniquely recoverable from the contexts, by a linear system. The unprojected moments still have unconstrained components in \(\ker Q\). This result assumes the head's context is observed and does not imply its surrounding transport reveals that context explicitly.

## Sharp instances and the banded cut

Choose \(r\le w\) independent strictly positive receiver queries in the open permitted range, such as a common all-ones vector plus a small distinct coordinate bump. Add one query equal to their mean. Choose positive \(k\) and solve the linear equations on the independent rows so their normalized outputs are \(v_1,\ldots,v_r\in\mathbb R^m\). The mean query's output is their strictly positive weighted barycenter using the corresponding denominators. In the kernel, the perturbation on each independent row is a multiple of that row's denominator, say \(\dot d_i=\lambda_i d_i\). The barycenter row requires

\[
\sum_{i=1}^{r}d_i\lambda_i(v_i-\bar v)=0,\qquad
\bar v=\frac{\sum_i d_i v_i}{\sum_i d_i}.
\]

If the \(v_i\) are affinely independent, this implies all \(\lambda_i\) coincide. More generally, choose outputs on a scaled moment curve in \(\mathbb R^m\) so every subset of at most \(m+1\) is affinely independent. Reserve basis row 1. Use each additional receiver row for the arithmetic mean of row 1 and at most \(m\) previously unused basis rows, until all basis rows are covered or the receiver rows run out. The same barycenter argument equates each included scale to \(\lambda_1\). These constraints are independent, with exactly \(\min(r-1,m(n-r))\) enforced equalities. The kernel dimension is \(r-\min(r-1,m(n-r))\), giving

\[
\operatorname{rank}D_{T,k}C=\min\{nm,r(m+1)-1\}
\]

for every feasible \(m\ge1\) and \(1\le r\le\min(n,w)\). Additional duplicate rows are harmless. The witness uses strictly positive bounded factor inputs directly. For a fixed collection of receiver queries a smaller moment rank can persist.

To realize a freely varying donor moment tangent in the factored kernel, take at least \(w\) donor keys spanning the key space, with keys strictly inside the positive box. Perturb one donor key to realize an arbitrary key-moment differential. With this fixed differential, solve through the donor key transpose for a value differential that realizes any required numerator-moment differential. At the reference point, any sufficiently small prescribed numerator and receiver contexts can be realized by sufficiently small donor values when the fixed source value contribution is zero or sufficiently small. The linked tests use independent key and value arrays. A shared learned descriptor or a low-rank donor chart can further restrict those moment directions.

The donor moment factor has its own exact rank bound. Use coordinates in \(E\) and collect projected donor keys in \(K_D\in\mathbb R^{P\times r}\) and donor values in \(V_D\in\mathbb R^{P\times m}\). The projected moments have variable part \(K_D^\top[V_D,\mathbf1]\). Put \(a=\operatorname{rank}K_D\) and \(h=\operatorname{rank}[V_D,\mathbf1]\). Independent key variations span matrices with rows in the \(h\)-dimensional row space of \([V_D,\mathbf1]\), a space of dimension \(rh\). Independent value variations have columns in \(\operatorname{im}K_D^\top\), with final column zero, a space of dimension \(am\). Their intersection requires both conditions and has dimension \(a(h-1)\) since that row space has a nonzero final-coordinate functional. The exact differential rank before normalization is \(rh+a(m+1-h)\). This yields an additional rank cap for few donors or a degenerate donor roster. Joining fixed sources shifts the moment reference and preserves this derivative calculation.

In the banded pair transport, partition the matching into complete donor and receiver pairs. Keep all raw receiver pairs fixed. Let \(s_j\) be the signature differential rank at donor pair \(j\), \(a_i\) the number of active chart coordinates at receiver pair \(i\), and \(r_h\) the query rank restricted to receiver rows at each head \(h\) with value width \(m_h\). The Cartesian cross-cut Jacobian satisfies

\[
\operatorname{rank}D_{\rm donors}F_{\rm receivers}
\le \min\left\{\sum_j s_j,\ \sum_i a_i,\
\sum_h \big[r_h(m_h+1)-\dim\mathcal K_{C_h}\big]\right\}.
\]

All receiver frames, chart parameters and local queries before the table readout are fixed. Every donor-to-receiver derivative therefore factors through the shared moments and their normalized receiver responses. The receiver can move only through active Gram coordinates, giving the other bound. The same calculation applies to the direct inverse with its own local input geometry. Global query pooling introduces another path in the differential. In the repeated-mean-query variant all receiver contexts coincide, giving the simpler bound \(m_h\) per head directly. A cut through part of a raw pair can also involve a changing intrinsic receiver frame. A depth stack can send information through re-pairing before this cut, so its rank requires a graph argument for actual paths.

The rank test uses exact rational independent and mixed query rows, including constant and repeated cases, and differentiates the freely varying factored key/value arrays with PyTorch. It distinguishes a short moment transcript from an effective low-rank Jacobian. [Executable checks](../../experiments/normalized_attention_cut_rank.py) · [Raw output](../../experiments/results/normalized_attention_cut_rank.json)

The shared two moments already appear in the associative attention formulation. Homogeneous linear reconstruction via a common denominator also appears in simultaneous rational reconstruction and projective calibration. The scope here is the exact differential and global projected fibre for arbitrary receiver query subspaces, with its cut consequence for a recoverable banded transform. [Associative attention](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [Simultaneous rational reconstruction](https://arxiv.org/abs/2002.08748)
