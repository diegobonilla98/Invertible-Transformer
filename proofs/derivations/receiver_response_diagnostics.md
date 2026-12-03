# Measuring absolute secondary receiver response

The [fixed-query moment rank theorem](normalized_attention_cut_rank.md) bounds the number of local modes. A readout may still produce a negligible magnitude in all except one direction. Two diagnostics address different questions. The first checks for a spatial response from a donor signal that provably leaves the common receiver mode unchanged. The second measures the absolute strength of multiple physically realizable interventions through the whole chart.

## A common-preserving test for a single head

Fix \(n\ge2\) receiver queries \(Q\), all keys, and all values outside a donor set of size \(p\). Let \(K_D\in\mathbb R^{p\times w}\) be the donor keys. Write \(T\) for the full numerator moment, \(d=Qk>0\), \(U=\operatorname{diag}(1/d)Q\), and \(C=UT\). Use unnormalized sums for the moments, with the same quotient as means. The value intervention operator for a single value channel is

\[
 A=U K_D^\top\in\mathbb R^{n\times p}.
\]

It also gives the exact finite response \(A\,\Delta V_D\) to donor value changes with all keys fixed. Let \(u=\mathbf1/\sqrt n\), \(P=I-uu^\top\), and \(g=A^\top u\). A donor signal lies in the null space of the common receiver response precisely when it is orthogonal to \(g\). If \(g\ne0\), put \(P_g=I-gg^\top/\|g\|^2\) and define

\[
 B=P A P_g=A P_g.
\]

Strictly positive keys and queries ensure \(g\ne0\) whenever the donor set is nonempty. For \(g=0\) put \(P_g=I\) and \(B=A\). The restriction of \(u^\top\) to \(\operatorname{im}A\) has rank one when \(g\ne0\) and kernel \(A(g^\perp)\). Therefore

\[
 \operatorname{rank}A=1+\operatorname{rank}B .
\]

In particular \(B=0\) exactly when the only spatial value response is one broadcast direction. A nonuniform rank-one broadcast can have \(PA\ne0\) despite \(B=0\). For any donor values \(V_D\) and increments \(Z\), taking \(V_D'=V_D+P_g Z\) gives \(u^\top(C'-C)=0\) exactly. This uses fixed keys, known donor/receiver roles and admissible value increments within the represented value domain. It is an actual finite intervention identity.

The diagnostic needs no receiver-by-donor matrix. Form \(h=U^\top u\), \(g=K_D h\), \(\widetilde K=P_g K_D\), and \(H=(PU)^\top(PU)\). Then

\[
 \|B\|_{\mathrm F}^2
 =\operatorname{tr}(H\widetilde K^\top\widetilde K) .
\]

The nonzero squared singular values of \(B\) are the nonzero eigenvalues of \(H^{1/2}\widetilde K^\top\widetilde K H^{1/2}\). The trace costs \(O((n+p)w^2)\), and a full small spectrum adds \(O(w^3)\). Compute \(\widetilde K=K_D-g(g^\top K_D)/\|g\|^2\) directly instead of subtracting nearly equal energies near broadcast collapse. The common response energy is \(\|g\|^2\). These quantities distinguish collapse across receiver positions from the separate possibility of sending different feature channels along one shared spatial pattern.

There is an absolute certificate for the ordinary second singular value from this diagnostic. Take \(s=g/\|g\|\) and any unit \(t\in g^\perp\). The common receiver component of \(As\) is \(\|g\|u\), while \(At=Bt\) is orthogonal to \(u\). The squared area of \([As,At]\) is at least \(\|g\|^2\|Bt\|^2\). The smaller eigenvalue of its Gram matrix is at least its determinant divided by its trace. Restriction to \(\operatorname{span}(s,t)\) cannot increase the second singular value, so

\[
 \sigma_2(A)^2\ \ge\
 \frac{\|g\|^2\|Bt\|^2}{\|As\|^2+\|Bt\|^2}.
\]

Maximize the certified right side by taking a top right singular vector of \(B\) in \(g^\perp\) when it is nonzero. Its strength and the norm of \(As\) are computable from the same small factors. The existence of a contrast at \(g\ne0\) establishes independent communication and the bound says how its magnitude combines with the common mode. The value-only scope matters. Tied raw descriptor perturbations can jointly change keys and values, and the later readout can discard modes or mix them with local geometry.

## Exact key and value energy

With receiver queries fixed, a more complete pre-readout diagnostic lets the donor key and value arrays vary independently. Let \(v_j\in\mathbb R^m\) denote donor values and \(\bar v\) their mean. The derivative from one donor key entry \(K_{ju}\) to one receiver value channel \(\ell\) is \(U_{iu}(v_{j\ell}-C_{i\ell})\). The derivative from \(V_{j\ell}\) is \(A_{\cdot j}\) in that channel. For the squared Frobenius energies after row-centering each channel, this gives

\[
 E_V=m\,\operatorname{tr}(H K_D^\top K_D),\qquad
 E_K=\|P U\|_{\rm F}^2\sum_j\|v_j-\bar v\|^2+
 p\sum_{\ell=1}^{m}\|P\,\operatorname{diag}(\bar v_\ell-C_{\cdot\ell})U\|_{\rm F}^2 .
\]

The key identity follows by adding and subtracting \(\bar v_\ell\) in each key derivative. The cross terms vanish on summing over donors. This gives a nonnegative expression without cancellation. It is exact for Euclidean coordinates on the freely varying key/value arrays. It is not a rank certificate or an ambient receiver sensitivity, and it omits the learned donor signature derivative. A full differential with such independent factors can use the small moment-space Gram as well, but neither an unconstrained factor metric nor mean-centering alone suffices to establish a useful post-readout mode.

## Two physical source probes and an absolute training score

Let \(J\) be the actual cross-cut derivative in chosen input and output units. Take two orthonormal donor tangents, for example disjoint within-band Givens rotations of complete donor pairs. For a fixed input, rescale each angle so its velocity in raw coordinates has unit Frobenius norm. Each rotation preserves its donor Gram matrix and guard. Keep the receiver pairs fixed and project the measured responses with any orthogonal output projection \(\Pi\), such as retaining all output or subtracting the common component in a common coordinate chart. Let \(Z=[\Pi J t_1,\Pi J t_2]\) and \(G=Z^\top Z\). The exact absolute weaker-response score is \(\lambda_{\min}(G)\). Since the probes are orthonormal and \(\Pi\) is a contraction, \(\sqrt{\lambda_{\min}(G)}\le \sigma_2(J)\). A finite-difference estimate has this interpretation in the limit. A rigorous finite-step lower bound must subtract a bound on the matrix approximation error from the measured singular value.

A stable smooth training alternative away from the zero response is

\[
 \psi(G)=\frac{\det G}{\operatorname{tr}G},
 \qquad
 \tfrac12\lambda_{\min}(G)\le\psi(G)\le\lambda_{\min}(G).
\]

Set \(\psi(0)=0\), or include a small energy-unit regularizer in the denominator to smooth the origin. The unregularized expression is half the harmonic mean of the Gram eigenvalues. The determinant can be computed as the larger input column norm squared times the squared norm of the orthogonal residual of the other column. Both \(\lambda_{\min}\) and \(\psi\) are monotone in the positive semidefinite order. In particular orthogonally boosting a retained common response without changing the contrasts adds a positive semidefinite matrix to \(G\). Neither score prefers lowering that response to improve relative rank. For a fixed secondary singular value, raising the leading singular value can increase \(\psi\) by at most a factor of two. A determinant alone offers no such control, and stable rank can be improved by shrinking the leading direction without any increase in the smaller one. These scores are instances of the established minimum-eigenvalue and inverse-trace criteria. [Pukelsheim, Optimal Design of Experiments](https://epubs.siam.org/doi/10.1137/1.9780898719109)

For a finite intervention at a fixed receiver query \(Q\), even when keys vary, compute

\[
 C_+-C_-=
 \frac{Q(T_+-T_-)-C_-\odot Q(k_+-k_-)}{Qk_+}.
\]

The quotient is rowwise. Updated moments may be formed by recomputing only the perturbed donor contributions. Common-source changes in both key and value must be included in the numerator difference. For instance \(K_+^\top V_+-K_-^\top V_-=K_-^\top\Delta V+\Delta K^\top V_-+\Delta K^\top\Delta V\). The same pair of perturbed inputs can also be evaluated through the whole readout. Finite-step state responses require ordinary parameter gradients only, so they avoid differentiating an autodiff Jacobian through a first-order fused spline. Taking the two probe steps in both signs costs four signed output evaluations; batching and recomputing only the changed donor descriptors can reduce this cost.

For a training objective, one can penalize an absolute shortfall against a calibrated target scale. A smooth nonnegative score that vanishes at rank one has zero first derivative at an exactly collapsed second direction. Use noncollapsed initialization or a known signed contrast target when available. Parameter updates in shared networks can still reduce common response even when the abstract score is monotone. If common preservation is a requirement, give the contrast branch independent parameters and place it in a mean-zero output subspace, or monitor and enforce a separate common floor. For instance a recoverable controller \(C_i^{\mathrm{out}}=b(X)+g\,(C_i(X)-\bar C(X))\) keeps the mean \(b(X)\) fixed when \(g\) changes at fixed \(X\). This ensures equality in context space and in a common linear readout's mean. It does not impose equality of average Cartesian spline displacement across different receiver charts.

## Independent CPU checks

The [runner](../../experiments/receiver_response_checks.py) verifies the trace, centered key/value energies, finite normalized quotient formula and two-probe criterion against independently computed matrices and PyTorch autodiff. A strictly positive rank-one head has nonuniform fanout and centered value energy \(6.01\times10^{-5}\), while its common-null contrast energy is \(1.26\times10^{-34}\) in FP64. A rank-three witness gives common-null energy \(1.368\times10^{-4}\), and a finite projected donor intervention produces response of norm \(1.027\times10^{-3}\) with common drift \(2.78\times10^{-18}\). Largest dense parity discrepancies were \(1.79\times10^{-18}\) for the energy identities and \(5.90\times10^{-17}\) for the finite quotient response. A two-scale example at gains \((6,0.4)\) gives zero derivative of the absolute second score in the dominant gain, positive derivative for the inverse-trace score, and negative derivative for stable rank.

At random bounded controller weights on a two-band triangular chart, four unit-speed donor Givens probes preserve the Gram matrices within \(2.23\times10^{-16}\). Their central-difference receiver responses agree with the physical FP64 autodiff to \(3.76\times10^{-12}\). The squared weaker response of a chosen pair is \(1.237\times10^{-7}\), below the four-probe \(\sigma_2^2=2.512\times10^{-7}\). These checks concern a small untrained parameter probe. They give no evidence of improved density fit or realistic training throughput. Reproduce in the project environment with `python -m experiments.receiver_response_checks`. [Raw output](../../experiments/results/receiver_response_checks.json)
