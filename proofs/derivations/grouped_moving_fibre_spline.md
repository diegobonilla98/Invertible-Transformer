# Group-local moving fibres with global contextual attention

## Definition and direct inverse

Fix a partition \(I_1,\ldots,I_G\) of the \(N\ge1\) token indices into nonempty groups. The implementation uses contiguous groups of size up to a configured maximum, with a possibly shorter final group. With \(D\ge1\), write \(X_{I_g}=[z_g,W_g]\). For each \(l_g=\|z_g\|>0\), use the local coordinates from the [contextual moving-fibre spline](contextual_moving_fibre_spline.md), denoted \(u_g,b_{gj},r_{gj},\nu_{gj},\widehat r_{gj},\lambda_{gj}\). Define

\[
\alpha(l)=\frac{l^2}{1+l^2},\qquad
S_{gi}=(\alpha(l_g)u_{gi},\,\alpha(l_g)\widehat r_{gi1},\ldots,\alpha(l_g)\widehat r_{gi,D-1},\,\pi_i).
\]

Set the geometric entries of \(S_{gi}\) to zero when \(l_g=0\). The optional position vector \(\pi_i\) is deterministic. Feed all rows of \(S\) into the same bounded, positive, factored multi-head attention of the ungrouped construction. Its keys and values attend over all \(N\) rows. For each group separately, pool the resulting query rows over \(I_g\) using local weights \(u_{gi}^2+\widehat r_{gij}^2\) for companion \(j\). A bounded learned readout of the pooled head responses chooses the group-specific scalar spline table using the same parameters for all groups. The orbit gate \(\lambda_{gj}\), spline identity tails and local radial probe map \(f_a\) are the same as in the ungrouped construction. A group with zero probe is mapped identically.

The map is a global bijection. Every nonzero output probe \(z'_g\) returns \(u_g=z'_g/\|z'_g\|\). Invert the scalar radial law \(f_a\) in all groups to recover original lengths \(l_g\) in parallel. Each output companion retains its local residual \(r_{gj}\) and its tail invariant \(\nu_{gj}\). Therefore \(S\), all head responses, all pool weights and every spline table are recoverable from \(Y\) exactly. After this common attention computation, apply all direct scalar spline inverses in parallel. Zero probes remain zero in both directions. The original, rather than warped, length must be used when computing \(\alpha(l_g)\) and \(\lambda_{gj}\) on the inverse path.

## Exact ambient Jacobian determinant

For \(l_g>0\), with \(n_g=|I_g|\), the log-determinant contribution is

\[
(n_g-1)\log \frac{f_a(l_g)}{l_g}
+\log f_a'(l_g)+\sum_j \log g'_{gj}(b_{gj}),
\]

where \(g'_{gj}\) is calculated with its table held fixed. When \(l_g=0\) the corresponding contribution is zero. Sum over groups. The inverse uses the negative of this expression at the recovered input.

Indeed, all transformed probes depend only on the probes, and their Jacobian consists of independent radial blocks. At fixed probes, take an orthonormal local frame in each group with first axis \(u_g\), when that group has a nonzero probe. The public coordinates consisting of all residuals, plus data of zero-probe groups and each scalar coefficient in an open tail, are identity in the companion transform. All other coefficients have \(\nu_{gj}=0\) and \(\partial_b\nu_{gj}=0\), including at the support boundaries. Thus their inputs cannot alter any group table through the attention or the local gate. The full remaining diagonal block is diagonal with entries \(g'_{gj}(b_{gj})>0\). This argument orders coordinates only for the proof, and requires no processing order in either direction. Householder or other local coordinates are unnecessary for implementation.

The fixed-size tensor layout may pad the final group internally with zero rows. Those rows are excluded from the global attention and removed from the output. If the padded radius routine uses group width \(L\) rather than the true width \(n_g\), the implementation subtracts \((L-n_g)\log(f_a(l_g)/l_g)\) in the forward pass and adds the same term at recovered \(l_g\) in the inverse, since those fictitious angular directions are outside the ambient input space.

## Uniform bounds and simultaneous probe zeros

Let \(N,G\) and all group sizes vary, holding the feature count, attention size and spline domain parameters fixed. Both directions are \(C^1\) with Jacobian operator norms bounded by constants independent of all group sizes, \(G\), \(N\), input magnitude and raw parameters. Hence the combined transformation is globally bi-Lipschitz with dimension-independent constants in sequence length.

For a fixed group, the ungrouped estimates give a derivative of its undamped geometric signature bounded by \(C(\|\delta W_g\|_F+\|\delta z_g\|/l_g)\), and a signature Frobenius norm bounded by \(\sqrt D\). Since \(\alpha'(l)=2l/(1+l^2)^2\) and \(\alpha(l)/l=l/(1+l^2)\), the damped signature has bounded derivative and extends \(C^1\) with derivative zero at \(z_g=0\). Its value near that stratum is \(O(l_g^2)\) and its local derivative is \(O(l_g)\). Summing the squares of the disjoint group derivative bounds gives \(\|\delta S\|_F\le C\|\delta X\|_F\).

Let \(A\) denote all attended token rows, with all head features concatenated. The uniform-source global attention has a dimension-independent bound \(\|\delta A\|_F\le C\|\delta S\|_F\), by the moment estimates in the ungrouped proof. Split the differential of each companion correction into terms with \(A\) held fixed and terms through \(A\). Terms through \(u_g,b_{gj},r_{gj},\lambda_{gj}\) and local pooling weights are the same controlled local terms as the ungrouped proof, since all entries of \(A\) are bounded and the pooling mass is between one and two on \(l_g>0\). In particular \(\lambda_{gj}/l_g\le1/2\) cancels the local derivative singularity. Their squared norm summed over disjoint groups is bounded by \(C^2\|\delta X\|_F^2\). Terms through \(A\) enter linearly through each normalized pooling vector and then the bounded readout and spline. For group \(g\) their norm is at most \(C\|\delta A_{I_g}\|_F\), since each pooling vector is nonnegative with mass one, \(\|u_g\|=1\), and \(\lambda_{gj}\le1\). These contributions also sum in squared norm over disjoint row groups, giving the dimension-independent bound for \(DF\).

At a zero-probe group, all its own corrections have derivative zero by the local gate. The group’s effect on any other group through the global attention also vanishes to first order since its damped signature has derivative zero. The same arguments apply when several or all probes vanish, including arbitrary companion values. Radial inverse lengths are uniformly Lipschitz and comparable to output lengths, so the exact inverse satisfies the same derivative estimates with inverse splines and recovered lengths. Uniform derivative bounds and integration on straight segments give the claimed global estimates.

## A counterexample to first-power angular damping

The replacement \(\alpha(l)=l/\sqrt{1+l^2}\) bounds angular derivatives away from zero, but is generally insufficient for \(C^1\) regularity across different groups. For a two-token group with \(W_1=e_2\) and varying probe \(z=t e_1\), one has \(r_1=e_2\), \(b_1=0\), \(\nu_1=0\) for \(t\ne0\). The damped residual signature contains

\[
\frac{|t|}{\sqrt{2(1+t^2)}}e_2,
\]

which is not differentiable at \(t=0\). Another group can have an interior companion coefficient, positive gate, and nonzero spline response to this residual signature. For example, constant queries and keys and a value depending through tanh on that residual channel give a first-order response in the other group’s context at \(t=0\). One may select an interior slope or height readout with nonzero response there. This yields a cusp in an actual ambient output. Unlike in a one-group model, a foreign group’s local gate cannot cancel the source cusp. Squaring the gate cancels its first-order contribution while preserving an \(O(N)\) computation.

## Optional energy concentration for future implementation

There is a grouped source-weighted variant with the same exact inverse, determinant and dimension-independent conditioning. This variant has a proof and no grouped implementation or experiment. For each row, let \(e_i\) be the squared Euclidean norm of the geometric part of \(S_i\), and \(p_i=e_i+\sigma/N\) for a fixed \(\sigma>0\). Use attention moments \(K^T\operatorname{diag}(p)V\) and \(K^T p\). Since \(S\) is recoverable, these moments preserve the determinant and inverse argument. Let \(E=\sum_i e_i\), \(\tau=\sum_i p_i=E+\sigma\). The denominator at every query is at least \(w\tau/4\), and \(\max_i p_i\le D+\sigma\). In the derivative through shared moments,

\[
\|\delta e\|_1 \le 2\sqrt E\|\delta S\|_F,\qquad
\|p\|_2^2\le(D+\sigma)\tau
\]

give moment derivative norm at most \(C\sqrt\tau\|\delta S\|_F\). Indeed, \(\delta K,\delta V\) enter weighted sums with bounded entries and row weight vector \(p\), and terms through \(\delta p\) use the \(\ell^1\) bound. Dividing by the denominator gives a per-query bound \(C\|\delta S\|_F/\sqrt\tau\) for the shared moment derivative. The remaining term through the local query uses \(\delta Q_i\) and has a Frobenius norm bound independent of \(N\) after summing across rows, since the base moments have norm \(O(\tau)\).

In group \(g\), the derivative from any pooled context to companion \(j\)'s correction carries its gate \(\lambda_{gj}\le\alpha(l_g)\). Consequently

\[
\sum_{g,j}\lambda_{gj}^2
\le(D-1)\sum_g\alpha(l_g)^2
\le(D-1)E.
\]

The shared moment perturbation therefore contributes at most \(C\sqrt{E/\tau}\|\delta S\|_F\) to the ambient differential, cancelling the possible repetition across many output groups. This permits a small subset of energetic geometries to concentrate source weights even as \(N\) increases. Weighting keys by energy changes relative attention masses but imposes no extra inversion step. Details of the separate one-group experiment are in the [contextual proof](contextual_moving_fibre_spline.md).

## Expressivity, cost and evidence

Summarizing and broadcasting the global head moments takes \(O(HN(w^2+Dw))\) work, including projections and group pooling. Per-group spline readouts and tables take \(O(GDHwK)\) work for \(K\) bins. Bin selection takes \(O(GD\log K)\) and inversion in the selected bin is direct. Since \(G\le N\), both directions are linear in \(N\) for fixed remaining dimensions. Storage is \(O(N(D+Hw)+Hw^2+GDK)\). The implementation pads only the final group, by fewer than the number of real rows. Geometry, all spline operations and all attention heads are batched.

Unlike independent group-local flows, this transformation can respond in a group to perturbations in any other group through the shared moments. Its individual group maps preserve that group’s column span, rank, probe direction and all orthogonal residuals. Any depth with the same groups and only linear feature mixers preserves each group's column span. Different partitions or span-changing primitives can break this invariant. With positions disabled the map is equivariant under permutations that preserve the partition, including identical-size whole-group exchanges. A single uniform-source head remains subject to the source-weight upper bound \(3/(N+2)\). The energy variant can remove this restriction for selected high-energy sources, but does not establish unconstrained contextual routing.

Run `python -m experiments.grouped_moving_fibre_spline_checks`. The [saved CPU audit](../../experiments/results/grouped_moving_fibre_spline_checks.json) covers eight full FP64 Jacobian cases, including a ragged final group, singleton groups, exactly zero foreign probes, and inactive nuisance input amplitude \(10^{120}\). The largest forward determinant discrepancy was \(7.78\times10^{-16}\). In a shared-weights control, one first-to-last group block of the Jacobian had norm \(0.00403\) and disappeared exactly when the attention readout was zeroed. The corresponding change relative to a mean-query control was \(5.12\times10^{-7}\). Foreign probe derivative norms decreased from \(0.0200\) at length \(10^{-1}\) to \(2.04\times10^{-8}\) at \(10^{-7}\) and were zero at the exact origin. The test also reproduces a finite-precision limitation: a fixed-size displacement on companion entries above \(2^{200}\) can round away completely, causing a \(0.758\) inverse log-determinant closure gap even while the representable ambient output equals the input. This is a conventional proof with finite experimental checks and no proof-assistant certification.

A separate two-start, twenty-step joint input and parameter search increased conditions from 2.06 to 40,732 and from 3.81 to 11,017. The first solution had \(\sigma_{\min}=8.64\times10^{-4}\), \(\sigma_{\max}=35.21\), and input norm 4.90. It meets the real-inversion theorem and still reconstructs in FP64 to relative error \(9.88\times10^{-14}\), while showing that the uniform derivative bound alone gives little protection against large condition numbers. In a parameter replay at these same points, zeroing only the attention readout left condition numbers 6,137 and 1,673. Scaling both the raw table logits and the effective readout matrix to one eighth lowered the numbers to 7.48 and 7.45. This latter change also lowers the magnitude of the implemented transformation. The [bounded-slope quadratic follow-up](grouped_quadratic_fibre.md) controls this scalar source of ill-conditioning directly.

On the finite batched precision audit, FP32 relative round-trip errors reached \(1.53\times10^{-7}\) and absolute log-determinant closure errors reached \(4.06\times10^{-6}\). The corresponding largest BF16 errors were \(0.00264\) and \(0.273\). Reduced-precision reconstruction alone can therefore understate the error in reported likelihood.
