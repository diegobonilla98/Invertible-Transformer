# Stability and address resolution of slot-based value routing

Let \(E_{is}=\operatorname{softmax}_s f_s(x_i)\), \(P_{is}=E_{is}/(1+\sum_jE_{js})\). Suppose every public-slot score has token-local derivative bounded in Euclidean norm by \(L\). The row and column sums of \(P\) are at most one, so \(\|P\|_2\le1\). Given state perturbations \(h_i\), write \(t_i=\|h_i\|\). The softmax differential and the column normalization give

\[
|dE_{is}|\le2LE_{is}t_i,\qquad
|dP_{is}|\le2LP_{is}\big[t_i+(P^\top t)_s\big].
\]

If each row of \(W\) has norm at most \(R\), then \(\|d(PW)_i\|\le2LR[t_i+(PP^\top t)_i]\). For similarly bounded rows of \(V\), \(\|d(P^\top V)_s\|\le4LR(P^\top t)_s\). In both directions the Frobenius derivative norm with respect to the addresses is at most \(4LR\|h\|_F\), independent of token, slot and payload counts. When values also vary, their contribution is bounded by the Frobenius norm of the value perturbation. These derivatives hold for fixed public slots; learning shared slot centers introduces further parameter derivatives.

The bounded source readout \(v\mapsto Rv/\sqrt{R^2+\|v\|^2}\) has operator-norm derivative at most one. A bank read \(4P_Q P_K^\top\,\operatorname{clip}(v)\) is bounded per recipient by \(4R\), and its address derivative is bounded by \(16LR(\|h_Q\|_F+\|h_K\|_F)\). The corresponding payload derivative norm is at most four. Each additive shear therefore has globally bounded Jacobian in both directions. Composing three gives a dimension-independent bound for their conditional stack at fixed scalar address readout Lipschitz constants. The full model's learned linear readouts enter those constants. Its bounded-time hyperbolic scalar volume update has bounded time derivative \(\partial_t H_t(x)=\tanh H_t(x)\), avoiding the earlier affine-address shear counterexample. These results concern real arithmetic and one fixed collection of weights.

The product \(U=P_QP_K^\top\) has rank at most the number of slots. With \(p\) payload features, a single bank read across every donor and recipient has frozen-address rank at most \(p\) times the slot count. \(\Omega(N)\) stable directions at fixed \(p\) require extensive slot count for one read. If every query score range is bounded by \(\Delta\), then \(\|P_Q\|_F^2\le Ne^\Delta/M\) for \(M\) slots. Since \(\|P_K\|\le1\), when \(M\asymp N\) a bounded score range gives only a bounded count of singular values above a fixed positive threshold. A bound on the derivative of each score permits an unbounded total score range through a growing address domain.

Take one query and one key at each of the slots spaced by \(h\) on the real line, in different arbitrary orders. With \(f_s(x)=-\sqrt{1+(x-c_s)^2}\), \(L=1\). The off-diagonal row mass and off-diagonal column mass of the softmax membership in matched order are both bounded by \(\varepsilon=2e/(e^h-1)\) since each denominator is at least \(e^{-1}\). If \(\varepsilon<1\), \(\|P-\Pi/2\|_2\le\eta=5\varepsilon/[2(2-\varepsilon)]\), where \(\Pi\) is the corresponding permutation matrix. Indeed \(\|E-\Pi\|_2\le2\varepsilon\), and each regularized degree lies in \([2-\varepsilon,2+\varepsilon]\). Consequently \(\|4U-\Pi_Q\Pi_K^\top\|\le4\eta+4\eta^2\). Row-wise near-one-hotness alone does not give this uniform result: excess off-diagonal mass from many rows can accumulate on the same column.

Writing \(J=4U\), the three-shear first derivative at zero has diagonal blocks \(I-JJ^\top,\ I-J^\top J\), upper right \(2J-JJ^\top J\), and lower left \(-J^\top\). It approaches the quarter-turn exchanging uniquely addressed payloads as the above error vanishes. At finite amplitude, closeness to that linear action also needs the intermediate source values of all three shears to stay in the approximately linear part of the clip. This construction supports extensive displacements through separate bounded per-token changes at fixed tolerance on sufficiently small payloads. Its witness uses supplied addresses spanning an interval of order \(Nh\).

## A failure without coincident addresses

If all tokens are halfway between public slots on an infinite equally spaced line, the membership stencil is symmetric about a half-integer. Terms paired by that reflection exactly cancel on an alternating \(+1,-1\) value signal. Translation symmetry equalizes the column normalization. Thus the slot read annihilates this payload direction, even for arbitrarily large slot spacing and with one distinct token location per intended role. A finite array leaks signal at its boundaries. The built-in center convention also shifts all slot centers by a half step when the sequence length changes parity. An evaluation that regenerates perfectly aligned query and key locations for each length omits this case.

Using the implemented weights at spacing 8, 256 tokens and identical query/key positions, the smallest singular value of \(4PP^\top\) fell from 0.993169 on slots to \(9.44\,10^{-6}\) at a common half-slot offset. The full three-shear receiver RMS response to a unit alternating payload at zero amplitude was 1.00667 versus 0.05015, with largest response in the middle half below \(3.75\,10^{-16}\) in the offset case. At 16 tokens the corresponding off-grid RMS gain was 0.20060. Relative positions and every intended query/key pairing were identical between the aligned and offset fixtures. The failure measures dependence on the public lattice. It is separate from sharing an address or from a large payload saturating the clip. [Independent spectra and gains](slot_alignment.json) · [Executable](slot_alignment.py)

## Oversampling preserves all payload modes for separated, translated roles

Put distinct roles at \(x_i=2gi+t\) on a line and place public slots at spacing \(g\), covering both slots bracketing each role. Queries and keys have the same location for corresponding roles, in independently permuted row orders. The common translation \(t\) may take any real offset modulo the coarse spacing \(2g\). Each role owns the two public slots bracketing it; consecutive roles own disjoint pairs. At exact coincidence choose the interval starting at the coincident slot. Let \(E^0\) keep only membership on the two owned slots and renormalize each row to sum to one.

Let \(d_*\le g/2\) be the distance to the nearest center. On either side of the bracket the successive excluded centers are at distances at least \(d_*+kg\), \(k=1,2,\ldots\). The normalizer includes a term at least \(e^{-1-d_*}\). Thus the off-pair row mass is at most \(\varepsilon=2e/(e^g-1)\). For a fixed column, the offsets of all roles are a subset of integer translates by \(g\), with the same \(d_*\). The same geometric series bounds the sum over roles that do not own that slot. Renormalizing adds at most \(\varepsilon\) mass per row, and since owned pairs are disjoint, at most \(\varepsilon\) per column. Hence \(\|E-E^0\|_{1,\mathrm{op}},\|E-E^0\|_{\infty,\mathrm{op}}\le2\varepsilon\), giving \(\|E-E^0\|_2\le2\varepsilon\). Regularized column degrees differ by at most \(2\varepsilon\) and are at least one, so \(\|P-P^0\|_2\le4\varepsilon\), using \(\|E^0\|_2\le1\). With both normalized maps contractive, the two effective route matrices differ by at most \(32\varepsilon\) in operator norm.

For ideal disjoint pairs with masses \(x,1-x\), the effective self-read is diagonal. Its element is

\[
4\left[\left(\frac{x}{1+x}\right)^2+
        \left(\frac{1-x}{2-x}\right)^2\right]
=4\left[\frac29+\frac{(1-4u)^2}{9(2+u)^2}\right],
\qquad u=x(1-x).
\]

It lies in \([8/9,1]\). This gives a continuum guarantee
\(\sigma_{\min}(4P_QP_K^\top)\ge8/9-32\varepsilon\)
for every common offset and sequence length. At \(g=8\) this lower bound is 0.830509. Each intended pairing can move through an ambiguous boundary between neighboring slots while retaining two slots unshared with its neighboring role. The bound is conservative and becomes vacuous for smaller \(g\).

The postulated repair was tested over 65 equally spaced translations of the coarse grid per arm and size. Three coarse padding slots at each end gave both arms identical physical address range. The second arm inserted one extra public slot between each adjacent pair. The table gives the worst minimum singular value of the effective read over all sampled offsets, plus the observed range of full three-shear alternating-mode RMS gain at zero payload. [Prespecified comparison](oversampling_protocol.md) · [All offsets and parity fixtures](slot_oversampling.json) · [Runner](slot_oversampling.py)

| Roles | Role separation | Slots per interval | Worst minimum singular value | Three-shear alternating RMS range |
|---:|---:|---:|---:|---:|
| 64 | 8 | 1 | 0.000598 | 0.1167–1.0877 |
| 64 | 8 | 2 | 0.814843 | 1.0657–1.0886 |
| 128 | 8 | 1 | 0.000150 | 0.0825–1.0879 |
| 128 | 8 | 2 | 0.814810 | 1.0657–1.0886 |
| 64 | 16 | 1 | 0.000600 | 0.1168–1.0882 |
| 64 | 16 | 2 | 0.887596 | 1.0017–1.0759 |
| 128 | 16 | 1 | 0.000150 | 0.0826–1.0884 |
| 128 | 16 | 2 | 0.887596 | 1.0017–1.0759 |

With role addresses fixed to integer multiples of 16, increasing length from 127 to 128 retained the shared physical addresses and added one role. The single grid's minimum singular value fell from 0.999998 to 0.000150. With the additional midpoint slots it stayed at 0.998286 at both lengths. Doubling slot count raises the cost of the current dense implementation. Exact address collisions, arbitrary crowding, query/key mismatches, learning the role geometry, finite-amplitude clipping, and downstream likelihood remain outside this repair. The results used new files and leave the initial single-lattice counterexample intact.
