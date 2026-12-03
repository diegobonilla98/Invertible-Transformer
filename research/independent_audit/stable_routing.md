# Stability, address separation and extensive signed retrieval

## A necessary address margin

Consider any complete \(L\)-Lipschitz map in the Euclidean norm. Measure one recipient's output payload using the coordinate projection, which is 1-Lipschitz. Suppose the task allows every labeling of \(N\) donor addresses in a radius-\(A\) ball of \(\mathbb R^h\), a recipient may query either of any two donor addresses exactly, and donor payloads can be \(+v,-v\). Hold every payload and query fixed, and swap only the two closest donor addresses. The two valid inputs are \(\sqrt2\,d\) apart, where \(d\) is the smallest donor spacing. The desired recipient changes by \(2\|v\|\). Uniform recipient error \(\epsilon<\|v\|\) on both inputs implies

\[
 L\ \ge\ {\sqrt2(\|v\|-\epsilon)\over d}
 \ \ge\ {(\|v\|-\epsilon)(N^{1/h}-1)\over\sqrt2 A}.
\]

For the second inequality, the disjoint radius-\(d/2\) balls around the donors fit inside the radius-\(A+d/2\) ball. This condition even applies to noninvertible predictors. Without a positive address margin, two distinct addresses can be taken arbitrarily close for \(N=2\), already ruling out a uniform finite \(L\) at this accuracy. The packing term states a further limitation even when an experimenter chooses the *best* possible code points in a bounded region. On external side information, different input or task metrics, restricted labelings, or a target that mixes ambiguous donors, the premise changes. Fixed-depth proofs or measured small conditioning numbers at a single input do not remove this obstruction. Related results study pattern capacity for associative retrieval and the Lipschitz properties of specific attention operators. [Ramsauer et al.](https://arxiv.org/abs/2008.02217) · [Kim et al.](https://proceedings.mlr.press/v139/kim21i.html)

## Moving addresses and a stable three-shear layer

Use the chart \(s=a+\tanh(Wv+b)\) from the rational model. Define \(H_t(x)=\operatorname{asinh}(e^t\sinh x)\). Move \(s_1\) by a bounded additive shear, then move \(s_2\) by \(H_{g(s'_1)}(s_2)\) and a bounded additive shear. A final pointwise payload step \(H_{d(s)}\) changes volume. For bounded times the state derivatives and inverse derivatives are bounded, and \(\partial_t H_t(x)=\tanh H_t(x)\). The full-layer logdet sums the scalar log-slopes \(t-\frac12\log(1+(e^{2t}-1)\tanh^2 x)\) at the active inputs. The chart and the following three value shears contribute zero. Both raw addresses generically change, the base inverse is explicit, and the same learned maps are evaluated in either direction.

At scalar address \(x_i\) take scores \(-\sqrt{1+(x_i-c_s)^2}\) on public centers, with softmax memberships \(E_{is}\) across centers. Deposit/read weights \(P_{is}=E_{is}/(1+\sum_jE_{js})\) have row and column sums at most one. For the two banks define \(J=4P_QP_K^\top\). In implementation all products associate through slots. For a finite reach \(R\), apply the per-token contraction \(b(v)=v/\sqrt{1+\|v\|^2/R^2}\). The three shears are

\[
 u\gets u+Jb(v),\qquad v\gets v-J^\top b(u),\qquad u\gets u+Jb(v).
\]

Inputs and outputs include both registers at every token. Every read moves actual signed donor values and the three shears reverse in parallel over tokens using the opposite signs in reverse order. Additive coupling is established technology. The questions addressed here concern the derivative of the learned weights, extensive transfer at fixed per-token amplitude, and failure when too many addresses compete. [Dinh et al., NICE](https://arxiv.org/abs/1410.8516) · [Implementation](../../src/candidates/stable_slot_transport.py)

For \(\|W_s\|\le R\) and local score gradient bounded by \(L_0\), set \(t_i=\|dx_i\|\). Softmax differentiation and column normalization give

\[
 |dP_{is}|\le 2L_0P_{is}\{t_i+(P^\top t)_s\}.
\]

Thus \(\|d(PW)\|_F,\|d(P^\top V)\|_F\le4L_0R\|dx\|_F\) when the input rows of the corresponding fixed value matrix have norm at most \(R\). Each \(P\) has operator norm at most one, from its two sum bounds. Every sheared read has bounded joint derivatives in addresses and values independent of sequence length and number of slots. Fixed feature width, bounded learned operator norms, bounded gains and the three constant-depth compositions give a global bi-Lipschitz bound in the full Cartesian space. The proof does not claim near-unit conditioning of deep trained stacks. For \(M\) slots, array construction costs \(O(NM)\), each read \(O(NMp)\). Extensive capacity in this design generally requires \(M\) growing with \(N\). [Derivative proof and constants](proofs/slot_bounds.md)

If query and key locations cover well-separated centers in permuted order, both \(P\)'s approach half a permutation. Three linear shears of a permutation give an exact signed quarter-turn. With the smooth value contraction, well-separated addresses and bounded small *intermediate* per-token payloads give an approximation at finite amplitude. On the chosen inputs the per-coordinate RMS movement stayed near 0.4884 from four to 256 tokens. The whole-sequence guard's RMS movement on the same fixtures fell from 0.2884 to 0.0440. This is a distinction between the two guard designs. [Measured fixtures](implementation/slot_checks.json)

Two negative controls materially change this result. A common half-slot offset can suppress alternating signed payloads even when there are no collisions. With slot spacing eight and \(N=256\) the smallest singular value of the linear read fell from 0.993 to \(9.44\,10^{-6}\). Doubling slot density under a separation/occupancy assumption restored a worst-offset minimum singular value of 0.888 at separation 16 and \(N=128\), with a proved all-offset lower bound of 0.8305 in that setting. [Alignment and oversampling](proofs/slot_bounds.md)

On any fixed bounded scalar interval and a fixed-spaced lattice expanding with \(N\), the query weights' row sums converge uniformly to zero. Indeed \(|\partial_a\log E_s(a)|\le2\). For any two addresses in \([-A,A]\) the corresponding memberships differ by at most \(e^{4A}\) as a ratio. Consequently \(P_{is}\le e^{4A}/N\). Keeping one grid center within a bounded distance gives also \(P_{is}\le C_A e^{-|c_s|}\). Summing the smaller of these two estimates over the lattice gives \(O_A((1+\log N)/N)\). Each key deposition is a subconvex combination of bounded donor values, so per-token motion vanishes whenever the querying bank remains in the fixed interval; this applies to every shear if both banks stay bounded. At equal addresses a zero-sum alternating signed contrast can be exactly invisible. Thus a test where address extent grows with sequence length and a test restricted to the same learned feature range probe genuinely different capabilities. [Bounded-address fixtures](implementation/slot_checks.json)
