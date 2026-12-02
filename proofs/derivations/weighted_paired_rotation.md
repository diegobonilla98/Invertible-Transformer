# Salient source attention with invertible paired value exchange

The [paired rotation](paired_token_rotation.md) has a bounded-angle controller acting on invariant pair/head Grams. The ordinary positive kernel used there assigns every individual source \(O(1/P)\) weight as the pair count \(P\) grows. A source mass computed from the same invariant Grams can remove that dilution on sparse inputs. A recipient damping change preserves a derivative bound uniform in \(P\).

For each pair \(i\) and head \(h\) let \(\rho_{ih}=\|W_{ih}\|_F\), \(e_i=\sum_h\rho_{ih}^2/(1+\rho_{ih}^2)\), and let \(m_i=e_i+\sigma/P\) for a fixed \(\sigma>0\). For the same bounded shifted-tanh queries and keys define

\[
A_{ij}=\frac{m_j q_i^\top k_j}{\sum_k m_k q_i^\top k_k},\qquad
\theta_{ih}=\beta_h+\delta\, c_{ih}/(1+\rho_{ih}^2),
\]

where \(c_{ih}\in[-1,1]\) is the bounded output readout. All source masses, recipient damping factors and gain descriptors are invariant under every frozen pair/head rotation. Global inverse, exact zero logdet and smoothness therefore follow by recomputing the full angle array and negating it. The contraction \(K^\top(\operatorname{diag}(m)V)\) and mass-weighted key sum compute the same attention without a pair matrix. Arithmetic and memory are linear in \(P\) at fixed widths, and the same for inverse and forward.

Let \(M=\sum_i m_i\). For each query \(m_j/(3M)\le A_{ij}\le 3m_j/M\), because the bounded key entries give a factor-three score ratio at fixed query. If one source's energy is bounded below and the total active mass is bounded above independently of \(P\), its weight remains bounded below when zero pairs are added. This claim is sparse-input specific. When the denominator grows linearly with \(P\), mass weighting cannot concentrate a typical bounded-energy source by itself. A nontrivial output response also needs suitable values, readout parameters and a nonzero receiver.

## Uniform derivative bound

Use the [square-zero shear decomposition](budgeted_fit.md). Write \(u_{ih}=\rho_{ih}/(1+\rho_{ih}^2)\) for the action amplitude multiplying the differential of \(c_{ih}\), and \(u_i=\max_h u_{ih}\). Then \(u_i\le1/2\) and \(\sum_i u_i^2\le\sum_i e_i\le M\). Also \(m_j\le H+\sigma\) for \(H\) heads. The query/key log-score constant \(c=\frac{5}{3}(4-2\sqrt3)\) from the unweighted proof also bounds logs here when the source masses are held fixed. The same weighted variance argument bounds the response to raw query perturbations by \(c/2\) after multiplication by \(u_i\). For keys and values use

\[
\sum_i u_i^2 A_{ij}\le \frac{3m_j}{M}\sum_i u_i^2\le3(H+\sigma).
\]

The gain derivative through Q/K/V is therefore bounded, after output damping and before \(\delta\), by \(L_q\|W_o\|_F\|W_p\|_F\) with \(L_q=\sqrt{c^2/4+3(H+\sigma)(c^2+1)}\). The pair descriptor derivative has norm at most one as in the unweighted construction.

There is an extra source-mass term. The derivative of \(\rho^2/(1+\rho^2)\) has magnitude at most \(2\sqrt{\rho^2/(1+\rho^2)}\). Thus \(|D m_j[\Delta W]|\le2\sqrt{e_j}\|\Delta W_j\|_F\), where \(W_j\) collects all its heads. For a fixed head and output query, weighted variance and Cauchy–Schwarz similarly bound the mass-driven output differential by

\[
\sqrt{w}\left(\sum_j A_{ij}|D m_j/m_j|^2\right)^{1/2}
\le 2\sqrt{3w/M}\,\|\Delta W\|_F
\]

because \(e_j\le m_j\). Sum the squared bound over heads and recipient rows weighted by \(u_i^2\). The readout contributes \(2\sqrt{3Hw}\|W_o\|_F\). Finally the local damping derivative gains factor \(2\rho^2/(1+\rho^2)^2\le 1/2\). Together the complete shear correction \(S\) has norm at most

\[
|\delta|\left(\tfrac12+\|W_o\|_F\big(L_q\|W_p\|_F+2\sqrt{3Hw}\big)\right).
\]

The right side is independent of \(P\) and of the input. The reciprocal singular-value formula bounds both directions. The budgeted implementation uses \(\delta=2b/C\), where \(C\) is the displayed bound coefficient evaluated using smooth upper bounds for the projection and readout spectral norms. It preserves the same \(e^{2T}\) full-stack condition certificate. The primitive implementation also permits a fixed context limit without a whole-stack budget.

## Evidence and scope

FP64 full-Jacobian tests include odd lengths, zero pairs, amplitudes above \(10^{55}\), and both inverse directions. Maximum complete logdet error was \(8.61\cdot10^{-16}\). In a controlled sparse source intervention at lengths 8 through 2,048, adding an identical remote nonzero pair changed the weighted receiver by 0.0484 to 0.0465 in Euclidean norm. An otherwise identical uniform-source control with the same recipient damping and weights fell from 0.0189 to \(7.14\cdot10^{-5}\). This isolates padding dilution in one fixed mechanism. Training on realistic long sequences and broadly useful sparse detection remain open. [Executable audit](../../experiments/weighted_paired_rotation_checks.py) · [Raw fixtures](../../experiments/results/weighted_paired_rotation_checks.json)
