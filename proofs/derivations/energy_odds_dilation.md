# Closed-form dyadic energy odds dilation

The depth-only beta diagnostic shows that coarse energy ratios contain substantial density information in spectral Jena wind residuals. A scalar rational family with an explicit inverse reproduces most of that gain with one parameter per level. [Beta oracle](../../research/jena_wind_energy_tree.md)

## Scalar map and Cartesian extension

Take a block of \(m\) coordinates split into two subblocks of equal dimension. Denote the two squared norms by \(E_L,E_R\), let \(E=E_L+E_R\), and set \(u=(E_L-E_R)/E\) when the total is positive. For a finite scalar \(\lambda\) and fixed \(\varepsilon>0\), set \(c(E)=\exp(\lambda E/(E+m\varepsilon))\). In the reported experiments \(\varepsilon=0.05\), and \(|\lambda|\le4\). Define

\[
g_c(u)=\frac{u}{c+(1-c)|u|},\qquad -1\le u\le1.
\]

The map fixes \(-1,0,1\), preserves the sign, is continuously differentiable, and has derivative \(c/[c+(1-c)|u|]^2>0\). Direct substitution gives \(g_{1/c}\circ g_c=\operatorname{id}\). The energy total stays fixed. Multiply the two child vectors by the positive square roots of their energy ratios. With \(\rho=|u|\) and \(A=c+(1-c)\rho\), the smaller and larger child ratios are

\[
R_{\rm small}=\frac{c}{A},\qquad R_{\rm large}=\frac{A+\rho}{A(1+\rho)}.
\]

These are the algebraic extensions of \((1-\rho')/(1-\rho)\) and \((1+\rho')/(1+\rho)\). They avoid division by a vanishing child norm. At \(u=0\) the two physical child ratios have matching one-sided derivatives. At \(E=0\), extend the map by the identity. Near a zero block \(c-1=O(E)\), each ratio differs from one by \(O(E)\), and its derivative with respect to \(u\) is \(O(E)\), uniformly on the two sign branches. As \(D_x u=O(E^{-1/2})\) and \(D_x c=O(E^{1/2})\), the Cartesian map has derivative \(I+O(E)\) near the zero block. Applying the same argument with \(-\lambda\) proves the inverse extension. At a positive parent total the extended factors are regular when either child is zero.

## Full tree and log determinant

At every tree node use the original parent energy for the parameter \(c(E_v)\). This can be viewed as a composition from finest to coarsest level, since descendants preserve the original child totals that every ancestor uses. Each block map is a global \(C^1\) bijection. Equivalently, compute all node ratios on the original input, transform each split, and multiply the leaf factors on its path. Every output node proportion is affected by its own split map. Ancestor factors scale both children together, and descendant maps preserve their totals. To invert, start at the unchanged root energy, use the inverse split with the recovered source parent energy, and reconstruct the two source child energies. The next level then has all required energies. Each depth runs in parallel, and the total arithmetic and workspace are \(O(ND)\), with \(O(\log N)\) reduction and expansion stages for dyadic \(N\).

The split coordinate implied by \(u\) is \(t=(1+u)/2\). At fixed root energy and leaf directions, the Cartesian volume factor per node is \(t^{d_L/2-1}(1-t)^{d_R/2-1}\), with \(d_L,d_R\) the child dimensions. The complete log determinant is the sum of

\[
\log c-2\log A+
  (d_L/2-1)\log R_L+(d_R/2-1)\log R_R.
\]

Derivatives through \(c(E_v)\) occur only through ancestor split coordinates and the root energy. The Jacobian in root-first tree coordinates is triangular, with those dependencies off its diagonal. The expression extends by continuity to zero children and parents. The unconditioned sublayer preserves leaf directions and group total energy. Composing with an invertible linear preprocessing and a sample-scale mixture gives an analytically normalized density.

## Reusable grouped PyTorch layer

`EnergyOddsTree` accepts any positive feature dimension. A configuration chooses a fixed power-of-two group size \(K\), adjacent or interleaved groups, an optional cyclic shift, and a subset of active depths numbered from the root. The suffix of the shifted state that forms no complete group passes through. One raw coefficient per active depth is squashed into a bounded interval. A group size of 128 and all seven active levels reproduce the development fit. The constructor defaults to the context-free version. For example, `EnergyOddsTree(2, 128, active_depths=(0, 1, 2))` only moves the three coarsest split levels.

With attention enabled, set \(m_i=\|x_i\|^2/(KD)\) for group \(i\). Bounded signed attention over \(m_i/(1+m_i)\) and optional static positions produces group-by-depth offsets. Add the offset to the raw coefficient after multiplying by \(1/(1+m_i)\). The strengths are recovered from the output because every group-root energy stays fixed. The only other dependence of a split's realized \(c(E_v)\) is its source parent energy. Recover that energy along the same top-down inverse. The product log determinant holds with attention because every group-root energy is an identity coordinate in the joint tree chart. The contextual layer changes proportions of magnitude across tokens while preserving their individual directions. It reads noncausally across groups, and the fixture demonstrates input-dependent cross-group responses.

For fixed \(K,D\) and a bounded strength interval, each scalar-ratio block and inverse have bounded Cartesian derivatives. The ratios and their balance derivatives are uniformly bounded on the closed balance interval. The balance derivative times the parent vector norm is bounded, as is the derivative of the energy gate times that norm. At fixed strengths the group maps are finite compositions of such blocks. Their derivatives with respect to the strength vector are bounded by a constant times \(\|x_i\|\), because each local map preserves the group energy. Recipient damping bounds the contextual cross term using \(\|x_i\|/(1+m_i)\le\sqrt{KD}/2\). The derivative of the damping times \(\|x_i\|\) is also bounded since \(2m_i/(1+m_i)^2\le1/2\). The normalized energy descriptor has bounded derivative in Cartesian coordinates. Signed attention has a sequence-length-independent derivative bound including its factorized normalization. Together these give finite forward and inverse operator bounds independent of the number of groups at fixed \(K,D\) and conditioner configuration. The bounds can grow with group depth and do not guarantee low condition numbers. [Signed attention bound](global_rms_radial.md)

The tree uses \(O(ND)\) work and linear workspace. It has \(O(\log K)\) parallel reduction and tree traversal steps in either direction. For \(\lfloor N/K\rfloor\) groups, the factored attention adds \(O((N/K)H[w^2+w\log K])\) arithmetic at fixed head count \(H\) and width \(w\). The implemented peak-scaled merges avoid squaring extreme raw values. The balancing branch is differentiable in the state at a tie, while the log determinant may have a kink there. The code selects a one-sided log-determinant derivative at an exact tie. Finite-precision accuracy still requires representable outputs and admissible dynamic range.

## Development results

Fitting the seven depth parameters by one-dimensional likelihood optimization on training windows gives 0.706648 nats per coordinate in the Fourier and radius-16 circulant coordinates. The matched sample-scale mixture baseline is 0.785110. The change is \(-0.078462\) with monthly interval \([-0.097793,-0.059345]\). The same parameter count and fitting objective on the interleaved arrangement gives 0.752014. The chronological beta oracle scores 0.704633.

With the optional bivariate marginal CDF chart the baseline is 0.752050. The chronological dilation gives 0.717092, a change of \(-0.034958\), with interval \([-0.044443,-0.025647]\). The dilation's inverse is algebraic in both cases. The optional GMM marginal inverse would separately require scalar root solving.

The independent NumPy audit includes both round trips, exact zero parent and subtree inputs, energy preservation, log-determinant closure, and full finite-difference Jacobians. Maximum reconstruction error was \(1.55\times10^{-15}\), determinant closure error was \(4.00\times10^{-15}\), and finite-difference determinant error was \(3.44\times10^{-10}\). The largest validation closure error across all configurations was \(1.14\times10^{-13}\). These are CPU FP64 checks on a fixed reused development year. The evidence leaves FP32 extreme-scale behavior, GPU performance and unseen-year likelihood open.

Run `python -m experiments.jena_wind_energy_odds_dilation`. [Source](../../src/evaluators/energy_odds_dilation.py) · [Runner](../../experiments/jena_wind_energy_odds_dilation.py) · [Raw scores](../../experiments/results/jena_wind_energy_odds_dilation_v1.json)

The PyTorch audit compares full FP64 autodiff determinants in both directions, including exact ties and zero subtrees. Its maximum analytic determinant error was \(3.44\times10^{-15}\), inverse Jacobian product error \(1.55\times10^{-15}\), and NumPy log-determinant discrepancy \(4.00\times10^{-15}\). The largest checked state-gradient or parameter-gradient directional discrepancy was below \(2\times10^{-7}\). In a two-head fixture perturbing a remote group changes the recipient by \(0.00103\), compared with zero in the fixed-strength control. The corresponding off-diagonal Jacobian block changes by \(0.00114\). A length-512 width-four CPU check gave maximum scaled state errors of \(1.22\times10^{-6}\) in FP32, \(9.81\times10^{-4}\) in FP16, and \(7.81\times10^{-3}\) in BF16. The fixed 128-token geometry reproduces all 408 validation likelihoods from the independent NumPy result to within \(6.66\times10^{-16}\) nats per coordinate. This reproduces the fitted control with no additional training or calendar period.

Run `python -m experiments.energy_odds_tree_checks`. [PyTorch source](../../src/candidates/energy_odds_tree.py) · [Audit runner](../../experiments/energy_odds_tree_checks.py) · [Audit results](../../experiments/results/energy_odds_tree_checks_v1.json)
