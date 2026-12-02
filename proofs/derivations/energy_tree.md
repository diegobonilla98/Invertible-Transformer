# Parallel energy composition transport

[Implementation](../../src/candidates/energy_tree.py) · [CPU audit](../../experiments/energy_tree_checks.py) · [Raw results](../../experiments/results/energy_tree_checks.json)

## The Cartesian map

Fix a dyadic group of \(K\ge 2\) tokens in \(\mathbb R^D\). The groups are a predetermined permutation and partition of the sequence, with an optional final incomplete group left in place for this layer. Write \(e_i=\|x_i\|^2\), \(u_i=x_i/\|x_i\|\) away from zero, and let \(E_v\) be the sum of leaf energies at each node of the balanced binary tree. The root RMS is \(r=\sqrt{E_{\rm root}/(KD)}\). For each internal node \(v\), let

\[
t_v=E_{v_L}/E_v.
\]

Together with the leaf directions these give smooth coordinates where all leaves are nonzero. Conversely \(e_i=KD r^2\prod_{v\to i} w_{v\to i}\), where a branch weight is \(t_v\) or \(1-t_v\). The output updates all internal \(t_v\) in parallel by scalar splines on \([a,1-a]\), where \(0<a<1/2\). It optionally updates \(r\) by a scalar spline on \([a_r,b_r]\) with \(0<a_r<b_r<\infty\). All directions \(u_i\) are preserved. In particular with a fixed root every group total is conserved, even as tokens can exchange energy across local and coarse tree cuts. Updates on all \(K-1\) splits can be applied in a single layer.

The scalar spline is the positive integrated-linear-slope [RMS spline](global_rms_radial.md). It fixes an interval's endpoints, has identity extension, and is increasing with slope in \([1-\delta,1+\delta]\), \(0<\delta<1\). Multiplying all slope deviations in a coordinate by a common invariant gate in \([0,1]\) retains these properties and its quadratic inverse. The inverse locates the output bin, then solves its positive quadratic branch in closed form. An optional set of active depths instantiates splines on only those levels, indexed from zero at the root split. The remaining shares stay fixed and the same proof applies. An optional descriptor pooling factor averages invariant leaf descriptors within equal subtrees, preserving recoverability. The exact Cartesian output uses the relative factors

\[
y_i=\frac{r'}r\prod_{v\to i}\sqrt{\frac{w_{v\to i}'}{w_{v\to i}}}\,x_i .
\]

Factors at unchanged coordinates are one. This formula extends to zero leaves, as established below.

## Invariant path guards and recovery

Choose a smooth root guard \(G_0(r)\) with plateau one on \([a_r,b_r]\) and zero off an enclosing positive bounded interval. Choose a smooth one-sided branch guard \(g(w)\) equal to zero on \([0,\alpha]\) and equal to one on \([a,1]\), with \(0<\alpha<a\). For every node or leaf \(v\), define

\[
G_v=G_0(r)\prod_{j\to v}g(w_{j\to v}).
\]

It is a product only along the path into \(v\). The split at \(v\) uses \(G_v\) as the slope gate, so its numerator and denominator can safely be ignored in a whole neighborhood of a vanishing subtree. At all active splits both branch guards are one throughout the moving strip; when the split is inactive its two branch weights stay fixed. If the root moves it remains in the plateau of \(G_0\). Thus every \(G_v\) is recoverable from the output. The bounded leaf descriptor \((G_i u_i,G_i)\), its zero extension at a zero leaf, and \(G_0\) are all invariant. In fixed-root mode the bounded energy feature \(r^2/(1+r^2)\) is also invariant. This feature can carry root-energy dependence into split outputs of other groups. It is omitted in moving-root mode.

A factored positive signed attention over all groups uses these descriptors, optionally position features, and a local query term to set the spline tables for all splits. The componentwise field weights stay bounded. Exact output recovery of all descriptors and guards lets the inverse regenerate the entire table simultaneously. After all inverse scalar updates, a reverse tree expansion gives the input factors. There is no cyclic dependence between table recovery and coordinate updates. A fixed tree requires \(\log_2 K\) reduction or expansion levels, independent of sequence length for fixed \(K\).

At a zero root the group is identity near the singularity. The only possible group descriptor remaining there is \(r^2/(1+r^2)\), a smooth function of squared norm. At a zero subtree of a positive root, take the first edge entering a zero subtree from a positive parent. Its branch weight is smaller than \(\alpha\) on an open neighborhood. The entire descendant guard is zero there, and the same parent does not change its split because the split is outside its editable interval. Thus no singular ratio or direction at that subtree is used. It receives only regular multiplicative factors from higher ancestors, which depend smoothly on their valid coordinates. A sibling subtree can still move. Near a regular gate or spline boundary the valid denominators stay separated from zero. The flat gates are smooth at their boundaries, while the piecewise quadratic spline and its inverse are \(C^1\). This proves global Cartesian \(C^1\) bijectivity and makes the degenerate-stratum extension unique by continuity. At extreme floating-point radii the code uses max-scaled powers and masks zero paths before division. Below the working precision the flat gates are rounded to their endpoint values.

## Full Jacobian determinant

The change from Cartesian to leaf energy and direction gives the measure factor \(\prod_i e_i^{D/2-1}\), up to constants and smooth angular chart factors. At a binary split, the intrinsic map \((E_v,t_v)\mapsto(E_{v_L},E_{v_R})\) has absolute determinant \(E_v\). If the two child subtrees have dimensions \(m_L,m_R\), their measure factors multiply with this determinant to give

\[
E_v^{(m_L+m_R)/2-1}t_v^{m_L/2-1}(1-t_v)^{m_R/2-1}.
\]

Induct to the root and convert \(E_{\rm root}=KD r^2\). The radial volume is proportional to

\[
r^{KD-1}\,dr\prod_v t_v^{m_L(v)/2-1}(1-t_v)^{m_R(v)/2-1}\,dt_v.
\]

This is the same beta factorization that makes independent branch probabilities a natural tree chart for a Dirichlet composition. [Minka, Dirichlet-tree construction and Jacobian](https://tminka.github.io/papers/dirichlet/minka-dirtree.pdf)

At fixed angular coordinates every active radial column has no dependencies through any of the gates, descriptors or attention tables. Those guards are locally constant in that moving coordinate. Every inactive radial row is identity regardless of its table. In particular the root energy donor in fixed-root mode can contribute nonzero radial derivatives to other groups, and they enter only the active-output/inactive-input block. Ordering inactive radial coordinates first gives a block triangular radial Jacobian with positive scalar slopes on its active diagonal. The angular output is identity in its own chart. Hence the exact Cartesian log determinant for the group is

\[
\log s'_r+(KD-1)\log(r'/r)+\sum_v\left[
\log s'_v+
\left(\frac{m_L(v)}2-1\right)\log\frac{t_v'}{t_v}+
\left(\frac{m_R(v)}2-1\right)\log\frac{1-t_v'}{1-t_v}
\right].
\]

Here \(s'\) denotes the spline derivative with its table and slope gate held fixed. The first two terms are zero when the root is fixed. Unchanged branch ratios contribute log one, including branches into zero leaves. The smooth Cartesian extension implies the same identity at every stratum by continuity. The inverse determinant uses the inverse scalar slope and reverse ratios. Group determinants multiply, including with joint attention context.

## Conditioning and scaling

The gates keep all modified Cartesian groups in a fixed bounded annulus. Each normalized subtree used by a guarded descendant has positive relative mass bounded below by \(\alpha^{\log_2 K}\) times root mass, and each modified fraction is bounded away from zero and one. The path-guarded descriptors and the group map at fixed tables have globally bounded derivatives in Cartesian coordinates at fixed \(K,D\) and guard bounds. This follows by the open zero extensions and compactness of the active group region. The extra fixed-root energy descriptor has bounded derivatives globally. Uniform bounds over arbitrary finite raw table logits follow by using bounded tanh slope responses, the derivative bound on tanh, and the uniform strictly positive scalar slopes for inversion. A more explicit bound can deteriorate with depth or small branch thresholds.

The attention-map derivative bound from [contextual RMS splines](global_rms_radial.md) applies with the number of groups as its sequence length. The per-group descriptor derivative is block diagonal across groups, so the complete composition of group maps and attention gives a bilateral Cartesian operator-norm bound independent of \(N\) with fixed group size, heads, feature width, slope budget and cutoffs. The scalar splines in each group run in parallel.

With \(M=\lfloor N/K\rfloor\), the attention uses \(O(M[K(D+1)Hw+Hw^2])\) arithmetic for width \(w\), heads \(H\). With fixed \(K\), the table and knot work and memory scale linearly in the number of complete groups. Inverse searches add \(O(\log B)\) work per split, with all searches independent. Binary reductions and redistributions cost \(O(ND)\) and have \(O(\log K)\) levels. Neither route forms a dense attention square. This statement concerns fixed \(K\); a single large group can have poor guard bounds on low-energy leaves.

## Distinct capabilities and limits

An unconditional demonstration can keep both leaf-level two-token ratios fixed and change only a four-token root split. This simultaneously rescales both of the pair totals. A fixed matching of existing [complementary radial pairs](radial_pair.md) preserves those pair totals, and a sample-wide RMS map preserves all ratios. Unlike independent per-token radial layers, the new map can send a change in one fully active token's magnitude to another token while leaving all token directions fixed. In fixed-root mode, root energy changes at a distant group can also modify those reallocations through the invariant attention readout. Alternating adjacent and interleaved layouts changes which collective magnitudes become descriptive context.

Every layer still preserves individual token directions, and its off-diagonal Cartesian token Jacobian blocks each have rank at most one. A fixed grouping with fixed roots preserves those root marginals. On a domain where each moving split stays in its own interval, repeating a fixed tree also leaves the table independent of those moving coordinates. The layer learns separate spline profiles given the recovered context, while dependence across such split coordinates requires changing the tree or using other layers. Its usefulness for statistical dependence after Fourier whitening requires data evidence.

The tree coordinates and beta volume factors have a compositional-data precedent. Recursive invertible sphere transports also precede this work. The scoped candidate is the simultaneous exact sequence layer with flat guards localized to each branch, optional group root motion, and attention on recoverable Cartesian directions and energies. [Minka, Dirichlet-tree construction](https://www.microsoft.com/en-us/research/publication/dirichlet-tree-distribution/) · [Rezende et al., recursive sphere flows](https://proceedings.mlr.press/v119/rezende20a.html)

## Numerical audit

The independent CPU audit verified both round trips, analytic versus full Cartesian autograd determinants, and inverse Jacobian products on group sizes 2, 4 and 8 with feature counts 1, 2 and 3. It includes both layouts, a shifted copied tail, root movement, zero leaves, and paired inputs with magnitudes \(10^{-190}\) and \(10^{180}\). FP64 maximum determinant discrepancy was \(2.67\times10^{-15}\); the independent scalar integration and Brent oracle agreed within \(3.34\times10^{-16}\). The maximum FP32 state error stayed within \(2.39\times10^{-7}\) through length 2,048 in the audited configurations.

The four-token transfer fixture changed two-token totals by 0.409 while preserving their within-pair shares and the total of all four. An intervention on a distant group's magnitude moved an active recipient despite preserving donor directions. A separate exact-zero-leaf fixture kept that leaf at zero while changing the healthy sibling subtree's share by 0.093. [Runner](../../experiments/energy_tree_checks.py) · [Raw JSON](../../experiments/results/energy_tree_checks.json)

A whole-window 128-token group with only depths 0–2 active uses seven split splines and pools leaf descriptors over eight equal subtrees. In an independent FP64 fixture containing a zero leaf and a token scaled by \(10^{-80}\), the full \(256\times256\) Cartesian determinant error was \(8.00\times10^{-15}\). Its singular values lay in \([0.7993,1.2479]\), with both round trips within \(4.45\times10^{-16}\). The within-subtree shares of each 16-token block agreed within \(5.56\times10^{-17}\), while the energy of an individual block changed by up to 8.78. [Raw JSON](../../experiments/results/energy_tree_checks.json)

A separate normalized density diagnostic on the reused Jena development year found larger departures from Gaussian beta energy allocation at interleaved splits than at matched adjacent ones. It tests empirical motivation for the layout and leaves trained-model utility open. [Jena magnitude allocation](../../research/jena_energy_composition_diagnostic.md)
