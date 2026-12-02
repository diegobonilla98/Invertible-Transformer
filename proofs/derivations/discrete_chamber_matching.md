# Exact sign-chamber matching with full-rank token exchange

## Chamber chart and re-pairing

Fix \(N,D\ge1\). On the open sign chamber with \(\sigma_i=\operatorname{sign}(x_{i1})\in\{-1,1\}\), use the Cartesian chart

\[
x_i=h_{\sigma_i}(z_i),\qquad h_\sigma(z)=(\sigma\phi(z_1),z_2,\ldots,z_D),\qquad
\phi(t)=\log(1+e^t).
\]

The inverse first coordinate is \(\phi^{-1}(u)=u+\log(-\operatorname{expm1}(-u))\) for \(u>0\). Within each sign bin, visit the positions in fixed public order and pair ranks \((0,1),(2,3),\ldots\). Leave the last position in an odd bin unchanged. Denote the resulting set of disjoint ordered pairs by \(M_\sigma\). Routing depends on the input through the sign vector. Public order fixes which two positions are paired without imposing a causal direction on the pair action.

Let \(E=\sum_i\|z_i\|^2\). Choose \(0<A<B<\infty\) and a \(C^1\) step \(\chi\) into \([0,1]\) equal to one for \(E\le A\) and zero for \(E\ge B\), with flat derivatives at both endpoints. For pair \(e=(i,j)\), concatenate the rows to form \(Z_e\in\mathbb R^{2\times D}\) and write its feature Gram \(G_e=Z_e^TZ_e\). One controller uses an angle

\[
\theta_e(Z)=\chi(E)\left[\frac\pi2+\eta\tanh\left(\left\langle w,\operatorname{diag}G_e\right\rangle\right)\right],\qquad
w=\tanh(w_\mathrm{raw})/\sqrt D,
\]

for a fixed \(\eta\ge0\). Apply \((z_i',z_j')=(\cos\theta_e z_i+\sin\theta_e z_j,-\sin\theta_e z_i+\cos\theta_e z_j)\), and let \(y_i=h_{\sigma_i}(z_i')\). A more general smooth controller may depend on the pair Grams, the unpaired rows, labels and fixed positions. Use the same scalar collar on every angle. On any input with \(x_{i1}=0\) for at least one \(i\), define the total map to be identity.

## Global inverse, gluing and exact determinant

Every fixed-angle rotation preserves the feature Gram of its pair. The product rotations preserve \(E\) and leave every unpaired row unchanged. Hence the angles are invariant under the chart action. The output signs equal the input signs, and reconstruction applies the same deterministic bin pairing, recomputes \(E\) and the angle controls, and negates all angles. This gives both inverse compositions on each chamber. Outside the open chambers both maps are identity.

There is a positive-width identity collar even as the assignment of pairs changes. If any \(|x_{i1}|\le\tau=\phi(-\sqrt B)\), then either the input is outside the open chambers or some \(z_{i1}\le-\sqrt B\). In the latter case \(E\ge B\) and all angles vanish. This whole open neighborhood of every sign wall uses a single identity formula. On a given open chamber the chart has no singularity, and the zero first derivative of \(\chi\) at its outer radius ensures the derivative also agrees with identity there. Both directions are globally \(C^1\) and are \(C^\infty\) if \(\chi\) is chosen \(C^\infty\). The movement support is bounded for fixed \(N,D,B\) because its chart preimage is bounded and each active first coordinate is in \([\phi(-\sqrt B),\phi(\sqrt B)]\) in magnitude.

For the full determinant, fix a chamber and let \(R\) denote the direct sum of pair rotations at the current angles. Define \(V\) on angle perturbations by mapping each angle coordinate to the corresponding infinitesimal rotation of \(Z_e\), supported on its own pair. The chart action has derivative

\[
D F_z=R(I+V D\theta).
\]

Every quantity on which the angles depend is invariant under the direct product of fixed pair rotations. In particular \(D\theta\,V=0\). Thus \((V D\theta)^2=0\) and the determinant of \(I+V D\theta\) is one, including at the zero latent sequence and partial rank loss. Each held-fixed rotation also has determinant one. These identities account for the complete derivative through the energy collar and learned controller.

Since \(|\det D h_\sigma(z)|=\phi'(z_1)\), the resulting ambient log-determinant is

\[
\log|\det DF(X)|=\sum_i
\left[\log\phi'(z'_{i1})-\log\phi'(z_{i1})\right].
\]

With softplus \(\phi'(t)=\operatorname{sigmoid}(t)\). The expression changes sign along the inverse. It vanishes on the identity region, and genuinely changes volume elsewhere. For example, take one same-sign pair with first latent coordinates \((-r,0)\), all remaining entries zero, \(r^2\le A\) and \(\eta=0\). The second row's output first latent coordinate is \(r\), so the log-determinant is \(r\) by \(\operatorname{sigmoid}(r)/\operatorname{sigmoid}(-r)=e^r\). Thus the chart action preserves latent volume while the conjugated action can change ambient volume.

## Full-rank input-dependent exchange

At \(Z=0\) within a sign chamber the collar equals one and every selected angle is \(\pi/2\), for all raw weights in the stated controller. The pair derivative in chart coordinates is the quarter-turn. At a paired receiver and donor, the two signs are identical and the first-coordinate chart factors are evaluated at the same latent origin. Thus the Cartesian off-token Jacobian block equals \(I_D\) from the later donor to the earlier receiver and \(-I_D\) in the other direction. Both have full feature rank. Matching can change across active inputs. With four tokens, sign patterns \((+,+,-,-)\) and \((+,-,+,-)\) choose receiver zero's donor as one and two, respectively. Their latent centers lie in the interior plateau. Small perturbations demonstrate the corresponding different active pair actions.

This is a complement to the [local score obstruction](local_routing_key_obstruction.md). A preserved regular token-local score of nonzero differential restricts the donor-to-receiver rank. The sign labels here are locally constant inside each open chamber and discontinuous at its walls. The ambient transformation remains smooth there because the entire collar is identity, not because a nonzero-rank smooth score is preserved. The correspondence fixes each token's sign exactly. Any distributional difference in sign-pattern laws therefore lower-bounds the total variation error of a pure stack using these labels. With a standard Gaussian in latent coordinates and any fixed sign law, the chart action also preserves that joint base law because it preserves \(E\), labels and volume. Ambient density gain requires a different base, a change of chart in a stack, or additional transformations.

## Work and conditioning

A sequential pass maintains the latest unmatched position in each sign and emits each pair when its second position appears. A batched implementation can take separate positive and negative prefix ranks, scatter positions into a stable two-bin layout, look up each opposite-parity neighbor within its own bin, and gather the donor rows. This has \(O(N)\) matching work and storage, with no comparison sort. Prefix scans admit parallel evaluation, and all pair actions run in parallel once the indices are known. With diagonal Gram controls the complete prototype takes \(O(ND)\) work and storage in both directions. A global factored attention controller on the invariant descriptors can preserve linear sequence work at fixed widths, while a dense controller adds its own quadratic term.

For the implemented controller, write \(M=\pi/2+\eta\) and \(L=\sup|\chi'|\). On the movement support, \(V\) has norm at most \(\sqrt B\), and \(\|DE\|\le2\sqrt B\). The collar derivative gives an angle-space vector proportional to all frozen gains. Its image under \(V\) has norm at most \(M\sqrt B\), because the pair directions use disjoint entries whose squared norms sum to at most \(B\). The derivative of the individual Gram gains is block diagonal, with entries bounded in operator norm by \(2\eta\sqrt B\). Thus

\[
\|D F_z\|,\|D F_z^{-1}\|\le1+2B(ML+\eta).
\]

The softplus chart has \(\|D h_\sigma\|\le1\) and \(\|(D h_\sigma)^{-1}\|\le1/\operatorname{sigmoid}(-\sqrt B)\) there. Outside the chart support the ambient derivative is identity. These bounds give a global bi-Lipschitz bound in real arithmetic for fixed \(A,B,\eta\), uniform in \(N,D\) and all raw weights. The code uses the cubic smoothstep on \([A,B]\), with \(L\le3/[2(B-A)]\).

The fixed collar imposes a severe activity restriction. For independent identically distributed first features with \(p_\tau=\Pr(|X_{i1}|\le\tau)>0\), the probability of positive energy collar is at most \((1-p_\tau)^N\). Under standard Gaussian latent coordinates \(E\) has a \(\chi^2_m\) distribution with \(m=ND\). For \(B<m\), Chernoff's inequality gives

\[
\Pr(E<B)\le e^{(m-B)/2}(B/m)^{m/2}.
\]

An energy cutoff proportional to \(ND\) can restore typical activation for this latent law. Yet extending the quarter-turn plateau incurs bad worst-case conditioning. In the two-row volume witness above, the receiving derivative from the donor first coordinate has magnitude \(e^r\), and the rest of the singular values equal one. This can be embedded in any length with the unused latent rows set to zero. A plateau radius \(\sqrt A\) proportional to \(\sqrt N\) gives a worst-case condition lower bound \(e^{\Omega(\sqrt N)}\) under softplus.

Changing the half-line chart can alter the rate of this lower bound but cannot make the corresponding quarter-turn derivative uniformly bounded over an unbounded plateau. For any increasing \(C^1\) diffeomorphism \(\phi\colon\mathbb R\to(0,\infty)\), that derivative is \(\phi'(r)/\phi'(-r)\). A bounded ratio would make \(\int_0^\infty\phi'(r)\,dr\) finite by comparison with \(\int_0^\infty\phi'(-r)\,dr=\phi(0)\), a contradiction. For instance, the alternative chart \(\phi_\alpha(t)=\exp(\alpha\operatorname{arsinh}t)\) has ratio \((r+\sqrt{1+r^2})^{2\alpha}\), polynomial in \(r\). A bounded ambient density near zero and suitable positive-tail moments give finite chart energy per token when \(\alpha>2\), since the negative inverse behaves as \(-u^{-1/\alpha}/2\) at \(u\downarrow0\). This is an analytical comparison, without a numerical study of that chart.

## Separate group collars

Keep fixed groups of at most \(g\) public positions and run the same sign matching independently within each group. Let \(E_G\) be that group's latent energy and gate its actions with \(\chi(E_G)\). Global context may use all group's invariant signatures, provided every state-dependent contribution from group \(G\) is multiplied by \(\chi(E_G)\) and represented in fixed public slots. This includes signs and pairing descriptors. Set the tapered signature identically zero near any sign wall in the group. Fixed positional attributes may remain. A boundary-crossing group then changes neither its own output nor its context contribution to any other group. If only its own angle is damped while its raw sign label is passed to the controller, another active group's output can jump when that label changes.

Each group's energy, labels and pair feature Grams remain invariant. The inverse recomputes the same tapered signatures. On any chart with the boundary groups omitted as identity, the product rotation has the same square-zero determinant argument. The ambient log-determinant sums the active group chart ratios. If group size and collar are fixed and the shared controller has bounded values and a sequence-length-uniform derivative in the Frobenius norm, direct-sum bounds on each group give dimension-independent Jacobian norm bounds in the number of groups. Independent fixed-size groups have a nonvanishing expected fraction of groups inside their collars whenever one group has positive probability of meeting its cutoff. Direct dynamic value exchange still takes place within the supplied groups in one layer. This extension has a conventional proof and the numerical audit below concerns the original global collar.

## Prior art and reproducible evidence

The construction uses established ideas from compactly supported rotations, conjugation by coordinate charts and domain-partitioned flows. RAD uses locally invertible domain partitions and a real/discrete latent representation. Piecewise Normalizing Flows divides target geometry into regions fitted with different flows. The scoped claim here is an ambient \(C^1\) bijection whose content-selected pair matching is recomputable and allows full-rank donor exchange inside active chambers despite the local regular-key obstruction. The underlying rotation and scalar chart are standard, and this targeted comparison leaves literature priority open. [A RAD Approach to Deep Mixture Models](https://arxiv.org/abs/1903.07714) · [Piecewise Normalizing Flows](https://arxiv.org/abs/2305.02930) · [Existing invariant sorting mechanism](sorted_routing.md)

Run `python -m experiments.discrete_chamber_matching_checks`. The CPU audit checks linear prefix routing against explicit sign queues, both independent inverse compositions and ambient Jacobians on eight FP64 cases. It includes a sign wall, a sign-side collar, an outer energy boundary and a large inactive amplitude. The active matching witnesses switch receiver zero's donor while retaining exact identity off-token Jacobian blocks of width four. Crossing a sign wall inside the collar changes the routing metadata but exactly preserves the state, Jacobian and log-determinant. The largest forward or independently sampled inverse logdet discrepancy is \(8.89\times10^{-16}\). The \(r=12\) quarter-turn witness has measured condition \(\exp(12)\approx162{,}755\). The active energy probability at \(N=128,D=2,B=4\) is \(1.21\times10^{-178}\) in the chart Gaussian calculation. [Executable prototype and audit](../../experiments/discrete_chamber_matching_checks.py) · [Raw evidence](../../experiments/results/discrete_chamber_matching_checks.json)
