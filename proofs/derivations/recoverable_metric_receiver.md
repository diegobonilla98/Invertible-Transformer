# Receiver control and a broadcast limit for diagonal phase lifts

## A recoverable volume-preserving shear

For \(H\ge3\) physical pairs of complex planes, use the cyclic complementary rows \(K_i=s_i+d_{i-1}\) and \(L_i=s_i-d_{i-1}\), with \(s_g,d_g\) the sum and difference within pair \(g\). Then \(KK^\top=LL^\top=4I\) and \(KL^\top=0\), and their stack has full rank. For positive radii write \(\alpha=K\theta\), \(\beta=L\theta\) modulo \(2\pi\). For any positive recovered weights \(w_g(r)\) shared within each pair, the adaptive \(L\) lift \(B_w\) and the orthogonal lift \(B_0=L^\top/4\) satisfy

\[
LB_w=LB_0=I,\qquad K B_w=\operatorname{diag}(\kappa),\quad K B_0=0,\qquad
\kappa_i=\frac{w_i-w_{i-1}}{w_i+w_{i-1}}.
\]

With the same recovered radius-only centers in both layers, apply the adaptive \(L\) Möbius map and then the orthogonal \(L\) inverse. A phase shift \(\Delta_i=-2\arg(1+\overline C_i e^{i\beta_i})\) in the first layer is followed by \(-\Delta_i\) on the quotient in the second. Because the stacked frame has full rank,

\[
B_w-B_0=\tfrac14 K^\top\operatorname{diag}(\kappa),
\qquad
(\alpha,\beta)\longmapsto(\alpha+\kappa\odot\Delta,\beta).
\]

Thus a direct implementation rotates by \(K^\top(\kappa\odot\Delta)/4\). It preserves all radii and the \(L\) quotient. The inverse computes the same arguments from the output and negates the rotation. The physical Cartesian plane variables are not a preserved half. The angular derivative is \(I+K^\top D L/4\) with diagonal \(D\), so its determinant is one by \(LK^\top=0\) and Sylvester's identity. The radial block is identity. Soft Cartesian phase products make the formulas continuously differentiable across zero planes, where both inverse identities and the determinant follow by continuity. The layer alone leaves conditional Haar unchanged. A change of angular density needs additional volume-changing operations. [Complementary weighted algebra](pair_metric_cycle_phase.md)

## An actual uniform Cartesian guard

The unguarded shear does not inherit the length- and radius-uniform bound of the original adaptive lift. Give both planes in pair \(i\) radius \(R\), both in pair \(i-1\) radius one, and choose zero phase at every plane, with constant metric correction. The unguarded radius-shared weights are \(w_g^0=(\tau^2+\|z_g\|^2/2)^{-1}\). Then \(\kappa_i\to-1\) when \(R\to\infty\), while the guard and soft phase products in head \(i\) have a positive limiting amplitude \(a_\infty\). A unit tangential perturbation of the plus plane in pair \(i-1\) changes \(\beta_i\) by magnitude one and leaves \(\beta_{i+1}\) fixed. The resulting Cartesian derivative into the plus plane in pair \(i\) has norm

\[
\frac R2\,|\kappa_i|\,\frac{a_R}{1+a_R}.
\]

This diverges linearly. The same issue appears in the orthogonal inverse used in the composition. This is separate from known conditioning bounds for the original adaptive layer.

Let \(S_i=\|z_i\|^2+\|z_{i-1}\|^2\) in the two physical pairs, \(E_i=(1+\eta S_i)^{-1/2}\) with \(\eta>0\), \(\ell_i=w_i^0+w_{i-1}^0\), and \(H_i=\ell_i/(\sqrt2(\ell_i+\mu))\) with \(\mu>0\). Use a constant center strength \(0<\rho<1\) and replace the unguarded offset by \(\rho E_i H_i P_i\), with \(P_i\) the softened signed four-plane product for \(L_i\). Put \(w_i=w_i^0\exp(2g a_i(r))\) for gain \(g>0\) and assume \(\|Da\|_{\rm op}\le L_a\) uniformly over Cartesian states. The bounded readout used below has this property at fixed feature width. The synthesis satisfies \(\|R K^\top\operatorname{diag}(E)/4\|\le \sqrt2/(4\sqrt\eta)\), since a column has norm \(E_i\sqrt{S_i}/4\) and each plane occurs in two supports. Here \(R\) is the diagonal of plane radii acting on angular tangents.

For a single pair \(\|D\log w_g^0\|\le1/(\sqrt2\tau)\) by maximizing \(w_g^0\|z_g\|\). The same bound holds for each row of \(D\log H_i\), by convex averaging of the log-weight gradients on its support. A softened pair product has derivative norm at most \(\sqrt2/\tau\) from the product rule and \(|w_g^0 z_{g,+}z_{g,-}|\le1\). Consequently \(\|D P_i\|\le2/\tau\). Also \(\|D\log E_i\|\le\sqrt\eta/2\), and the difference of adjacent log weights yields \(\|D\kappa\|\le1/(\sqrt2\tau)+2gL_a\). The right-half-plane phase derivative is at most \(2/(1-\rho)\) times the derivative of the offset. Dividing the shift derivative rows by \(E_i\) and using support overlap two gives

\[
\|\operatorname{diag}(E)^{-1} D\Delta\|
\le
\frac{2\rho\sqrt2}{1-\rho}\left[\frac{2+1/\sqrt2}{\tau}+\frac{\sqrt\eta}{2}\right],
\qquad
\|\Delta/E\|_\infty\le\frac{2\rho}{1-\rho}.
\]

Use the product rule on \(\kappa\Delta\), the synthesis bound, and the unit-norm direct rotation term. Both \(\|DF\|\) and \(\|DF^{-1}\|\) are bounded by

\[
1+\frac{\sqrt2}{4\sqrt\eta}\frac{2\rho}{1-\rho}
\left[
\sqrt2\left(\frac{2+1/\sqrt2}{\tau}+\frac{\sqrt\eta}{2}\right)
+\frac1{\sqrt2\tau}+2gL_a
\right].
\]

This constant is independent of \(H\) and of the radius magnitudes. It concerns a fixed feature width, gain and smooth readout. Bounds for a deep composition can compound.

## Realizing receiver demands without supplied donor banks

Fix an attention width \(s\). The chart uses \(s^2\) possible donor tags \((u,v)\) and \(s^2\) possible receiver tags \((a,b)\). They are scalar compact energies \(e_{g,+}=r_{g,+}^2/(1+r_{g,+}^2)\) at distinct locations in \([0.45,0.85]\). The implementation assigns each tag a disjoint window of radius \(\varepsilon\) and the exact differentiable bump

\[
\chi_t(e)=\left(1-\left(\frac{e-t}{\varepsilon}\right)^2\right)_+^3.
\]

Each bump is one at its own tag center and zero at all others. The shared function uses no positional sender or receiver labels. A tagged donor supplies key \(e_u\) and value \(p_{uv}e_v\) where \(p_{uv}=\tanh(\lambda(e_{g,-}-1/2))\). A tagged receiver supplies query \(e_a\) and local output selection \(e_b^\top\). Untagged slots contribute zero for these factors. Incoming phase centers remain active also on non-receivers. The tag and payload functions are explicit, not an approximation claim about a fixed-width perceptron. Payloads vary continuously on an open interval while keys, queries and selectors remain fixed on this slice. The finite tag set is predetermined for the witness. Learning robust tags from an arbitrary data distribution remains out of scope.

The factored kernel uses \(\widehat q=q/\sqrt{\sigma^2+\|q\|^2}\), similarly \(\widehat k\), and weights \(1+\gamma\widehat q^\top\widehat k\) for \(0<\gamma<1\). At the exact tags, let \(c=\gamma/(1+\sigma^2)>0\). The scalar metric input at receiver \((a,b)\) is

\[
a_{ab}=\sum_{u,v}\mathcal M_{(a,b),(u,v)}p_{uv},
\qquad
\mathcal M_{(a,b),(u,v)}=
\frac{(1+c\,\mathbf 1_{a=u})\,\mathbf 1_{b=v}}{H+cs}.
\]

The \(s^2\)-dimensional matrix is \((\boldsymbol1\boldsymbol1^\top+cI_s)\otimes I_s/(H+cs)\), with minimum singular value \(c/(H+cs)>0\). This is exact for all allowed payloads on the given slice. The two role kinds are read from state, so permuting complete donor tags and their payloads does not change the receiver messages. It is not necessary to know which physical slots carry which tagged donor. The proof uses separated locations at the specific input fixture to compare with a finite local ancestry budget.

The derivative assumption used in the guard follows directly for this implementation. The compact scalar energy derivative is at most \(3\sqrt3/8\). The disjoint bump windows give row derivatives at most \(6/\varepsilon\) before compact energy and code selection. The payload contributes the additional constant \(\lambda\). Thus the maps to raw query, key, value and selector each have a finite length-uniform derivative bound at fixed \(s\). For the normalized kernel, \(d_i=1+\gamma\widehat q_i^\top\bar k\ge1-\gamma\). The derivative in values has norm at most \(\sqrt{(1+\gamma)/(1-\gamma)}\) from unit row sums and the column-sum bound. For fixed values and keys the derivative in a normalized query has norm at most \(2\gamma/(1-\gamma)\) at each row, by differentiating the ratio and subtracting the row output from each value. The derivative in normalized keys has per-row/pair block norm at most \(2\gamma/[H(1-\gamma)]\), giving the same aggregate bound. Both normalizers have derivative at most \(1/\sigma\). Multiplying by the bounded selectors and including their local derivative gives a finite \(L_a\) independent of radii and length. Projection to matched full moments \((\bar v,\bar k,\overline{\widehat k v^\top})\) yields the same outputs as factored attention. Both directions use linear work in \(H\) at fixed \(s\). The current dense coding from \(s^2\) bumps to width \(s\) costs \(O(Hs^3)\), and the factored kernel costs \(O(Hs^2)\). The cut experiment compares communication rank. [Associative linear attention](https://proceedings.mlr.press/v119/katharopoulos20a.html)

For exact routing, put one untagged spacer immediately before each receiver and separate all controlled donor planes from the active receiver supports. At the receiver, \(\Delta_i\) is fixed on the controlled payload slice. Choose \(\beta_i=\pi/2\) at baseline and positive radii, so \(\Delta_i\ne0\). The predecessor has zero receiver code. Hence the final receiver angle is

\[
\alpha_i^{\rm out}=\alpha_i^{\rm in}+
\Delta_i\tanh(b_i+g(\mathcal M p)_i),
\qquad
b_i=\tfrac12\log(w_i^0/w_{i-1}^0).
\]

For nearby desired angle shifts \(v_i\), the payload is explicitly \(\mathcal M^{-1}(\operatorname{atanh}(v/\Delta)-b)/g\). The coordinate radius is recovered from \(e_{g,-}=1/2+\operatorname{atanh}(p_{uv})/\lambda\). Continuity allows an open neighborhood of shifts around the baseline; no inverse root-finding is required. This is simultaneous receiver control by input payloads on a declared fixture. It does not imply arbitrary ambient diffeomorphism approximation. With one donor per tag, the minimum transmission scale decreases as the number of untagged filler groups grows.

## A cut-based obstruction for labeled pooled outputs

Consider any finite-depth comparison whose local paths into these receiver outputs have no ancestry from the varied donor coordinates after deleting its globals. Condition on the concatenated transcript \(S\) of every global quantity accessible to those paths, including all summaries that enter its local weights or centers. With the local cone fixed, the receiver readout factors through \(S\) by induction over depth. If each of \(d\) layers exposes only \(p\) labeled pooled vectors in \(\mathbb R^s\), its total ambient transcript dimension is at most \(dps\), regardless of label semantics or how those pools were computed. For differentiable transcript and receiver decoders, the chain rule bounds the donor Jacobian rank by \(dps\). The exhibited response has rank \(s^2\). The lower bound applies when \(dps<s^2\). Direct donor-to-receiver graph paths, additional global scalars, and wider summaries must be counted or leave this comparison class.

There is a uniform approximation obstruction even without differentiability of the rival's decoder. Choose a sufficiently small sphere of attainable target angle vectors of radius \(r_*\) about the baseline, and parameterize its input payloads by the explicit local inverse above. If the total transcript is continuous and has dimension below \(s^2\), Borsuk–Ulam gives two antipodal target points with the same transcript. Their receiver outputs for the comparison coincide because the local cone is fixed. With coordinate angle differences within \([-\pi,\pi]\), the chord distance of the two targets on the receiver torus is at least \(4r_*/\pi\). Thus at least one of the two input states incurs receiver chord-vector error at least \(2r_*/\pi\). This is a fixed compact test slice and does not imply a positive average density-estimation gap.

An unconstrained pooled broadcast of the full outer product and the key and value means reconstructs factored attention exactly by receiver-specific readout. The uncapped equality control passes in code. The proven limit is the dimension of what is broadcast across the declared cut, not whether the sender calls it pooling or attention. Related latent-dimension limits for set representations and associative attention predate this example. [Wagstaff et al. on set latent dimensions](https://proceedings.mlr.press/v97/wagstaff19a.html) · [Katharopoulos et al. on shared attention statistics](https://proceedings.mlr.press/v119/katharopoulos20a.html)

## Independent CPU checks

The original unguarded archive is preserved as the comparison. The guarded version reaches ranks 25 and 49 at widths five and seven, while actual labeled controls with two pools per stage reach ranks 20 and 28 after two stages. The guarded experiment routes 128 independent target directions with maximum error \(2.78\times10^{-16}\), at target sphere radius \(1.79\times10^{-4}\). Relocating complete donor tags and payloads changes no recorded receiver angle. Its full shared-transcript control was separately audited. The dense all-pairs kernel and factored kernel agree within \(2.61\times10^{-18}\) for the readout and \(2.67\times10^{-15}\) for its radius-feature VJP.

At radius \(10^{100}\) the unguarded cross-plane derivative reaches \(1.45\times10^{99}\); the guarded derivative on the same fixture is 0.456. The explicit two-layer dense reference matches the guarded shear within \(2.23\times10^{-16}\). Both FP64 ambient reconstruction compositions are within \(6.67\times10^{-16}\), and complete Jacobian log-determinants agree within \(2.34\times10^{-15}\), including a zero plane. These CPU results isolate a structural routing and communication mechanism. They do not measure learned discovery of roles, a practical objective at equal wall time, or performance on real data.

[Prototype](../../src/candidates/recoverable_metric_shear.py) · [Unguarded audit](../../experiments/recoverable_metric_receiver_checks.py) · [Unguarded raw record](../../experiments/results/recoverable_metric_receiver_checks.json) · [Guarded and dense-control audit](../../experiments/guarded_metric_shear_checks.py) · [Guarded raw record](../../experiments/results/guarded_metric_shear_checks.json)
