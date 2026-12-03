# Signed energy–phase fibres with relative-energy routing

The pair invariant \((R^2,e^{i\psi})\) separates joint wind speed from signed phase. The associated local updates can change both endpoint speeds and directions, including at arbitrarily large balanced pairs. Relative-energy routing retains donor discrimination after the magnitude of the conventional compactified monomial has saturated.

## Geometry, context and inverse

In the region \(z,w\ne0\), use \(\mathbb C^2\) coordinates
\[
R^2=|z|^2+|w|^2,\quad v=\frac{|z|^2}{R^2},\quad
\theta=\arg z,\quad \psi=2\arg z-\arg w.
\]
There is a global circle-valued chart on every such shell, with inverse \((R\sqrt v e^{i\theta},R\sqrt{1-v}e^{i(2\theta-\psi)})\). The action at fixed \(R,\psi\) changes \(v,\theta\) independently. This differs from holding the full cubic monomial \(q=z^2\bar w\) fixed, since here \(|q|=R^3v\sqrt{1-v}\) can move. A simultaneous sign reversal of a pair preserves \(R,v\) and sends \(e^{i\psi}\) to \(-e^{i\psi}\).

Let \(\chi\) be a \(C^1\) nonnegative share window, equal to one on \([.22,.78]\) and zero off \((.08,.92)\). Use
\[
\gamma(R)=\frac{R^2}{1+R^2},\qquad \eta(R)=\frac{\gamma(R)}{\sqrt{1+R^2}},\qquad
h_i=\gamma(R_i)\chi(v_i)e^{i\psi_i},\quad \ell_i=\log(1+R_i^2).
\]
Set \(h_i=0\) where no phase is defined. The radial movement is supported in \(I=(.25,.75)\) and maps \(I\) onto itself. In the prototype, for \(u=(v-.5)/.25\), it sends \(u\) to \(u+c\,p(u)\), where \(p\) is the piecewise-quadratic nonnegative profile in [the fixed-boundary scalar law](large_motion.md) and \(|c|<1\). Its explicit inverse in each spline interval is a linear or positive quadratic root. The profile and its first derivative vanish at the endpoints. Hence \(\chi(v)\) is recoverable even though \(v\) moves. The angular movement sends \(e^{i\theta}\mapsto M_a(e^{i\theta})=(e^{i\theta}+a)/(1+\bar a e^{i\theta})\), lifting the unit phase rotation \(\rho\) of \(z\) to \(\rho^2\) on \(w\). This preserves \(\psi\).

For \(P\ge2\) define the self-excluded kernel and contextual readout
\[
K_{ij}=1+\alpha\cos\bigl(\omega(\ell_i-\ell_j)\bigr),\quad
W_{ij}=\frac{K_{ij}}{\sum_{k\ne i}K_{ik}},\quad
C_i=\sum_{j\ne i}W_{ij}h_j,\qquad 0\le\alpha<1.
\]
Fixing a physical axis, the prototype uses \(c_i=c_{\rm r}\eta(R_i)\Re C_i\) and \(a_i=c_{\rm a}\eta(R_i)\chi(v_i) C_i\), with \(|c_{\rm r}|,|c_{\rm a}|<1\). The gains can instead be bounded differentiable functions of invariant local and global summaries. The same \(C_i,R_i,\chi(v_i)\) are reconstructed from either endpoint of the map. Invert the scalar law and the phase Möbius map, which uses the center \(-a_i\). These operations commute because both weights and taper are constant along motion. Reconstruct the two endpoint radii and use the square of the recovered phase factor for \(w\). The singleton transport uses \(C_i=0\). No separately supplied or cached descriptors are required.

There is no product cutoff. A balanced share stays eligible even as \(R\to\infty\). The share window matters around singular axes. A continuous feature of the form \(\chi(v)e^{i\psi}\) has to vanish on the axes, because \(\psi\) can approach any value there. A strictly monotone \(\chi\) on an interval would also prevent any share move that preserves this feature on that interval. The present plateau is one explicit way to satisfy both conditions. This observation only constrains this form of feature.

## Cartesian determinant and conditioning

Write \(e_z=|z|^2/2,\ e_w=|w|^2/2,\ E=R^2/2\). The Euclidean area element of each complex plane is \(de\,d\arg\). The radii change \((E,v)\mapsto(e_z,e_w)=(Ev,E(1-v))\) has determinant \(-E\); \((\theta,\psi)\mapsto(\arg z,\arg w)=(\theta,2\theta-\psi)\) has determinant \(-1\). The Cartesian volume is \(E\,dE\,dv\,d\theta\,d\psi\) on the chart.

In the full multi-pair Jacobian list all \(E,\psi\), inactive shares, active shares and angles in that order. Inactive shares are unchanged. Derivatives of every contextual feature with respect to active shares vanish on the flat window, and all features are independent of the anchor phase \(\theta\) at fixed \(\psi\). Therefore the remaining diagonal entries are \(f_i'(v_i)\) for the radial map and the angular Möbius slope. The unchanged \(E\) cancels from the measure factor, giving
\[
\log|\det DF|=\sum_i \left[
\log f_i'(v_i) + \log(1-|a_i|^2)-2\log|1+\bar a_i e^{i\theta_i}|
\right].
\]
For inactive shares \(f_i'(v_i)=1\). The same formula evaluated for the inverse uses its scalar inverse slope and the negated angular center. Products are constant-work per pair. Two-component carriers \((\cos(\omega\ell),\sin(\omega\ell))\) factor the kernel apart from the excluded diagonal. Their vector sums and \(2\times2\) carrier–value moments yield \(O(P)\) work and storage per fixed-width head in both directions.

The pair map is the identity on conic neighborhoods of either axis, for the pair's own output. The inbound log-energy feature can still route other pairs there, and is smooth. The phase window gives a \(C^1\) donor signature off the joint origin, with its derivative also zero on the edge of its support. At the joint origin \(h_i=O(R_i^2)\), \(Dh_i=O(R_i)\). The output perturbation is \(O(R_i^3)\) with own-state derivative \(O(R_i^2)\) after subtracting the identity. Derivatives from a pair at its origin to others also vanish. Thus the Cartesian map and its explicit inverse extend \(C^1\) on all of \(\mathbb R^{4P}\). The inverse remains defined on independent outputs and the log determinant extends by continuity.

The global bound follows in the original coordinates. On the compact unit sphere, both local actions and their inverses have uniformly bounded derivatives in direction and controls. The only possible singular angle charts lie in neighborhoods where the respective movement is identically zero. Inside the retained support each endpoint norm is at least \(\sqrt{.08}R\). In the derivative of \(R\) times the unit-sphere action, the contextual gain factor contributes \(R\eta(R)\le1\); its fixed-context radial derivative has \(R|\eta'(R)|\) bounded. For the donor descriptors, \(\gamma'\), \(\gamma/R\) and \(\ell'=2R/(1+R^2)\) are bounded. The normalization denominator is at least \((1-\alpha)(P-1)\). A distinct donor contributes an operator block bounded by a fixed constant divided by \(P-1\), from differentiating its value and key. The own-query derivative is bounded by the sum of those weights. Block row and column sums are bounded independently of \(P\), so the Euclidean Jacobian norm is bounded independently of \(P\). The same argument for the recovered inverse gives a corresponding lower singular-value bound. Constants can depend on fixed widths, readout derivatives, \(\omega,\alpha\), windows and gain caps.

## Persistent signed response after amplitude saturation

For a fixed configuration with all \(R_i>0\), scale the entire sequence by \(t\). Then
\[
\ell_i(t)-\ell_j(t)\ \longrightarrow\ \log(R_i^2/R_j^2),\qquad
h_j(t)\ \longrightarrow\ \chi(v_j)e^{i\psi_j}.
\]
The resulting routing remains receiver-dependent when weights obtained from these relative logs differ. It aliases energy ratios on one Fourier period. Additional fixed frequencies can distinguish further ratios, at linear work for fixed feature count.

For a donor reversal \(j\), keys and queries stay fixed while \(\Delta C_i=-2W_{ij}h_j\) for \(i\ne j\). A parity-even control replacing samples by \(h_j^2\) is exactly invariant. The recipient angular and share gains scale as \(1/(tR_i)\) at large \(t\), and the physical recipient radii scale as \(tR_i\). Consequently the absolute first-order output change converges to a finite generally nonzero value, while the proportional change decays. For example, on the linearized active share the limiting change in \(z\) is
\[
\frac{.25 c_{\rm r}p(u_i)}{2\sqrt{v_i}} e^{i\theta_i}\Re(\Delta C_{i,\infty})
+2i c_{\rm a}\chi(v_i)\sqrt{v_i}\,e^{i\theta_i}
       \Im(e^{-i\theta_i}\Delta C_{i,\infty}).
\]
The corresponding change in \(w\) uses the complementary speed and doubled angular shift. If local shares and anchor phases coincide for two recipients, then the limiting intervention norms are in the ratio of their \(W_{ij,\infty}\). With energies \(1,e^{\pi/2},e^\pi\), donor \(0\), \(\omega=1\) and \(\alpha=.8\), the two weights are \(1/2\) and \(1/6\). A pooled control has equal weights. The test verifies a limit ratio of three. It is a finite sign intervention, and does not imply nonvanishing sensitivity to bounded additive changes of a far-tail donor. Such small changes yield angular and logarithmic-energy derivatives of order \(1/R_j\).

By comparison, \(q(t)/\sqrt{1+|q(t)|^2}\to e^{i\psi}\), independently of any nonzero raw amplitude at fixed phase. A finite continuous query/key network of that feature alone inherits this amplitude collapse. A singular readout near the unit boundary could theoretically undo the compactification on the open disk, but would lose continuous extension there. The standard guarded production tapers large \(|q|\) to zero. This argument leaves attention readers that already carry an additional non-saturating recovered invariant outside its scope.

There is no required preserved linear projection of a recipient inside its paired span. Vary the angular gain at zero with the radial gain disabled and with a fixed set of donors giving nonzero contextual vector. On an open subset the generated velocity is a nonzero scalar times \((iz,2iw)\). A real covector preserved for all those variations would annihilate \((iz,2iw)\) on that open set. The linear map \((z,w)\mapsto(iz,2iw)\) is invertible, so the covector would have to vanish. The layer still preserves the two stated nonlinear pair coordinates.

## Physical placement, verification and limits

For an invertible fixed linear whitening \(L\) and a physical layer \(F\), \(F\circ L\) generally differs from \(L\circ F\). The exact physical layer in whitened coordinates is \(LFL^{-1}\), which evaluates the physical invariants after recovering the physical coordinates. The two fixed linear log determinants cancel. Its conditioning can deteriorate by \(\kappa(L)\), or its runtime along both directions can be dominated by a dense \(L\). A scalar physical rescaling can instead be absorbed by the unit used in \(R\); a nonconformal feature whitening or time mixing does not generally preserve the local phase or the Euclidean pair energy. This is a geometric placement comparison and supplies no causal or statistical wind result.

At common scale \(10^6\), all three compactified monomial magnitudes round to one in FP64. The signed remote intervention changes the two receiver states by \(1.4135729\) and \(0.4711910\), including changes of both endpoint radii. Pooled response differs across the recipients by about \(9.5\times10^{-8}\), and the axis control is exactly unchanged. Small full Cartesian Jacobians verified the log determinant within \(5.4\times10^{-16}\), testing both directions, axes and window seams. A fixed nonconformal whitening fixture differed by \(1.33764\) between naïve placements and agreed within \(2.5\times10^{-16}\) under explicit conjugation. [Source](../../src/candidates/signed_energy_phase_fibre.py) · [CPU audit](../../experiments/signed_energy_phase_fibre_checks.py) · [Raw output](../../experiments/results/signed_energy_phase_fibre_checks.json)

The weighted circle and log-scale character calculations have precedents. The repository already contains [complementary radial attention](radial_pair.md) with conserved joint energy and a [guarded cubic monomial](monomial_fibre.md) with conserved signed context. The present construction combines a different fibre with a relative-energy routing witness beyond compactified cubic amplitude, with full determinant and conditioning bounds. It conserves each pair's total and the whole sequence norm even after changing matchings. A standalone stack therefore cannot change the global radius law. The exhibited routing has fixed small rank; it establishes meaningful receiver-specific response without arbitrary dense routing. Numerical evidence here is CPU-only, synthetic and untrained. [Weighted Hopf circle action, Campagnolo and Corro §2](https://arxiv.org/abs/1910.03071) · [Logarithmic scale analysis, Kaiser](https://arxiv.org/abs/math-ph/0108013)
