# Conditioning for extensive overlapping phase characters

## Exact overlapping update

Use \(m\) complex planes \(z_p=r_p u_p\) with \(r_p>0\). Let \(K\) be an integer matrix with nonzero mutually orthogonal rows \(k_h\) and entries in \(\{0,\pm1\}\). The row supports can overlap. Write \(s_h=\|k_h\|^2\), \(B=K^\top\operatorname{diag}(s_h^{-1})\), and \(q_h=\prod_pu_p^{K_{hp}}\). With radius-only amplitudes \(|A_h|\le\rho<1\), set

\[
\Delta_h=-2\arg(1+\overline A_h q_h),\qquad z'_p=z_p e^{i(B\Delta)_p}.
\]

There is a smooth branch because the denominator lies in the open right half-plane. The identity \(KB=I\) gives \(q'_h=M_{A_h}(q_h)\). Both directions use the same radii, and the inverse with \(-A\) negates each shift. Sylvester's determinant identity on the angular coordinates gives \(\log|\det DF|=\sum_h\log[(1-|A_h|^2)/|1+\overline A_h q_h|^2]\). The radial block is identity and the Cartesian polar factors cancel. For Haar phase base, the full rank integer character map gives jointly Haar characters. A fixed-radius fibre with target gain \(|A_h|\) therefore contributes \(-\log(1-|A_h|^2)\) KL nats over Haar per head. These statements also hold for the signed two-bank conjugation of the [cycle implementation](../../src/candidates/overlap_cycle_phase.py). [Overlapping quotient proof](overlapping_character_heads.md)

## Incidence columns and two globally smooth guards

For each oriented edge \(e=(i,j)\) of a graph without self loops add columns \(e_i+e_j\) and \(e_i-e_j\). Here \(e_i\) is a coordinate vector on the graph of heads. Each new complex plane enters exactly two heads. Every edge contributes \(2(e_i e_i^\top+e_j e_j^\top)\) to the row Gram. Thus \(KK^\top=2\operatorname{diag}(\deg i)\) including parallel edges. Forward character products and inverse angle synthesis take work linear in the number of planes, at fixed degree and ignoring the separate radius-only controller. Multiplying columns by signs or permuting them is an orthogonal Cartesian relayout. The cycle shift in the implemented family has degree two and can use edges that are long in the original token order.

One parameter-free guard is

\[
a_h=\frac1{s_h}\sum_{p\in\operatorname{supp}k_h}r_p^2,\quad
b_h=\frac1{s_h}\sum_{p\in\operatorname{supp}k_h}r_p^{-2},\quad
G_h=\frac4{b_h(1+a_h)^2},\quad A_h=\rho G_h C_h .
\]

The controller satisfies \(|C_h|\le1\) and the joint Cartesian derivative norm of \(C\) is bounded by \(L_C\). The guard is extended by zero when a supported radius vanishes. Since \(a_h b_h\ge1\), \(G_h\le1\), with equality when all supported radii are one. Let \(R=\operatorname{diag}(r_p)\). The column of \(R B\) for head \(h\) has norm \(\sqrt{a_h/s_h}\). Direct differentiation and Cauchy–Schwarz give

\[
G_h\sqrt{a_h b_h}\le1,\qquad
\|R B_{:h}\|\|\nabla G_h\|\le4/s_h+2,\qquad
G_h\|R B_{:h}\|\le\frac{3\sqrt3}{4\sqrt{s_h}} .
\]

For the second bound use \(d\log G_h=-2\,da_h/(1+a_h)-db_h/b_h\), \(\|\nabla a_h\|=2\sqrt{a_h/s_h}\), and \(\|\nabla b_h\|/b_h\le2\sqrt{s_h b_h}\). For the third, \(b_h^{-1}\le a_h\) reduces the maximum to \(4a^{3/2}/(1+a)^2\le3\sqrt3/4\).

Let \(\nu\) bound the number of supports through any plane. The sum of local correction operators with a head's input and output in its support has norm at most \(\nu\) times the largest local norm, by Cauchy–Schwarz on the at most \(\nu\) contributions at each output and then on the input support masses. The operator with one supported column per head has norm at most \(\sqrt\nu\) times the largest column norm. Use \(\|D q_h\|=\sqrt{s_h b_h}\) and \(|D\arg(1+\overline A q)|\le |D(\overline A q)|/(1-\rho)\). The angular, guard, and controller parts of the Jacobian correction are bounded separately. Both directions obey

\[
\|DF^{\pm1}\|\le 1+\frac{2\rho}{1-\rho}
\left[
\nu(3+4/s_{\min})+
\frac{3\sqrt{3\nu}}{4\sqrt{s_{\min}}}L_C
\right].
\]

This is uniform in plane and head counts if \(\nu,L_C\) are uniform. At a supported zero \(r_p\), \(G_h=O(r_p^2)\) and \(G_h\sqrt{a_h b_h}\to0\) locally. The radial estimates before taking their global maxima also tend to zero. A frozen head's correction and its first derivative therefore vanish. Other heads can still use this radius through smooth statistics such as \(r^2/(1+r^2)\). Both directions extend \(C^1\) to all complex inputs.

The production cycle uses a different analytic guard. For \(\tau,\eta>0\), let \(s(z)=z/\sqrt{\tau^2+|z|^2}\), let \(p_h\) multiply the appropriate signed or conjugated \(s(z_p)\) over the head support, and use the envelope \(E_h=(1+\eta\sum_{p\in\operatorname{supp}k_h}r_p^2)^{-1/2}\). The denominator offset is \(\rho E_h\overline C_h p_h\). For positive radii this equals \(\overline A_h q_h\) for \(A_h=\rho E_h C_h\prod r_p/\sqrt{\tau^2+r_p^2}\). The computation is smooth even at zero because it uses the Cartesian soft products directly. An affected head leaves the point fixed where any supported plane vanishes. Its off-plane derivative there may be nonzero, since \(s(z)\) need only vanish linearly.

Here \(\|D p_h\|\le\sqrt{s_h}/\tau\), \(\|D\log E_h\|\le\sqrt\eta/2\) on its support, and \(\|R B_{:h}\|E_h\le1/(s_h\sqrt\eta)\). Hence

\[
\|DF^{\pm1}\|\le 1+\frac{2\rho}{1-\rho}
\left[
\nu\left(\frac1{\tau\sqrt{\eta s_{\min}}}+\frac1{2s_{\min}}\right)
+\frac{\sqrt\nu}{s_{\min}\sqrt\eta}L_C
\right].
\]

For the cycle controller, each descriptor consists of four radius energies \(r^2/(1+r^2)\), with duplication overlap two and a uniformly bounded Cartesian derivative. At fixed feature width and readout scale, bounded query, key, and value projections and the denominator margin of signed factor attention give a joint controller derivative bound independent of length. This proves an ambient bound for the implemented soft-product guard, in addition to the parameter-free harmonic-mean alternative.

Both guards retain extensive signal at fixed degree. Let the independent radii satisfy \(P(a\le R\le b)=p>0\) for some \(0<a<b<\infty\), assume \(1\le\deg i\le D\), and choose \(|C_h|\ge c>0\) at the evaluated radii. Each head's annulus event has probability at least \(p^{2D}\). On that event the harmonic-mean guard is at least \(4a^2/(1+b^2)^2\), and the soft-product guard is at least \([a/\sqrt{\tau^2+a^2}]^{2D}/\sqrt{1+2\eta D b^2}\). These constants supply a positive lower bound on the expected fibre KL gain per head. Since the number of planes equals \(2|E|\le D|V|\), the gain per plane is bounded below independently of length. The annulus indicators have a dependency graph of maximum degree \(D\), so the variance of their sum is \(O(|V|)\) and a positive fraction is active with probability tending to one. The long-distance placement of an edge does not change this argument. It concerns a realizable teacher signal strength and supplies no trained image or sequence result.

In the even-cycle two-bank layout, each whole bank alone has row rank \(H-1\). Therefore freezing either bank cannot realize all independently specified local character motions. There is also a quantitative obstruction for freezing the complement of exactly one selected column per edge. Up to harmless sign changes such a complementary matrix is \(I+S D_\epsilon\), where \(S\) is a cyclic shift and \(D_\epsilon\) is a diagonal sign matrix. If it is invertible, its eigenvalues \(1+\zeta\) use the shifted roots \(\zeta^H=\prod_i\epsilon_i\) with the eigenvalue zero absent. The matrix is normal and has least singular value \(2\sin(\pi/(2H))\le\pi/H\). Its inverse is \(\frac12\sum_{j=0}^{H-1}(-S D_\epsilon)^j\), with no zero entries. Thus this prescribed frozen split either loses quotient rank or gives a dense inverse with a growing norm. Other choices of frozen slots require separate analysis.

## Dyadic characters with unbounded support and no scale penalty

On \(m=2^J\) planes use one row per dyadic nonleaf interval \(I\), with \(+1\) on the left half, \(-1\) on the right half and zero out of \(I\). These \(m-1\) integer rows are mutually orthogonal and include the full-length contrast. Let \(s=|I|\) and \(h_I=k_I/\sqrt s\). The normalized rows form the standard orthonormal Haar detail matrix \(L\). The character on \(I\) is the product of left phases times the conjugate of the right product. A single bottom-up pass computes all raw products and characters in \(O(m)\) work. To synthesize \(B\Delta\), a top-down pass adds \(\Delta_I/s\) to the accumulated ancestor shift in the left half and subtracts it in the right half. This is \(O(m)\) work and \(O(\log m)\) parallel depth for geometry in both directions. The construction uses the harmonic-mean guard above on every interval with no attenuation by dyadic level. The bounded-overlap estimate does not suffice, since each plane lies in \(J\) characters.

### A weighted Haar estimate

For any positive weight \(w\) on the leaves write \(a_I=w(I)/|I|\). The following estimate has a numerical constant independent of \(m,w\):

\[
\left\|\operatorname{diag}((1+a_I)^{-1})L\operatorname{diag}(\sqrt w)\right\|_{2\to2}
\le C_{\rm H},\qquad C_{\rm H}=\sqrt{129/2}.
\]

For a proof put \(f_i=v_i/\sqrt{w_i}\) for a test vector \(v\), and decompose \(h_I=\alpha_I h_I^w+\beta_I 1_I\), where \(h_I^w\) is constant on the two halves, has zero \(w\)-weighted mean and weighted norm one. The \(h_I^w\) are orthonormal in \(\ell_2(w)\). Then \(\alpha_I^2\le a_I\), while \(\beta_I=(w(I_{\rm L})-w(I_{\rm R}))/(\sqrt{|I|}w(I))\). The mean-zero parts contribute at most \(\frac12\|f\|_w^2\), using \((1+a)^{-2}a\le1/4\) and the squared-sum inequality \((u+v)^2\le2u^2+2v^2\).

For the constant parts define

\[
\lambda_I=\frac{\beta_I^2 w(I)^2}{(1+a_I)^2}
=\frac{|I|(a_{I_{\rm L}}-a_{I_{\rm R}})^2}{4(1+a_I)^2}.
\]

The function \(\Phi(a)=a-\log(1+a)\) has second derivative \((1+a)^{-2}\). Since \(a_{I_{\rm L}},a_{I_{\rm R}}\le2a_I\), their Jensen gap is at least \((a_{I_{\rm L}}-a_{I_{\rm R}})^2/[32(1+a_I)^2]\). This gap telescopes down the dyadic tree. Using \(0\le\Phi(w_i)\le w_i\) gives \(\sum_{I\subseteq J}\lambda_I\le8w(J)\) for every \(J\). By splitting at the maximal dyadic intervals whose weighted average of \(|f|\) exceeds each threshold, one obtains \(\sum_I\lambda_I|E_I^w f|^2\le8\|M_w f\|_w^2\). The weighted dyadic maximal function satisfies \(\|M_w f\|_w\le2\|f\|_w\) by integrating its stopping-interval inequality and applying Cauchy–Schwarz. This gives the remaining \(64\|f\|_w^2\) and proves the estimate.

### Uniform Cartesian bound

Set \(w=r^2\), \(a_I=\operatorname{mean}_I r^2\), \(b_I=\operatorname{mean}_I r^{-2}\), \(u_I=(1+a_I)^{-1}\) and \(v_I=[b_I(1+a_I)]^{-1}\). The guard is \(G_I=4u_I v_I\), and \(v_I\le(1+b_I)^{-1}\) since \(a_I b_I\ge1\). At fixed radii the differential correction in physical coordinates is \(R L^\top\operatorname{diag}(\partial_{\arg q}\Delta)L R^{-1}\). Factor the middle term with one copy each of \(\operatorname{diag}(u)\) and \(\operatorname{diag}(v)\). Applying the estimate to \(w\) and \(w^{-1}\) bounds the correction by \(8\rho C_{\rm H}^2/(1-\rho)\). The controller term has norm at most \(2\rho L_C C_{\rm H}(4/\sqrt{2})/(1-\rho)\), since \(\max_I G_I/(\sqrt s\,u_I)\le4/\sqrt2\).

For the radius derivatives of the guards, it suffices to bound the matrix \(D G_I/(\sqrt s\,u_I)\) of differentiated rows before the same weighted Haar synthesis. The contribution through \(a_I\) has row norm at most \(8/s\), from \(D a_I=(2/s)(r_p)_{p\in I}\). Supports on each scale are disjoint, and the squared norm sums across scales to at most \(64/3\). For the contribution through \(b_I\) put \(d_p=r_p^{-2}\) and \(D_I=\sum_{p\in I}d_p\). Its entry at \(p\in I\) in absolute value is at most

\[
\frac{8 d_p^{3/2}\sqrt s}{D_I(s+D_I)} .
\]

This uses \((1+a_I)b_I\ge1+b_I\). The largest row sum is at most four, since \(\sum d_p^{3/2}\le D_I^{3/2}\). The column at \(p\) sums over its dyadic ancestors. Its entry is bounded by \(8\sqrt{d_p s}/(s+d_p)\), and the sum over powers of two is at most \(16/(1-2^{-1/2})\) by summing geometric tails on either side of \(s=d_p\). Schur's test now bounds this derivative matrix independently of the depth of the tree. Multiplying by the weighted Haar estimate and the branch derivative constant gives a uniform ambient norm for both directions.

For a smooth radius-only controller with uniform joint derivative bound, the maps extend \(C^1\) at zero radii. Each supported head freezes there and its corrections and their first derivatives vanish by the individual harmonic-mean estimates. The norm proof above replaces the sum of those estimates over overlapping intervals. If the controller uses normalized radial means per interval, the summary map has a size-uniform derivative bound because the averaging row norm is \(1/\sqrt s\) at scale \(s\) with disjoint intervals, and \(\sum_{s=2,4,\dots}s^{-1}\le1\).

This offers unrestricted order with exact linear-work geometry. At unit radii every guard equals one, including the full-length head. The conditional phase density can therefore have a long-order signal in one layer, while bounded-depth pair matchings face the [likelihood factor obstruction](phase_graph_depth.md#phase-likelihood-factors-and-an-exact-population-floor). On independent Rayleigh radii the full-length guard instead decays logarithmically in probability, since \(a_I\) has a finite mean and \(b_I/\log|I|\) converges in probability to the reciprocal-square tail constant. The finest-scale heads have fixed block size and positive expected signal per plane. This family therefore trades some coarse strength on that base for genuine high-order phase supports. It gives no claim that learning benefits from these supports at image scale. The standard Haar recursion and weighted martingale tools are prior mathematics. The claims here concern their use with exact recoverable phase characters and this particular radius guard. [Classical multiresolution transform](https://www.di.ens.fr/~mallat/papiers/MallatTheory89.pdf) · [Weighted Haar multipliers](https://arxiv.org/abs/math/0702758)

### Arbitrary plane counts and a full-support character

For any \(m\ge1\), split the plane sequence into consecutive binary-size blocks in decreasing order, using the binary expansion of \(m\). Use all Haar detail rows in each block. There are \(m-\operatorname{popcount}(m)\) such rows. The dyadic harmonic guard and weighted estimates hold separately on each block with the same constants and therefore on their direct sum. The entire sequence can additionally use the constant integer row \(k_*=(1,\ldots,1)\). It is orthogonal to every detail row and transforms the full phase product. At a power of two this gives \(m\) active characters, adding a new global character orthogonal to the full-length detail row. At other lengths every plane still occurs in the full-product row. There are \(\operatorname{popcount}(m)-1\) missing phase directions in one such layer. Integer contrasts between block totals, with the coefficients chosen so the weighted total across leaves is zero, are examples of invariant characters for a fixed layout.

The constant normalized row \(h_*=k_*/\sqrt{m}\) adds an operator of norm at most \(1/2\) to the weighted estimate, since \((1+a_*)^{-1}\|h_*\operatorname{diag}\sqrt w\|=\sqrt{a_*}/(1+a_*)\). The extra radius derivative rows have respectively norm at most \(8/m\) and \(4\), using the previous row estimates. This preserves a dimension-independent bound in both directions. The positive-radius inverse, extension to Cartesian zeros, and determinant proofs are identical. A span cap selects an orthogonal subset of detail rows and also removes the global row if its span exceeds the cap.

The [trainable implementation](../../src/candidates/dyadic_character_phase.py) stores no input-dependent route. It orders all enabled details from span two upward, left to right within each span, then appends the optional full-product row. `head_spans(planes)` mirrors this order and `radius_guards(x)` returns the actual guard vector. The banked option interleaves whole plane coordinates in two banks before applying the same update. In the reduction the odd tail at each level completes one binary block and contributes to the optional global phase product. The log means of \(r^2\) and \(r^{-2}\) use log-sum-exp, and normalized radial energies use \(r^2/(1+r^2)\). Each level costs work proportional to the active plane count. The optional constant row costs linear additional work, and the plane synthesis takes one descending pass. The geometric work is \(O(m)\), with \(O(\log m)\) reduction depth. At controller width \(w\), shared projections and signed factor attention cost \(O(m w^2)\) arithmetic and \(O(mw+w^2)\) intermediate storage. These are arithmetic counts, without claims about kernel launch costs or measured GPU scaling.

The controller reads two means of bounded radial energy per support and smooth polynomial functions of those means. Its joint derivative from Cartesian inputs is uniformly bounded because at each detail scale the support pairs are disjoint, the squared averaging-row norm declines as \(2/s\), and the scale sum is finite. The constant row adds two bounded averages. For signed factor attention with correlation \(\gamma<1\) and normalized queries and keys, each attention weight is at most \((1+\gamma)/[H(1-\gamma)]\) at \(H\) heads. This yields a bounded value derivative by the row and column sums. The derivative in queries acts at each row, and its norm is bounded by the value range and the denominator margin. The derivative in each key has a block of size at most a constant times \(H^{-1}\) at each output, giving a bounded joint norm by the same row and column argument. The bounded readout therefore supplies the required size-uniform \(L_C\) at fixed \(w\), including in the factored context setting.

Head guard asymptotics depend on the base radius law. For IID \(R^2\sim\operatorname{Gamma}(2,\mathrm{rate}=2)\), the energy and reciprocal energy have means one and two. The strong law makes the guard on a growing support converge almost surely to \(1/2\). It has a nonzero limiting gain for any constant nonzero bounded center. Rayleigh's result applies to Gamma shape one and is not an obstruction for energy laws with finite reciprocal mean. In either case the polar base density per complex plane is \(p(z)=f_{R^2}(|z|^2)/\pi\) when phase is uniform and independent. This connects the radial implementation to a Lebesgue-density experiment without excluding a positive-measure radial region.

On fixed radii the full set of orthogonal integer characters is jointly Haar under the product phase base. A generating teacher that updates them independently has product conditional densities of the resulting characters. Every cap-restricted model in this same fixed layout keeps all omitted characters Haar and permits its density ratio to depend only on the active characters. Conditional KL therefore has a lower bound equal to the sum of omitted teacher KL terms \(-\log(1-|A_h|^2)\). Equality holds if the model matches the active teacher factors. The argument allows arbitrary controllers of the common radii and stacks that keep the same active row span. Changing the phase layout, updating the radii using phase, or using other primitives changes the class to which the floor applies.

### A guard family near the static-lift Rayleigh limit

For every fixed \(\beta>1/2\), replace the guard on each head by

\[
G_{\beta,I}=\left[\frac4{(1+a_I)(1+b_I)}\right]^\beta.
\]

Its maximum is still one and occurs at all unit radii. The same inverse, determinant and linear-work recursion apply because both directions read the same radii. The extension sets this guard to zero whenever any supported radius vanishes. For a finite fixed support on compact subsets with a supported radius tending to zero, \(G_\beta\sqrt{a b}\to0\) and \(\sqrt{a/s}\,\|D G_\beta\|\to0\), using \(D\log G_\beta=-\beta[Da/(1+a)+Db/(1+b)]\) and \(\|Db\|/b\le2\sqrt{s b}\). Thus the extension is \(C^1\) including at multiple simultaneous zeros. The trainable implementation exposes this family with `guard_exponent=beta` and retains the original harmonic guard by default.

In the weighted Haar estimate use \(u=(1+a)^{-\beta}\) and \(\Phi_\beta''(a)=(1+a)^{-2\beta}\) with \(\Phi_\beta(0)=\Phi_\beta'(0)=0\). Its derivative is bounded by \((2\beta-1)^{-1}\), so \(\Phi_\beta(a)\le a/(2\beta-1)\). The midpoint Jensen gap is at least \((a_L-a_R)^2/[8\cdot 2^{2\beta}(1+a)^{2\beta}]\). The same telescoping gives the Carleson bound \(2^{1+2\beta}w(J)/(2\beta-1)\); the mean-zero portion uses \(a/(1+a)^{2\beta}\le1\). Consequently the operator with row weights \(u\) has norm at most \(C_\beta=(2+2^{4+2\beta}/(2\beta-1))^{1/2}\), uniformly in dimension and in the weights. This holds for \(w=r^2\) and \(w=r^{-2}\), with the latter giving \(v=(1+b)^{-\beta}\). It bounds the angular derivative correction through the factorization \(G_\beta=4^\beta u v\). The controller term again uses \(G_\beta/(\sqrt{s}u)\le4^\beta/\sqrt{s}\).

For the differentiated guard divided by \(\sqrt{s}u\), the \(a\) term has row norm at most \(4^\beta\beta/s\). The \(b\) term has entry at \(p\) bounded by \(2\beta 4^\beta d_p^{3/2}s^{\beta-1/2}/(s+D_I)^{\beta+1}\). Its row sum is bounded by \(2\beta4^\beta\) using \(\sum d_p^{3/2}\le D_I^{3/2}\). Its column sum is bounded by \(2\beta4^\beta\) times the sum over powers of two of \((d_p/s)^{3/2}/(1+d_p/s)^{\beta+1}\). For \(s\ge d_p\) sum the geometric tail with exponent \(3/2\). For \(s\le d_p\) the exponent is \(\beta-1/2>0\). This proves uniform norms via Schur's test. The forest and optional full-product row add the same bounded contributions as before. Thus both directions have global Lipschitz bounds depending on \(\beta,\rho,L_C\), independently of plane count. As with the harmonic guard, this is a bound for one layer and can compound with depth.

On IID Rayleigh radii the first and reciprocal energy averages respectively approach a constant and grow like \(\log m\) in probability at a full-support head. A fixed nonzero center therefore gives \(|A|=\Theta_p((\log m)^{-\beta})\). This approaches the necessary \(O_p((\log m)^{-1/2})\) upper bound for an isolated full-support head with the static Haar lift and a uniform Lipschitz constant. The lower-bound argument is that its angular derivative correction has rank one and reaches norm \(2|A|\sqrt{ab}/(1-|A|)\). This does not constrain a general radius-adaptive lift. [Static-lift strength bounds and Gamma law](high_order_phase_strength.md)

The endpoint \(\beta=1/2\) loses both the many-head conditioning bound and general differentiability. For conditioning let \(m=2^J\), set every radius except the first to one, and set the first to \(\epsilon=1/m\). Use all Haar detail rows, the same positive constant bounded center and joint quotient phases all equal to \(-1\), possible by surjectivity of the character map. On each of the \(J\) ancestors of the first leaf, \(G_{1/2,I}\) is bounded above and below by constants times \(\epsilon\sqrt{s}\). The angular correction on the first input direction is \(R\sum_I h_I d_I(h_I)_1/\epsilon\), where \(d_I=2|A_I|/(1-|A_I|)\). Every nonzero Haar coefficient in the sum has magnitude bounded above and below by strictly positive constants independent of \(J\). Before multiplication by \(R\) its norm is therefore at least a constant times \(\sqrt J\) by orthonormality. Multiplication by \(R\) only decreases the first component, which is uniformly bounded because \(\sum_I |(h_I)_1|=\sum_{j=1}^J 2^{-j/2}\). This yields an unbounded Cartesian Jacobian despite the exact inverse and determinant formula away from zero.

At an isolated supported zero, \(G_{1/2}q\) is smooth in Cartesian coordinates locally. Factoring out that zero radius from \((1+b)^{-1/2}\) leaves a smooth function of the squared radius, while \(r_p u_p^{\pm1}\) is a Cartesian complex coordinate or its conjugate. However, for a single four-plane detail row with positive center, set the first two planes to zero and the last two to one. Perturbing either zero alone leaves the guard zero, while perturbing them jointly by \((t,it)\) gives \(q=i\) and an order-\(t\) change in the last two planes. No linear derivative on the two zero planes can agree with both tests. This obstruction leaves open improved guards based on features beyond the two means, or a different radius-adaptive allocation for the coupled shifts.

[Incidence and dyadic CPU checks](../../experiments/extensive_character_conditioning_checks.py) · [Raw JSON](../../experiments/results/extensive_character_conditioning_checks.json) · [Trainable implementation audit](../../experiments/dyadic_character_phase_checks.py) · [Implementation audit JSON](../../experiments/results/dyadic_character_phase_checks.json) · [Guard exponent checks](../../experiments/dyadic_guard_exponents_checks.py) · [Guard exponent JSON](../../experiments/results/dyadic_guard_exponents_checks.json)
