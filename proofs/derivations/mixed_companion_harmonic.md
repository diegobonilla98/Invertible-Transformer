# A single inverse for two mixed companion harmonics

The [implementation](../../src/candidates/mixed_companion_harmonic.py) uses two mixed integer characters in a width-four aligned companion. It couples their amplitudes through a recovered phase difference. The resulting density has two independent frequency directions while the two coordinate phases, their common phase, and their relative phase all remain Haar marginally in the declared conditional experiment.

## Exact phase action

Write the companion as \(z_j=r_j e^{i\theta_j}\), \(j=1,2\), with both radii positive. Take distinct positive integer rows \(k_1=(m,n)\) and \(k_2=(p,q)\) of the same total \(L=m+n=p+q\). Put \(q_h=e^{ik_h\cdot\theta}\). The default rows are \((2,5)\) and \((3,4)\), so \(L=7\). The coefficients \(A_1,A_2\in\mathbb C\) can be arbitrary smooth functions of both radii, all recovered chart signatures and known positions, subject to \(|A_1|+|A_2|\le\varrho<1\). Set

\[
S=\overline A_1 q_1+\overline A_2 q_2,\qquad
\Delta=-2\arg(1+S),\qquad
z'_j=z_j e^{i\Delta/L}.
\]

Both positive radii are preserved and both planes rotate generically. The relative angle is invariant, so \(\omega=(k_2-k_1)\cdot\theta\) is recoverable. Writing \(C=A_1+A_2e^{-i\omega}\) gives \(S=\overline C q_1\) and

\[
q'_1=M_C(q_1)=\frac{q_1+C}{1+\overline C q_1},\qquad
q'_2=q_2e^{i\Delta}.
\]

The right-half-plane argument branch is smooth since \(\operatorname{Re}(1+S)\ge1-\varrho\). The identity

\[
1-\overline C q'_1=\frac{1-|C|^2}{1+\overline C q_1}
\]

shows that repeating the same operation with \((-A_1,-A_2)\) gives the opposite argument and undoes both physical rotations. In particular it works on every sheet of the finite angular covering without taking a root of a transformed character. The forward and inverse each use one argument and the same rotation on both planes.

At fixed radii write \(b=(1/L,1/L)\). The complete angular differential is \(I+bD_\theta\Delta\), including the derivative of \(C\) in the invariant phase. In the determinant lemma the derivative is contracted with \(b\). Since \(D_b\omega=0\) and \(D_b(k_1\cdot\theta)=1\), this reduces to the slope of the one conditional Möbius map, with \(\omega\) frozen. The full Cartesian logdet on one band is therefore

\[
\log|\det DF|=\log(1-|S|^2)-\log|1+S|^2 .
\]

The radial block is identity and the two polar volume factors cancel. Contextual coefficients of the radii do not add diagonal terms. In the aligned chart the companion action stays in the two normalized unit discs wherever it moves, so every old coordinate tail is zero there. Outside the two supported discs the action is identity. The old guard and all visible frame descriptors are recovered exactly. The companion action composes with the existing scalar stage and its normalizing logdet by the chain rule. Their inverse order is reversed. The inherited scalar stage may change radii or angular marginals before this phase step. The population claims below are conditional on the input law at this phase step.

## Guarded Cartesian map and adversary

Choose inner radii \(I_j\), outer radii \(R_j\), \(0<I_j<R_j\le1\), and \(\tau>0\). Let \(G_j(r^2)\) be a \(C^1\) plateau-and-collar function on squared radii, one up through \(I_j^2\) and zero at and above \(R_j^2\). The implemented \(G_j\) is smoothstep in the normalized squared radius. Define softened signed directions as \(v_j=z_j/\sqrt{\tau^2R_j^2+|z_j|^2}\), and use

\[
S=G_1G_2\left(\overline a_1 v_1^m v_2^n+
                \overline a_2 v_1^p v_2^q\right),\qquad
|a_1|+|a_2|\le\varrho.
\]

Here \(a_h\) are the bounded complex readouts prior to softening. For positive radii this equals the original formula with \(A_h=a_hG_1G_2\prod_j|v_j|^{k_{hj}}\). It is Cartesian at zero with no numerical division by a vanishing radius. All component exponents are at least two. As one plane tends to zero the correction to the other plane is \(O(r_j^2)\) and its Cartesian derivative is \(O(r_j)\), uniformly on bounded radii and bounded controller derivatives. Thus the map and inverse extend \(C^1\) by identity at the collapsed plane, with determinant one. At either outer radius the profile and first derivative vanish, preserving the same extension. The enclosing-box pre-mask affects only an identity region.

Let \(L_c\) bound the contribution to \(DS\) from differentiation of the bounded center readouts, including the recovered local gate or signature. For Euclidean center-tensor norms one can use \(\sqrt{2}\|D(a_1,a_2)\|\) since the two monomials have magnitudes at most one. At fixed finite support a derivative bound for \(S\) is

\[
\|D S\|\le L_c+
\varrho\!\left(\|D(G_1G_2)\|+
\max_{h=1,2}\sqrt{\sum_{j=1}^2\!\left(\frac{k_{hj}}{\tau R_j}\right)^2}\right).
\]

For the inequality, \(\|Dv_j\|\le1/(\tau R_j)\), \(|v_j|\le1\), and the independent plane derivatives combine in the Euclidean norm. The gradient of each smoothstep is bounded by \(3R_j/(R_j^2-I_j^2)\). The branch gives \(\|D\Delta\|\le2\|D S\|/(1-\varrho)\). The derivative norm of the physical map and inverse is at most \(1+2\sqrt{R_1^2+R_2^2}\|DS\|/[L(1-\varrho)]\). Across a bank of disjoint companions the same estimate uses the joint controller operator norm and otherwise direct sums of local blocks. Composing with an aligned chart requires its existing frame and contextual derivative bounds as well.

Softening matters. Set \(A_2=0\) and use a fixed \(A_1\ne0\) with raw unit phasors and no guard at small \(r_1\). At the character angle of maximal slope \(s=(1+|A_1|)/(1-|A_1|)\), the phase Jacobian in Cartesian tangent units is \(I+(s-1)(Rb)(k_1^{\mathsf T}R^{-1})\), where \(R=\operatorname{diag}(r_1,r_2)\). The rank-one correction has norm

\[
(s-1)\frac{\sqrt{r_1^2+r_2^2}}{L}
\sqrt{m^2/r_1^2+n^2/r_2^2}.
\]

Its norm grows linearly with \(r_2/r_1\), while the tangent Jacobian determinant is \(s\). Thus the condition number grows at least quadratically as \(r_1\downarrow0\) with \(r_2\) fixed. The raw point map need not even have a unique limit on the surviving plane. At small radius \(1.2\times10^{-6}\) the CPU witness obtained condition number \(1.09\times10^{10}\) without softening and \(1.0000073\) with it. These are deliberately different maps at this boundary, where the guarded amplitude vanishes.

## Exact density and likelihood obstructions

At fixed radii and signature, let the two input phases be Haar. The nonparallel integer rows induce a surjective torus homomorphism, so \((q_1,q_2)\) is jointly Haar, as is \((q_1,e^{i\omega})\). The output leaves \(\omega\) Haar. Conditional on it, \(q'_1\) has Poisson-kernel law with center \(C=A_1+A_2e^{-i\omega}\). Equivalently, relative to phase Haar, the normalized joint density at the output is

\[
p(\theta)=\frac{1-|X|^2}{|1-X|^2},\qquad
X=\overline A_1 e^{ik_1\cdot\theta}+\overline A_2 e^{ik_2\cdot\theta}.
\]

Its Fourier support in \((q_1,q_2)\) has no mixed-sign index. For integers \(a,b\ge0\), its moments are

\[
\mathbb E_p[q_1^a q_2^b]=\binom{a+b}{b}A_1^a A_2^b.
\]

The formula follows by conditioning on the invariant \(\omega\), expanding \(C(\omega)^{a+b}\), and taking the matching Fourier coefficient from \(e^{ib\omega}\). Indices of opposite signs give zero, and nonpositive indices follow by conjugation. Pullback to the physical phases allows only the corresponding nonnegative cone of integer sums of \(k_1,k_2\) and its negative. For the default rows every nonzero frequency with positive sign has \(0<k_x<k_y\). Thus both coordinate marginals and the ordinary common and relative angular marginals are exactly Haar. If both centers are nonzero, the two nonparallel frequencies \(k_1,k_2\) both appear.

Put \(J=D(p\|H)\), where \(H\) is uniform phase measure. A Poisson factor of center \(C\) gives \(-\log(1-|C|^2)\) relative entropy to Haar. Average over the invariant phase to obtain

\[
J=-\log\frac{c+\sqrt{c^2-4|A_1A_2|^2}}2,\qquad
c=1-|A_1|^2-|A_2|^2.
\]

Indeed \(1-|C|^2=c-2|A_1A_2|\cos(\omega-\varphi)\) for a fixed phase \(\varphi\). It factors into a positive constant \((c+\sqrt{c^2-4|A_1A_2|^2})/2\) times \(|1-te^{i(\omega-\varphi)}|^2\) with \(|t|<1\). The latter log has mean zero by its convergent Taylor series.

The stated Haar marginals imply three distinct separations:

1. If \(\log Q\) is a sum of integrable terms depending on each individual phase, the common phase, or the relative phase, its expectation under \(p\) equals that under \(H\). Thus \(D(p\|Q)=J+D(H\|Q)\), and \(J\) is the exact attainable floor. This includes any fixed-radius and fixed-signature stack of the existing \(K=(1,\pm1)\) independent quotient actions, even with arbitrary univariate diffeomorphisms on the two unchanged quotient roles or order-two lifts. The quotient law stays conditionally independent and these lifts commute with the finite kernel, preserving the uniform law on its sheets. Mixing these layouts with other phases, changing radii to depend on phases, or changing the signature conditions leaves the comparison class.
2. Any single-character density depending on \(e^{ik\cdot\theta}\) alone must make at least one of \(q_1,q_2\) Haar, because at least one row is linearly independent of \(k\). The target marginals of \(q_h\) are Poisson with centers \(A_h\). Data processing forces \(D(p\|Q)\ge\min(J_1,J_2)>0\) for two nonzero centers, with \(J_h=-\log(1-|A_h|^2)\). This uniform lower bound does not require the competing single-character model to be Poisson.
3. Independent heads on the same two mixed characters achieve the exact individual Poisson marginals but fail to reproduce their joint law. Against every product density on these characters, the optimal conditional gap is the mutual information \(J-J_1-J_2\). It is strictly positive, since the mixed moment is \(2A_1A_2\) where the product's is \(A_1A_2\). The supplied control uses the same four parameters and disk guards. It separately updates the characters by Möbius maps, and uses the constant real right inverse of \((k_1,k_2)\) to lift their shifts. It has the same general bounded-support regularity, with the lift norm appearing in its derivative bound.

These are fixed conditional distribution results, not image likelihood comparisons. A pure common rotation still preserves the relative phase as a state variable. It cannot change a different relative-phase marginal or learn arbitrary torus diffeomorphisms without mixing with other layouts.

The default two rows have the smallest common total giving a Haar sum marginal for arbitrary nonzero centers under the restriction that both exponents are at least two. Both rows must sit on the same strict side of the diagonal \(m=n\) to avoid a positive combination on the diagonal. Totals five and six provide at most one admissible row on either strict side. Total seven admits \((2,5),(3,4)\). With the equally valid rows \((2,5),(5,2)\), the frequency \((7,7)\) is visible in the sum marginal with moment \(2A_1A_2\). The default Haar claim is thus a statement about the chosen rows.

For any accepted equal-total row pair, a weaker obstruction still applies to an ordinary first- or second-order Möbius factor on the common angle. Its nonzero common-angle harmonics are multiples of \(d=L/\gcd(L,2)\ge3\), since a Fourier frequency \((s,s)\) in the positive cone must have \(2s\) an integer multiple of \(L\). After pulling to order \(h=1,2\), the common angle law is invariant under rotation by \(2\pi/(d/\gcd(d,h))\). For any phase law invariant under multiplication by the \(r\)-th roots of unity with \(r\ge2\), averaging the log of a Poisson density of center \(a\) over that group gives
\[
\log(1-|a|^2)-\frac2r\log|1-(\bar a z)^r|
\ \le\ \log(1-|a|^2)-\frac2r\log(1-|a|^r)\ \le\ 0.
\]
The last step uses \(1-|a|^r\ge(1-|a|^2)^{r/2}\). Thus the chosen order-one or order-two common-angle factor has no likelihood gain even when the marginal differs from Haar at higher order. The relative angle is still exactly Haar.

## Prior constructions and checkable scope

The existing [balanced hyperedge theorem](phase_graph_depth.md#balanced-hyperedges-realize-the-high-order-target) already covers a single integer character, and the [overlapping quotient construction](overlapping_character_heads.md) covers independent mixed-character heads. The density above is the real part of \((1+X)/(1-X)\), a classical polydisk Herglotz or Clark-type construction. Its one-sided Fourier constraint is therefore not a new measure family. Bickel, Cima and Sola's rational-inner Example 5.6 even uses equal-total monomials \((2,1),(1,2)\) in a related singular Clark-measure example. The comparison here concerns an explicit guarded same-angle inverse inside an aligned companion and the resulting matched conditional likelihood separations. It does not assert priority for conditional Möbius laws or multi-dimensional circular statistics. [Clark measures on polydiscs](https://link.springer.com/article/10.1007/s11785-024-01547-9) · [Bickel, Cima and Sola](https://arxiv.org/abs/2101.00508)

The FP64 CPU witness used two normalized radii \(0.63,0.73\) and center magnitudes \(0.2691,0.2634\). It found the predicted conditional Haar gap \(0.159789\) nats, matched-character product gap \(0.0127271\), and excluded coordinate/common/relative harmonics at magnitudes below \(1.84\times10^{-16}\). Both aligned Cartesian compositions and full Jacobian logdet audits agreed within \(3\times10^{-15}\). The check covers independent inputs, unequal guard radii, either vanished plane, both support seams and a huge inactive input. The public displacement clamps the supplied gate to the supported interval and bounds extreme requested softening by the numeric range of the state dtype. This protects both values and the reciprocal-root backward at the collapsed plane. The registered image settings use the interior of these bounds. [CPU runner](../../experiments/mixed_companion_harmonic_checks.py) · [Raw output](../../experiments/results/mixed_companion_harmonic_checks.json)
