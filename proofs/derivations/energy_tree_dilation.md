# Compact centered dilation for energy-tree splits

[Implementation](../../src/candidates/energy_tree_dilation.py) · [CPU audit](../../experiments/energy_tree_dilation_checks.py) · [Results](../../experiments/results/energy_tree_dilation_checks.json)

## Scalar formula and regularity

On \(|s|<1\) let \(v=q(s)=s/(1-s^2)\) and \(H(s)=\sinh(q(s))\). The normalized split map is

\[
D_\tau(s)=q^{-1}\big(\operatorname{arsinh}(e^\tau\sinh v)\big),\qquad
q^{-1}(z)=\frac{2z}{1+\sqrt{1+4z^2}}.
\]

Extend by identity for \(|s|\ge1\). This is a one-parameter group with inverse \(D_{-\tau}\) because \(H\) is a diffeomorphism onto \(\mathbb R\) and the multiplication of its coordinate is positive. Its center and all signs are invariant. If \(v'=\operatorname{arsinh}(e^\tau\sinh v)\), \(d=\sqrt{1+4v^2}\), and \(d'=\sqrt{1+4v'^2}\), then

\[
\log D_\tau'(s)=\tau+\log\cosh v-\log\cosh v'+\log\frac{d(1+d)}{d'(1+d')}.
\]

Here \((q^{-1})'(v)=2/[d(1+d)]\), so the identity applies through the center, where \(D_\tau'(0)=e^\tau\). The scalar logdet is zero outside and at the endpoints.

The transformation is the exact time map of the vector field

\[
V(s)=\frac{\tanh(q(s))}{q'(s)}
=\tanh(q(s))\frac{(1-s^2)^2}{1+s^2}
\]

on the interval, extended by zero. This field is \(C^1\) globally and its derivative is zero at both endpoints. In particular \(D_\tau\) is \(C^1\). At \(s=1-\epsilon\), \(V(s)=2\epsilon^2+O(\epsilon^3)\), and the opposite endpoint has the negative coefficient. Equivalently \(v'=v+\tau\) up to a correction analytic in \(e^{-2v}\) that vanishes at zero and is flat in \(\epsilon\). The inverse chart is smooth in \(1/v\) near each endpoint, so \(D_\tau=s+2\tau\epsilon^2+O(\epsilon^3)\) is the interior Taylor expansion. The right endpoint's interior second derivative is \(4\tau\), while the exterior second derivative vanishes. The left has the opposite interior limit. Thus the real map fails to be \(C^2\) at both endpoints for any nonzero time. In the tree model, the time derivatives of a Cartesian map term vanish at an approached endpoint because \(\partial_\tau D_\tau(s)=V(D_\tau(s))=O(\epsilon^2)\) uniformly on bounded time intervals.

## Sharp scalar slope cap

For \(v\ge0\), set \(z=\tanh v\) and

\[
R(v)=\frac{4v}{1+4v^2}+\frac{4v}{\sqrt{1+4v^2}(1+\sqrt{1+4v^2})}.
\]

Differentiation gives \(V'(s)=1-z^2-R(v)z\), which is at most one. For the lower bound it suffices to prove \(z^2+R(v)z\le2\). The first term of \(R\) is at most one by \((2v-1)^2\ge0\). Writing \(d=\sqrt{1+4v^2}\), its second term is \(2\sqrt{(d-1)/(d+1)}/d\le\sqrt{2(d-1)}/d\le1/\sqrt2\), using \((d-2)^2\ge0\). Both terms decrease for \(v\ge1\); for the second this follows from logarithmic derivative \(1/(d^2-1)-1/d<0\). The following rational upper bounds on \((z,R)\) therefore hold on successive intervals:

- \([0,1]\) uses \((7/9,7/4)\).
- \([1,5/4]\) uses \((6/7,7/5)\).
- \([5/4,3/2]\) uses \((10/11,5/4)\).
- \([3/2,2]\) uses \((29/30,16/15)\).
- \([2,\infty)\) uses \((1,1)\), since \(R(v)\le2/v\).

In the middle intervals the \(R\) bounds follow by substituting the left endpoint. For example \(R(3/2)<3/5+6/13<16/15\). The \(z\) bounds follow from \(e<11/4\) and \(\tanh v=(e^{2v}-1)/(e^{2v}+1)\). Substituting each pair gives \(z^2+Rz\le2\). The derivative is even, giving \(|V'|\le1\) on all of \(\mathbb R\), with equality at the center. The variational equation of the scalar flow now proves

\[
e^{-|\tau|}\le D_\tau'(s)\le e^{|\tau|}.
\]

These bilateral bounds are sharp across the class \(|\tau|\le T\), by evaluating at \(s=0\) with times \(\pm T\). The centered dilation can expand a split midpoint by any desired finite factor via its time. It preserves the half interval and hence cannot move probability mass past the midpoint at fixed table.

## Energy-tree lift and ambient conditioning

Use the invariant tree guards, root and split coordinates, directional descriptors, layouts and readout of [energy-tree transport](energy_tree.md). For each active scalar coordinate the new table gives a single raw value \(b\) and time \(\tau=T G\tanh b\), where \(G\) is its path guard and \(T\) is `time_limit`. This preserves every active interval and all guards. The inverse recomputes the tables and uses \(-\tau\). Each edited coordinate contributes the scalar logdet above and the existing radial or beta-coordinate volume ratios. The proof of the triangular coordinate Jacobian is unchanged because all clocks are constant along every active radial column. Unchanged subtree directions and the guarded Cartesian extension handle zero subtrees. There is no spline knot search in either direction.

The Cartesian conditioning includes dependence on the tree geometry and learned clocks. To state an explicit bound, let \(K\) be group size, \(m=KD\), \(\mathcal A\) the active split depths, \(a\) the share cutoff, and \(\alpha\) the smaller branch-guard threshold. Let \((a_0,b_0)\) be the root support and \((a_r,b_r)\) its inner spline-equivalent moving interval. Write \(h=\tfrac12-a\), \(h_r=\tfrac12(b_r-a_r)\), \(I_r\) for the root-motion indicator, and \(L_\tau\) for an operator-norm bound on the array of all clocks in Cartesian coordinates. The existing per-group guard and descriptor bounds and the length-independent attention derivative give \(L_\tau\le T(L_G+L_{\rm table}L_{\rm descriptor})\), independent of sequence length for fixed \(K,D\) and model width.

Let \(\ell_i\) be the log of the net scaling of token \(i\). The derivative of \(\log(t'/t)\) on an active share with fixed time is bounded by \((e^T+1)/a\), and its time derivative by \(h/a\), since \(|V|\le1\). The complementary share has the same bounds. The gradient of a share on a subtree of energy \(E_v\) has norm \(2\sqrt{t_v(1-t_v)/E_v}\). Its active support entails \(E_v\ge m a_0^2 \alpha^j\) at depth \(j\), because its guarded ancestors each have weight at least \(\alpha\). Subtrees at one depth are disjoint, giving the same operator-norm bound across the entire level. The root RMS derivative has norm \(1/\sqrt m\). Repetition of the branch log scales over their leaves, including a factor of one half for energy-to-amplitude scaling, gives

\[
L_\ell := I_r\frac{\sqrt K}{a_r}\left(\frac{e^T+1}{\sqrt m}+h_rL_\tau\right)
+\sum_{j\in\mathcal A}\frac{\sqrt{K/2^j}}{2a}
\left(\frac{e^T+1}{\sqrt m\,a_0\,\alpha^{j/2}}+hL_\tau\right)
\quad\text{with}\quad\|D\ell\|\le L_\ell.
\]

The ratios \(r'/r\) and \(t'/t\) and the complementary share ratio lie between \(e^{-T}\) and \(e^T\) by integrating the scalar derivative from a fixed zero endpoint. Hence the direct scale is at most \(e^{(I_r+|\mathcal A|/2)T}\). Differentiating \(y_i=e^{\ell_i}x_i\) adds a term weighted by \(\|y_i\|\). In every modified group this is at most \(\sqrt m\,b_0\), and the log-scale rows have zero derivatives outside the root support. Both directions therefore satisfy the global bounds

\[
\|DF\|,\ \|D(F^{-1})\|\le e^{(I_r+|\mathcal A|/2)T}+\sqrt m\,b_0 L_\ell,
\]

and the square of this quantity bounds the condition number. The resulting bounds can grow with depth and can be large when \(T\) or a guard ratio is extreme. The sharp scalar slope cap does not by itself certify a small conditioning constant for the Cartesian model.

## Stable evaluation and scope

Direct \(\sinh v\) overflows close to the fixed endpoints. For \(a=|v|\) in the tail, form \(S=e^{-a}\sinh a=\tfrac12(1-e^{-2a})\), \(S'=e^\tau S\), and \(C'=\operatorname{hypot}(e^{-a},S')\). Then \(|v'|-a=\log(S'+C')\), evaluated near zero time with `log1p` and the exact difference formula \(S'+C'-1=(S'-S)[1+(S'+S)/(C'+1-S)]\). Strong compression near the center uses direct `asinh` on a bounded exponential argument. The difference of the two log coshes uses a stable centered formula or its scaled tail expression. For \(h(v)=\operatorname{hypot}(v,1/2)\), the inverse-chart displacement is

\[
q^{-1}(v')-q^{-1}(v)=\frac{v'-v}{(h(v)+1/2)(h(v')+1/2)(1+q^{-1}(v)q^{-1}(v'))},
\]

which avoids cancellation near the fixed endpoints. The log ratio of \(q'\) uses `log1p` applied to the stable difference of the two chart norms. The center is evaluated with signed arguments, so its derivative is correct at zero. The execution cap of 16 bounds intermediate exponentials, and the layer promotes internal arithmetic to FP64 when the configured cap exceeds 8. Output dtype casts still lose information when the inverse amplifies high-compression rounding, especially when normalized splits are recovered as differences of child energies near equality.

Conjugating a simple action by a scalar chart is established. Sinh/arsinh bijections and analytic conjugation families have previous uses in statistics and normalizing flows. The scoped result here is the compactly extended centered dilation on the recoverable tree, its sharp scalar derivative estimate, and its numerical implementation. [Jones and Pewsey, sinh-arcsinh distributions](https://oro.open.ac.uk/22510/1/sinhasinh.pdf) · [Gerdes and Cheng, analytic bijections](https://arxiv.org/html/2601.10774v1)

## Independent numerical checks

A 75-digit scalar reference checks both derivatives, times through \(\pm16\), and points within \(2^{-52}\) of an endpoint. Maximum FP64 differences were \(1.12\times10^{-16}\) in state and \(3.11\times10^{-15}\) in logdet. A dense grid verified the group law, the exact center slope, the identity boundary derivatives, and the approach to the stated quadratic boundary displacement. The separate contextual 128-token fixture exercised the full \(256\times256\) Cartesian Jacobian with dormant zero leaves and gave determinant agreement within \(1.25\times10^{-14}\). Its singular values ranged from 0.4868 to 1.4645 and both round trips agreed within \(4.45\times10^{-16}\). [Runner](../../experiments/energy_tree_dilation_checks.py) · [Raw JSON](../../experiments/results/energy_tree_dilation_checks.json)

In a different 128-token stress fixture, the cap of four produced scalar times of approximately \(\pm 2.764\), FP32 reconstruction error \(4.53\times10^{-6}\), and BF16 reconstruction error 0.0469. The cap of 16 at actual times of approximately \(\pm11.057\) gave FP32 error 0.00256 and BF16 error 2.22 despite FP64 internal evaluation. These values expose the sensitivity of the high-strength Cartesian inverse to output quantization. The measured tests concern mathematical and numerical behavior without trained likelihood or GPU timing. [Raw JSON](../../experiments/results/energy_tree_dilation_checks.json)
