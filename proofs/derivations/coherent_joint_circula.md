# Conditional angle dependence on a recoverable physical quotient

Let \(Q\) contain all physical pair means and detail radii on a fixed Haar matching. Work on a positive-radius compact set, where the \(m\) detail angles are defined. The conditional angular base is Haar product measure. A layer may change \(Q\) by an angle-independent bijection. The facts below allow every controller to depend on the complete quotient and on the fixed layout.

## Product restriction at fixed matching

Suppose every angular step at fixed input quotient has the form \(\theta_i'=f_{i,Q}(\theta_i)\). The output quotient recovers the sequence of intermediate quotients, so the stack is still coordinatewise on each fixed output fibre. Its conditional output angular density factors. With a target pair \(p\) conditional on the quotient and any fitted product \(q_1 q_2\),

\[
D(p\Vert q_1q_2)
=I_p(\theta_1;\theta_2)+D(p_1\Vert q_1)+D(p_2\Vert q_2).
\]

This follows by adding and subtracting \(\log(p_1p_2)\) inside the KL integral. The same lower bound applies to the full density of any larger sequence whose chosen pair is conditionally independent, by marginalization and the conditional KL chain rule. If the learned quotient density differs, that adds a nonnegative marginal term. Shifting the physical matching or conditioning later quotient updates on detail angles changes the assumptions of this result.

Consider the density relative to Haar product

\[
p(\theta_1,\theta_2\mid Q)=
\frac{\exp\{\kappa(Q)\cos(\theta_1-\theta_2-\mu(Q))\}}{I_0(\kappa(Q))}.
\]

Each angular marginal is exactly Haar at every \(Q\), by a change of variables in the other angle. The sharp product penalty is
\(\kappa I_1(\kappa)/I_0(\kappa)-\log I_0(\kappa)\), obtained by integrating the true log density. The latter is independent of \(\mu\) and increases strictly with \(\kappa>0\), since its derivative is \(\kappa\) times the variance of the centered cosine. This is a known class of circular copulas, or circulas. Here it isolates a conditional dependency that global quotient attention and strong singleton angular layers cannot express under the fixed chart assumptions. [Jones, Pewsey and Kato](https://www.ism.ac.jp/editsec/aism/pdf/art_10.1007_s10463-014-0493-6.pdf)

## Relative edges and equality of likelihood across angular splits

On one edge define \(\delta=\theta_1-\theta_2\), \(b=b(Q)\) with \(|b|<1\), and \(\gamma=2\arg(1+b e^{-i\delta})\). For any recoverable split \(0\le\lambda(Q)\le1\) set

\[
(\theta_1',\theta_2')=(\theta_1+\lambda\gamma,\ \theta_2-(1-\lambda)\gamma).
\]

The difference map is \(\exp(i\delta')=M_b(\exp(i\delta))\), regardless of the split. The inverse uses \(-b\) and the same split. In \((\delta,\theta_2)\) coordinates the derivative is triangular with diagonal \((M_b'(\delta),1)\). Polar area corrections cancel at fixed radii. All splits are equivariant to simultaneous rotations, so each output marginal stays Haar. On this base the exact normalized joint density is the same for every split and has the relative Poisson density
\[
k_b(\delta)=\frac{1-|b|^2}{|1-\bar b\,e^{i\delta}|^2}.
\]

The triangular split \(\lambda=1\) always preserves the second endpoint. It therefore pays at least the second endpoint's expected squared motion when trained to recover a different balanced map in Cartesian coordinates, even though its density can equal the balanced map's density pointwise. This separation is a difference between the supervised bijection and its output law. It does not imply a density advantage over a triangular conditioner on this target. Replacing the order-one circle map with a degree-one lift of an order-two Möbius map adds a harmonic degree of freedom without changing the argument about the split. The sweep of relative harmonics and supervised controls measures these two tasks independently. [Balanced Cartesian formula](edge.md) · [Executable controls](../../experiments/coherent_relative_circula.py)

## Fixed-quotient communication lower bound

Let \(G\) be the graph of allowed angular edges. Each layer uses a matching in \(G\) and may also use coordinatewise actions. Fix the output quotient of a \(D\)-layer stack so all intermediate quotients and edge parameters are fixed. Inductively, output angle \(i\) is a function only of input angles at graph distance at most \(D\) from \(i\). With independent input angles and \(d_G(i,j)>2D\), their input neighborhoods are disjoint, hence their output angles are conditionally independent. An independent conditional Haar pair with a nonuniform target relative law at \(i,j\) therefore incurs at least the product penalty above. Global readouts of \(Q\) do not change this graph bound. Nonlocal angular edges, an angle-mixing readout, or a changing chart fall outside the fixed-quotient theorem.

On one nearest-neighbor path with endpoints separated by \(d\), a nonzero target conditional angular dependency cannot be captured below \(\lceil d/2\rceil\) layers. This gives a reason to compare long-range matchings against added depth at the same compute budget. It is a necessary bound and gives no promise about the first feasible depth.
