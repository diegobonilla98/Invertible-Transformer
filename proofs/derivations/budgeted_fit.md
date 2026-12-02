# A log-distortion budget for a complete reversible sequence stack

## Theorem D1. Isometric recoverable actions are exact shears in the differential

Let \(T_g\) be a smooth action by Euclidean isometries on an open domain, let \(\pi\) be a smooth statistic invariant under every frozen action, and let \(g=a(\pi(x))\) be a smooth selector. Write \(P=D_x T_g(x)\) holding \(g\) fixed, \(U=P^{-1}D_z T_{a(z)}(x)\) at \(z=\pi(x)\), and \(V=D\pi(x)\). The [recoverable-action theorem](recoverable_actions.md) gives \(DF=P(I+UV)\). Differentiating \(\pi(T_{a(z)}(x))=\pi(x)\) with respect to the selector's statistic input gives \(D\pi(F(x))P U=0\). Differentiating the invariant identity holding \(g\) fixed gives \(D\pi(F(x))P=V\). Consequently \(VU=0\) and \(S=UV\) satisfies \(S^2=0\).

Since \(\operatorname{im}S\subseteq\ker S\), use an orthogonal decomposition into \(\ker S\) and its complement. In these coordinates the only potentially nonzero block of \(S\) maps the complement into the kernel. A singular value decomposition in those two spaces gives independent two-dimensional shears for its nonzero singular values \(s\) and identity on the remaining directions. The positive singular values in each shear block are

\[
\frac{\sqrt{s^2+4}+s}{2},\qquad \frac{\sqrt{s^2+4}-s}{2}.
\]

Thus \(\|DF(x)\|=\|(DF(x))^{-1}\|=\exp(\operatorname{arsinh}(\|S\|/2))\). The isometric frozen action contributes no singular-value factor. This is a pointwise conditioning identity which includes derivatives through the selector. It assumes full group-invariance of the statistic. Merely recovering it at the selected action is a weaker condition.

## Theorem D2. An explicit bound for paired kernel attention

Consider the [paired token rotation](paired_token_rotation.md). Each head applies to a pair state \(W\in\mathbb R^{2\times d}\), with \(\rho=\|W\|_F\) and descriptor \(a=\operatorname{diag}(W^\top W)/(1+\rho^2)\). The global descriptor concatenates head and pair coordinates. Optional positions are independent of the input. Its derivative has norm at most one. To see this, write \(U=W/\sqrt{1+\rho^2}\). The derivative of the normalized chart is bounded by \((1+\rho^2)^{-1/2}\), and taking the per-feature squared column lengths has derivative bounded by \(2\|U\|_F\). Their product is at most \(2\rho/(1+\rho^2)\le1\).

For a width-\(w\) head let \(q_i=1+\frac12\tanh p_i\), \(k_j=1+\frac12\tanh r_j\), \(v_j=\tanh t_j\). Write \(A_{ij}=\langle q_i,k_j\rangle/\sum_h\langle q_i,k_h\rangle\) with \(P\) total pairs. Each row sums to one and \(A_{ij}\le 3/P\), since for fixed \(q_i\) unnormalized score ratios are at most three. Set

\[
c=\frac53(4-2\sqrt3),\qquad L_{\rm att}=\sqrt{3+4c^2}.
\]

The log score's derivative with respect to either raw query or raw key has norm at most \(c/\sqrt w\). In fact \(q'/q\le4-2\sqrt3\). The coordinates \(r_\alpha=q_{i\alpha} k_{j\alpha}\) lie in \([1/4,9/4]\), and \(\|r\|_2/\|r\|_1\le 5/(3\sqrt w)\). For the latter bound, use \(r_\alpha^2\le(1/4+9/4)r_\alpha-(1/4)(9/4)\) and maximize the resulting ratio as a function of the coordinate mean.

For the attended vector \(o_i=\sum_j A_{ij}v_j\), its variation through a log score is the weighted sum of \((v_j-o_i)\) times the score variation. The weighted variance \(\sum_j A_{ij}\|v_j-o_i\|^2\le w\) and Cauchy–Schwarz bound its query contribution by \(c\|\delta p_i\|\). For the key contribution use \(c(\sum_j A_{ij}\|\delta r_j\|^2)^{1/2}\) and sum over query rows. The column bound gives a constant \(c\sqrt3\) for keys and \(\sqrt3\) for values. Combining these three terms gives \(L_{\rm att}\) times the Frobenius norm of the concatenated raw query, key, and value changes. The same constant works for concatenated heads. The linear projections and output readout with matrices \(W_p,W_o\) give the bound \(L_{\rm att}\|W_p\|_F\|W_o\|_F\) for the complete bounded contextual gain as a function of the descriptors. The bound is uniform in \(P\).

Set \(\theta_{eh}=\beta_h+\delta\, c_{eh}/\sqrt{1+\rho_{eh}^2}\), \(|c_{eh}|\le1\). In the frozen rotation coordinates the shear term sends a perturbation to \(JW_{eh}D\theta_{eh}\), with \(J\) the generator of planar rotations. Its contextual derivative has norm at most \(\delta L_{\rm att}\|W_p\|_F\|W_o\|_F\), since \(\rho/\sqrt{1+\rho^2}\le1\). The local damping derivative is bounded by \(\delta\max_\rho \rho^2/(1+\rho^2)^{3/2}=2\delta/(3\sqrt3)\). Let \(C=2/(3\sqrt3)+L_{\rm att}\sqrt{1+\|W_p\|_F^2}\sqrt{1+\|W_o\|_F^2}\). For a nonnegative layer budget \(b\), choosing \(\delta=2b/C\) yields \(\|S\|\le2b\). D1 gives Jacobian norms at most \(\exp(\operatorname{arsinh} b)\le e^b\) for both directions. The head rotations can still have arbitrary admitted base angles \(\beta_h\), including quarter-turn exchange. Near zero projections, the smooth normalizer depends only on the learned weight norms. It is the same in both directions.

The linear map bounds in this argument need only dominate spectral norms. A tighter smooth choice uses \(n_4(W)=(1+\operatorname{tr}[(W^\top W)^2])^{1/4}\) for each weight matrix. Then \(\|W\|_2\le n_4(W)\le\sqrt{1+\|W\|_F^2}\), by the singular-value representation and \(\sum_i s_i^4\le(\sum_i s_i^2)^2\). It preserves the same certificate and enlarges the admitted context amplitude for fixed weights. Its additional Gram arithmetic concerns small weight matrices and is independent of sequence length.

## Theorem D3. Uniform control of the full stack

In a feature shell use a pointwise feature Cayley rotation, affine log scales in \([-a,a]\), shifts, and a pointwise [integrated quadratic derivative table](grouped_quadratic_fibre.md) with scalar deviation at most \(1-e^{-s}\) for nonnegative budgets \(a,s\). Positivity and the identity tails provide the explicit scalar inverse. The derivatives lie between \(e^{-s}\) and \(2-e^{-s}\le e^s\). The feature map and inverse therefore have Jacobian norms bounded by \(e^{a+s}\). Its pointwise rotation contributes zero logdet, the learned affine scale contributes \(N\sum_j\sigma_j\), and the quadratic table contributes the sum of scalar log slopes. Paired rotations contribute zero logdet, even with global context.

For arbitrary finite depth \(L\) with \(\sum_{\ell=1}^{L}(a_\ell+s_\ell+b_\ell)\le T\), the entire forward and inverse have Jacobian norms at most \(e^T\). The stack is globally bi-Lipschitz with these forward and inverse constants by integration on straight segments in their respective full Cartesian domains. Every Jacobian condition number is bounded by \(e^{2T}\) uniformly in sequence length, depth, admitted weights and state. No activation cache or root solve is used. At fixed feature and attention widths, sequence arithmetic is linear per layer, including the exact logdet. The network remains parallel within layers. The implementation allocates equal shares of total \(T\) across the three operations in every layer.

The volume logdet obeys \(|\log|\det DF||\le ND\sum_\ell(a_\ell+s_\ell)\). Restricting this budget also restricts how much local Gaussian likelihood can change. Moreover, normalizing the weights dampens the learned context, increasingly so at tight budgets or large depth. The bound alone gives no practical density guarantee. FP64 full-Jacobian tests for six untrained stacks matched logdet to \(2.56\cdot10^{-15}\), with maximum sampled condition 1.58. At depth 64 the measured two-sided FP32 state error was below \(10^{-5}\), while BF16 storage gave relative errors near 0.17. These numerical results concern the specific moderate random weights and state fixtures. Real-arithmetic derivative control does not eliminate accumulated rounding. [Executable checks](../../experiments/budgeted_fit_checks.py) · [Raw results](../../experiments/results/budgeted_fit_checks.json)

## Theorem D4. A fixed absolute distortion budget limits density approximation

Let \(G\colon\mathbb R^m\to\mathbb R^m\) be any \(L_g\)-Lipschitz generative direction and \(Z\) a standard Gaussian. Every unit projection \(\langle u,G(Z)\rangle\) has variance at most \(L_g^2\) by the Gaussian Poincaré inequality and the derivative norm bound for Lipschitz maps. Chebyshev gives probability at least \(3/4\) in the length-\(4L_g\) interval about its mean. A centered Gaussian with standard deviation \(4L_g\) has probability at most \(1/\sqrt{2\pi}\) in any interval of that length, from its maximum density. Hence

\[
d_{\rm TV}\big(\mathcal L(G(Z)),\,\mathcal N(0,16L_g^2 I_m)\big)
\ \ge\ \tfrac34-\tfrac1{\sqrt{2\pi}}\ > 0.35 .
\]

Indeed the one-dimensional interval is a cylinder event in the full space. The statement applies to every model with inverse Lipschitz constant uniformly bounded by \(L_g\), even as depth grows. In D3 use \(L_g=e^T\). The conclusion concerns a fixed base and a fixed absolute inverse slope bound. A condition-number bound alone allows scalar dilations of arbitrarily large constant slope, and a learned base scale changes this class. [Gaussian Poincaré inequality](https://www.math.univ-toulouse.fr/~ledoux/Poincare.pdf#page=10)
