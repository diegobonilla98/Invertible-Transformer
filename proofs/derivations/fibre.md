# Gram-conditioned fibre motion

The implementation in `src/candidates/fibre.py` combines a positional Cayley map conditioned on recoverable Gram statistics with an algebraic radial map. Both are defined on all of `R^(N×D)` for every positive integer N and D.

## F1. Invariant-conditioned linear group actions

Let a matrix Lie group G act linearly on a finite-dimensional real vector space V via a smooth representation T. Assume a C¹ statistic `ρ: V → R^k` satisfies `ρ(T_g x) = ρ(x)` for every g and x. Let `a: R^k → G` be C¹. Define `F(x) = T_{a(ρ(x))} x`. Then

\[
F^{-1}(y)=T_{a(\rho(y))^{-1}}y,
\qquad
\det DF_x=\det T_{a(\rho(x))}.
\]

In particular, if the action is unimodular, the full Jacobian determinant is one. The assertion includes points at which the rank of the statistic drops.

For the inverse, `ρ(F(x)) = ρ(x)` follows from group invariance. Applying the same identity to the proposed inverse gives both compositions. For the derivative, put `A = Dρ_x` and define the linear map `B: R^k → V` by `B h = T_{a(ρ(x))}^{−1} D(T ∘ a)_{ρ(x)}[h] x`. Then

\[
DF_x=T_{a(\rho(x))}(I+BA).
\]

The range of B consists of vectors tangent to the group orbit through x because the derivative inside its definition is from a curve in the group translated to the identity. Differentiating invariance along each such curve yields `AB = 0`. Thus `(BA)^2 = 0`, `det(I+BA) = 1` and `(I+BA)^(−1) = I−BA`. This calculation accounts for the dependence of the matrix on the input. It applies without requiring a smooth quotient manifold or a local coordinate section.

For the left action `T_Q X = QX` of `SO(N)` on matrices, `det T_Q = (det Q)^D = 1`. Every entry of `XᵀX` is invariant. Thus any smooth function of this Gram matrix may condition the left action without affecting the full Jacobian determinant. Having only `ρ(F(x)) = ρ(x)` at a single final step would justify the inverse if the relevant reverse identity holds too, but the proof of the determinant uses infinitesimal orbit invariance.

## F2. Gram-conditioned positional Cayley motion

Let `s = ||X||_F²`, `C(X) = XᵀX/(1+s)`, and let `p_0,…,p_H ∈ R^D` be learned probes with norm at most one. Define `ρ_h(X) = p_hᵀC(X)p_h`. Let `U ∈ R^(N×2H)` be a learned positional dictionary with spectral norm at most one. For each h let `J = [[0,−1],[1,0]]` and define

\[
B(X)=\operatorname{diag}\big(\beta_1(X)J,\ldots,\beta_H(X)J\big),\qquad
K(X)=U B(X) U^T,\qquad
\beta_h(X)=\gamma\tanh(g_h\rho_h(X)+b_h)
\]

with `0 ≤ γ < 1` and `|g_h| ≤ 2`. Put `Q(X) = (I+K(X))(I−K(X))^(−1)` and `R(X) = Q(X)X`. Since K is skew, `Q ∈ SO(N)`, and the probes are unchanged by R. Therefore `R^(−1)(Y) = Q(Y)ᵀY` and `log |det DR| = 0` by F1. Inverse computation negates all gates together. Independently applying and reversing each Cayley map would describe a different layer when their generators do not commute.

For `W = (I−B UᵀU)^(−1) B UᵀX`, direct multiplication shows

\[
R(X) = X + 2 U W.
\]

Indeed, `(I−UBUᵀ)(X+UW) = X` by the defining equation for W, and `Q = 2(I−K)^(−1)−I`. The compact system is nonsingular since `||B UᵀU||₂ ≤ γ < 1`. Its condition number is bounded by `(1+γ)/(1−γ)`. This holds when U or X is rank deficient. The compact system uses a direct linear solve of dimension 2H with D right-hand sides and no inversion of B.

Writing `E(X)=X/sqrt(1+s)`, its derivative has operator norm at most `(1+s)^(−1/2)` because `DE_X = (1+s)^(−1/2)(I−xxᵀ/(1+s))` in vectorized coordinates. It follows that `||Dρ_h|| ≤ 2 sqrt(s)/(1+s)`, `||DK|| ≤ 4γ sqrt(s)/(1+s)` and `||DQ|| ≤ 2 ||DK||` since `||(I−K)^(−1)||₂ ≤ 1`. Hence R and its inverse each have global Lipschitz constant bounded by `1+8γ`. The bound holds without constraining input magnitude. A composition can still accumulate distortion.

The implementation generates U at each N from a constant column, a centered normalized position column, and sine and cosine harmonics. A learned dense matrix mixes these columns before normalization. The rank may drop at small N without invalidating the solve. For fixed N, compatible relabeling of X and the rows of U commutes with the map. The ordered implementation fixes the position attached to each row and is deliberately sensitive to changing the input order.

## F3. Algebraic contextual radial warp

Pick a symmetric `W_f ∈ R^(D×D)` with `||W_f||₂ ≤ η < 1`. Put `p(X)=tr(W_f XᵀX)`, `q(X)=p(X)/(1+s)` and

\[
S(X)=a(X)X,\qquad a(X)=\sqrt{1+q(X)}.
\]

The code uses `W_f = η tanh(w) p_0 p_0ᵀ`. Along a fixed ray, `p(X)=c s` for constant `|c| ≤ η`. The squared output radius obeys

\[
s' = s + \frac{c s^2}{1+s},
\qquad
\frac{d s'}{d s} = 1+c\frac{s(s+2)}{(1+s)^2}\ge 1-\eta .
\]

This maps each closed ray bijectively and orientation preservingly onto itself. The origin is a fixed point and the formula for S is smooth there. With vectorized input x, `DS = aI+x(∇a)ᵀ`. Using the rank-one determinant identity and `Dq_X[X] = 2p/(1+s)^2` gives

\[
\log|\det DS_X|
=\frac{ND}{2}\log(1+q)
+\log\!\left(1+\frac{q}{(1+s)(1+q)}\right).
\]

Both factors of the determinant are positive. The implicit function theorem now gives smoothness of the already established global inverse, including at the origin.

For a direct inverse, set `Y = S(X)`, `s' = ||Y||_F²`, `p'=tr(W_f YᵀY)` and `X = sqrt(u)Y`. The relation between scales is equivalent to

\[
(s'+p')u^2+(1-s')u-1=0.
\]

Normalize coefficients by `1+s'` and write `d=1/(1+s')`, `t=s'/(1+s')`, `q'=p'/(1+s')`. The discriminant simplifies to `Δ=1+4dq' ≥ 1−η` since `|q'| ≤ η t` and `4dt ≤ 1`. Use the positive branch

\[
 u =
 \begin{cases}
 2d/(d-t+\sqrt\Delta), &d\ge t,\\
 (\sqrt\Delta-d+t)/(2(t+q')), &d<t.
 \end{cases}
\]

Both branches handle the respective signs without subtractive cancellation, and the first gives u=1 at the origin. After inversion, `q=u q'/(d+u t)` and `1/(1+s)=d/(d+u t)`. The inverse log determinant is the negative of the forward formula using these recovered quantities.

For conditioning, differentiating q with `E=X/sqrt(1+s)` gives `||Dq_X|| ≤ 2η sqrt(s)/(1+s)`. Consequently `||DS|| ≤ sqrt(1+η)+η/sqrt(1−η)`. The radial derivative of the output radius is `a + Da_X[X] = (d s'/d s)/a ≥ (1−η)/sqrt(1+η)`. Using the rank-one inverse formula now gives `||DS^(−1)|| ≤ (1−η)^(−1/2)+η sqrt(1+η)/(1−η)^2`. These spectral-norm bounds imply global forward and inverse Lipschitz bounds on the full Euclidean space.

## F4. Combined transform and cost

The candidate is `F = R ∘ S`. The inverse first applies `R^(−1)` and then `S^(−1)`. The rotation preserves all Gram entries of its input, so it leaves the quadratic equation for the inverse scale unchanged. The log determinant is that of S alone. The gates in the forward pass use `ρ_h(S(X)) = a² (1+s) ρ_h(X)/(1+a²s)`. This saves a separate pass over X. No fixed subset of tokens or features must stay unchanged.

With `k = 2H`, the dictionary costs `O(N k²)` to construct and form its small Gram matrix. Projections and the final low-rank update cost `O(N D k)`. The compact solve costs `O(k³+k²D)`. Radial quantities and log determinants use the same probe summary and require `O(ND)` additional work. Working storage per sample is `O(ND+Nk+Dk+k²)`, with the dictionary shared across the batch. The complexity is linear in N at fixed D and H, and similar in both directions. The implementation uses FP32 internal arithmetic for FP16 or BF16 input and rounds the returned sequence back to the original dtype. Analytic identity and floating-point round-trip accuracy are separate claims.

## F5. Contextual interactions and obstructions

With suitable parameters, the compact rotation moves values between all token pairs in a single noncausal layer. As a witness, take one dictionary plane spanned by the constant and centered position vectors. Its skew kernel has a nonzero entry for every distinct pair of positions, and for a fixed finite N the off-diagonal entries of its Cayley map are nonzero at sufficiently small nonzero gate. Changing the probe energy of a different token changes the gate for generic input. More explicitly, for `D > H+2` choose a nonzero v orthogonal to the input row `X_j` and all probes. An infinitesimal perturbation `e_j vᵀ` has zero directional derivative through every gate and the radial scale. Its output at token i changes by `aQ_{ij}vᵀ`. Complementary perturbations can affect both the gates and values. With multiple overlapping dictionary planes the skew generators may fail to commute, and independent probes can condition them differently. For example, the planes generated by `e₁ ∧ e₂` and `e₂ ∧ e₃` have a nonzero commutator. This shows distinct head effects are possible. The implemented gates depend on global quadratic summaries and the positional kernel can only vary in the dictionary span, so content-specific query–key selectivity and empirical specialization remain open.

Every combined layer preserves `XᵀX/||X||_F²` off the origin. Consequently, any depth of these layers alone preserves that shape statistic, rank, and the right nullspace. If U is fixed, R is also the identity on the token component in the orthogonal complement of its column span, where the full F acts only by a shared scalar. When all layers use the same bounded positional basis size, varying only the learned mixing matrices does not enlarge the span of the basis. Pointwise nonlinear blocks and learned position-dependent translations can break these invariants and need separate expressivity analysis.

For a sharper obstruction, consider any continuous pooled-Gram left rotation `F(X)=Q(XᵀX)X` with Q orthogonal. Suppose it is permutation-equivariant for every X. Fix a nonzero feasible Gram matrix C and an X with that Gram matrix. For every other input in the orbit `{OX: O∈O(N)}`, equivariance implies `(Q(C)P−P Q(C))OX=0` for each permutation P. A nonzero column of X ranges over a sphere under O(N), whose span is all token space. Hence Q(C) commutes with all permutations, which forces constant diagonals and constant off-diagonals since those index pairs are permutation orbits. It follows that `Q(C)=aI+b 11ᵀ`. Its eigenvalues on the constant direction and its orthogonal complement are signs, giving a finite set. Along every ray of feasible Gram matrices, continuity makes Q constant, with the value at zero selecting the sign pair. A continuous Cayley component containing identity can therefore provide no nontrivial such permutation-equivariant rotation. Permuting positional labels jointly, or using a covariant generator computed from X as in the original seed, removes this restriction.

## Prior work and verification status

Pooled-conditional group actions and the nilpotent factor argument are mathematical tools. The independent contribution would need precise literature comparison and empirical evidence. [Gerdes et al., ICML 2026](https://proceedings.mlr.press/v306/gerdes26a.html) already study analytic radial flows with angular dependence, and [Goliński, Lezcano-Casado and Rainforth, 2019](https://invertibleworkshop.github.io/INNF_2019/accepted_papers/pdfs/INNF_2019_paper_30.pdf) use Cayley maps to parameterize orthogonal transforms in flows. The specific bounded Gram-conditioned positional mechanism, joint low-rank noncommuting heads, rank-agnostic full-Jacobian argument and pooled permutation obstruction are the narrower objects to evaluate. Claims here have conventional mathematical proofs. No proof assistant verification has been completed.
