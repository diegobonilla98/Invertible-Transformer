# Sign reachability with complementary signed fibres

## Two-role endpoint theorem

Let `p=(x,z)∈ℝᴺ×ℝᴺ`, `H_t(s)=asinh(exp(t)sinh(s))`, `g(z)=λ tanh(z)` and `h(x)=μ tanh(x)`. The first role `A_c` preserves `u=H_{−g(z)}(x)` and adds `c` to `z`. The swapped role `B_d` preserves `v=H_{−h(x)}(z)` and adds `d` to `x`. Take shifts `c,d∈ℝᴺ` that can be chosen independently per token. Both applications and inverses use scalar closed forms without solving any equations.

**Theorem.** For `|λ|,|μ|≤2` and any endpoints `p,q`, there is a unique pair of shifts such that `B_d(A_c(p))=q`. In particular every choice of finite endpoint signs is reachable in two steps in this mathematical family.

**Proof.** The joint chart `(x,z)↦(u,v)` is a global diffeomorphism. Its row-normalized determinant is at least `11/27` at each token and it is a bounded perturbation of the identity, as proved for the [signed fibre layer](signed_fibre_transport.md). The intermediate state `r` is therefore the unique point with `u(r)=u(p)` and `v(r)=v(q)`. In the first role, the unique translation reaching `r` is `c=r_z−p_z`. In the second it is `d=q_x−r_x`.

There is a uniformly convergent way to compute those controls for endpoint experiments. For nonzero labels, set `α=log|sinh u(p)|` and `β=log|sinh v(q)|`. In each token write `s=log|sinh r_x|` and `t=log|sinh r_z|`. Let `k_σ(w)=σ sqrt(sigmoid(2w))`, where `σ` is the appropriate label sign. Then

```text
t = β + μ k_sign(u)(s)
s = α + λ k_sign(v)(t).
```

The derivative of the first sigmoid square root in log-sinh variables has supremum `2/(3√3)`, since its magnitude is `|tanh r_x sech² r_x|`. Composing the two equations is a contraction with factor `4|λμ|/27≤16/27`. Starting at `s=α` gives log-coordinate error at most `|λ|(4|λμ|/27)^m` after `m` compositions. Cartesian conversion has derivative of magnitude at most one with respect to the log coordinate. A zero label forces that coordinate to zero, and the other chart equation directly gives the remaining bridge coordinate. The iterations belong only to endpoint control selection. A layer with trained or specified controls uses its closed-form forward and inverse.

The endpoint theorem concerns which parameterized maps can send one specified point to another. It allows a separate vector of constants for each endpoint pair. Broadcast-only shared layers cannot in general move coincident tokens to different selected endpoints. The theorem does not show simultaneous interpolation of arbitrary paired examples by a fixed network.

## Conditioning and caps

The single-token Jacobian of `A_c` is triangular:

```text
Δ = g(z+c)−g(z)
DA_c = [[∂_x H_Δ(x), tanh(H_Δ(x)) (g'(z+c)−g'(z))],
        [0,            1                                    ]].
```

Its diagonal lies in `[exp(−2|λ|), exp(2|λ|)]`, and the off-diagonal has magnitude at most `|λ|`, because `g'` lies in an interval of length `|λ|`. Thus both `A_c` and `A_c⁻¹=A_{−c}` have Euclidean operator norm of their Jacobian bounded by `K_λ=exp(2|λ|)+|λ|`, uniformly in the input, shift magnitude and sequence length. The same holds for `B_d` with `μ`. A stack with `A,B` layers has forward and backward bounds `K_λK_μ`. Its exact log-determinant adds the two chart slopes. Constant biases of any finite size can therefore be admitted without worsening this real-arithmetic estimate. Float32 can still lose information when translating small values by huge biases. In the audit, adding and subtracting `10⁸` to a raw active coordinate of one loses that coordinate's unit value.

With finite cap `|c_i|,|d_i|≤C` and `a=max(|λ|,|μ|)<1`, every `q` with `‖q−p‖∞≤(1−a)C` is reachable from `p` in two mathematical shifts. Indeed `|d_i|≤|q_{x,i}−p_{x,i}|+|λ||c_i|` and `|c_i|≤|q_{z,i}−p_{z,i}|+|μ||d_i|` because both `H_t` in its time and `tanh` are one-Lipschitz. Taking the maximum over controls proves the bound. For the default gauge of 0.65 this guarantees a radius of `0.35C`. The implemented tanh readout attains the open cap.

At arbitrary endpoint distances, the group identities `A_cA_{c'}=A_{c+c'}` and `B_dB_{d'}=B_{d+d'}` allow one to split either unrestricted bridge control into sufficiently many identical shifts that each fit the cap. This produces a finite stack representing exactly the original two-role macro map. Its real conditioning bound is unchanged. For endpoint pairs in a prescribed compact box, the required depth is bounded uniformly in sequence length because `‖c‖∞≤‖q_z−p_z‖∞+2|μ|` and `‖d‖∞≤‖q_x−p_x‖∞+2|λ|`. This construction also lets cap-one broadcast modules attain the `(0.9,0.8)` Gaussian sign example below with three layers by splitting the larger shift in two. Repeated same-role steps implement one larger shift, and identity layers can separate them if the scaffold fixes alternating roles.

Caps exclude some endpoints even for short stacks. With `λ=μ=0.65`, `C=1`, and start `(0,0)`, the order `A,B` can attain final `z` at most `H_{μ tanh C}(C)=1.4109577`. The order `B,A` can attain final `z` at most `C`. The three shifts `A_0.9,B_0.7,A_0.9` reach `(0.7546332,2.1060569)`, which neither two-layer order can reach. The unique `A,B` bridge for this endpoint requires shift `c=1.7097680`.

There is also a sharp sign-flip threshold for the two constant-shift roles. For a first-channel magnitude `|x|`, the maximum possible contraction in role `A_c` under `|c|≤C` uses time `−D` where `D=2|λ| tanh(C/2)`. The bound follows from maximizing the absolute tanh difference over the initial active value, with its midpoint at zero. Role `B_d` can then cross the sign boundary only if `H_{−D}(|x|)<C`. This is sharp as a worst-initial-active-value statement for changing a nonzero sign to its strict opposite, since both extremal choices can be realized in the closed cap. For `C=1` and `λ=0.65`, the threshold `H_D(C)` is `1.5058036`. The `z` sign can change only in role `A` and requires `|z|<C`.

The swapped version of the same threshold gives a three-step sign witness. From `(0.8,1.8)`, neither capped two-role order can flip the second sign, since `1.8>1.5058036`. The alternating cap-one sequence `A_−0.9,B_−0.9,A_−0.9` reaches `(−0.1141333,−0.3224388)`. It flips both signs on an open neighborhood of that input by continuity.

For general contextual layers with bounded scalar time `L` and shift `C`, a token coordinate moves by at most `L+C` on each active update and at most `2|λ|` on each receiver update. A tighter receiver bound is `2|λ|tanh((L+C)/2)` because the active motion in its gauge has that maximum absolute displacement. Hence any fixed finite stack with a finite total coordinate displacement bound `M` preserves the sign outside `[−M,M]` in that coordinate. A standard Gaussian base can have positive output probability at most `Φ(M)` there. A target with positivity probability `p>Φ(M)` has TV error at least `p−Φ(M)` for that stack. This bounded-depth tail limitation differs from a single layer's full sign invariant.

## Marginal sign control and a joint-sign obstruction

Let the base have independent standard normal coordinates `X,Z`. Under `A_c` then `B_d`, final `z` has the sign of `Z+c`. Before the second role, the first channel is conditionally symmetric given `Z`. Its final positivity probability is

```text
P(z_out>0) = Φ(c)
P(x_out>0) = E_Z [Φ(H_{−λ(tanh(Z+c)−tanh Z)}(d))].
```

For fixed `c` the expression for `x` is continuous, strictly increasing in `d`, and ranges from zero to one. Thus any two marginal sign probabilities strictly between zero and one are attainable by two constant shifts with unrestricted finite bias. This also applies to a position-free broadcast implementation when the same marginals are wanted at every token. With `λ=μ=0.65`, shifts `c=0.8416212` and `d=1.5666412` attain probabilities `0.8` for `z` and `0.9` for `x`. Quasi-Monte Carlo through the existing layer returns `0.79999` and `0.89999`, respectively.

Two constant shifts cannot jointly introduce sign correlation while keeping both marginals fair. Fairness in `z` forces `c=0`, then symmetry forces `d=0`. Under three alternating constant shifts `A_c,B_d,A_e`, only `B_d` changes the first sign. Its fair marginal forces `d=0`; then the final active `z=Z+c+e` is fair only if `c+e=0`. Both output signs then equal the original independent signs. The same argument applies to the swapped order.

There is a quantitative obstruction for the two-role stack even if exact fairness is relaxed. Define `J=|P_target(++ )−1/4|` for a target with fair marginals. If the stack has total variation error `ε`, each output sign marginal differs from one half by at most `ε`. On the base/output path each coordinate can flip sign only in the direction of its single active shift. Its probability of flipping is exactly the resulting marginal difference. Thus the joint sign cell differs from the original independent value by at most `2ε`, and from the target cell by at most `ε`. It follows that `ε≥J/3`. For a centered bivariate Gaussian with correlation 0.8, the positive quadrant has probability `1/4+arcsin(0.8)/(2π)` by the angular wedge in isotropic Gaussian coordinates. The TV lower bound is `0.0491945`.

A local signed conditional shift can escape this obstruction at finite nonzero gauge. Use the swapped role, zero warp time, and shift `b(v)=C tanh(a+k tanh(v))` with positive `C,k` and `|μ|Ck<1`. Its shifted first coordinate is strictly increasing in the original `x` for every `z`, since the derivative is bounded below by `1−|μ|Ck`. It also strictly increases in `z` and in bias `a`. The resulting sign threshold in `x` therefore decreases strictly with `z` and with `a`. As `a` ranges over the real line the unconditional positivity probability increases continuously from `Φ(−C)` to `Φ(C)`. There is a unique finite bias that makes the first-channel sign fair. At this bias the probability of a positive first sign is strictly greater conditional on `Z>0` than on `Z<0`. The second sign equals the original sign of `Z`. Thus both marginals are fair and the positive quadrant is strictly above one quarter. The shift is represented by the existing local signed bypass. With `μ=0.65`, `C=k=0.9`, the calibrated bias is `−0.0510811` and the positive quadrant is `0.3253712` by Gaussian quadrature, compared with `0.3254089` in the layer's quasi-Monte Carlo audit. Calibration solves a distributional experiment, while the actual layer and its inverse still use the closed forms. This proves a sign event capability without showing general density matching.

## Numerical checks

The independent endpoint planner and shift implementations reached sampled endpoints at lengths 1, 17 and 128, including zero chart labels, scales from `10⁻⁵` to `10²`, and both same- and opposite-sign maximal gauges. The maximum scaled endpoint error was `1.37×10⁻¹³`, maximum scaled round-trip error was `2.49×10⁻¹⁴`, and log-determinant closure was within `4.76×10⁻¹⁴`. The explicit constant-shift formula and the existing implementation agreed in outputs and log-determinants within `1.12×10⁻¹⁵`. FP64 full-Jacobian determinant errors were below `1.34×10⁻¹⁵` for shifts through `10⁴`. Observed singular values were between `0.7759` and `2.2876`, within the proved product bound of `18.6564` on both forward and inverse Jacobian norms. These cases are synthetic and use no data reserve.

Run `python -m experiments.signed_fibre_role_reachability` in the repository's `python311` environment. [Audit runner](../../experiments/signed_fibre_role_reachability.py) · [Results](../../experiments/results/signed_fibre_role_reachability.json)
