# Signed fibre transport

## Exact equations

For `x,z ∈ ℝᴺ`, define the scalar group

```text
H_t(v) = asinh(exp(t) sinh(v))
g(z) = λ tanh(z)
u = H_{−g(z)}(x).
```

All scalar functions on vectors act componentwise. The pair `(u,z)` is a global smooth chart with inverse `x=H_{g(z)}(u)`. The identity `H_a∘H_b=H_{a+b}` follows by applying `sinh` to both sides. A bounded differentiable all-token readout gives shift `b(u)` and contraction time `ℓ(u)`. The forward calculation is

```text
z' = H_{ℓ(u)}(z) + b(u)
x' = H_{g(z')−g(z)}(x).
```

In the inverse, recover `u=H_{−g(z')}(x')` directly from the output, recompute its readout, and evaluate

```text
z = H_{−ℓ(u)}(z'−b(u))
x = H_{g(z)−g(z')}(x').
```

These are globally defined smooth maps on `ℝ^{2N}`. Every token updates in parallel within each of the constant number of stages. There is no frozen raw channel in the forward output when its bounded chart change and active motion are both nonzero. The complete signed fibre labels remain exactly recoverable. A decoder can read each local sign directly from `x'_i`, since `H_t` is increasing and fixes zero. The chart and motion retain the receiver value to within

```text
|u_i−x_i| ≤ |λ|,
|x'_i−x_i| ≤ 2|λ|.
```

For nonzero `x_i`, its absolute-value ratio lies between `exp(−2|λ|)` and `exp(2|λ|)`. The bounds follow by integrating `∂_t H_t(v)=tanh H_t(v)` and, away from zero, its ratio to `H_t(v)`.

The determinant of the conditional block in `(u,z)` order is the product of `∂_z H_ℓ(z)`. Differentiating the chart composition contributes the product of slopes of `H_{g(z')−g(z)}(x)` at fixed endpoint active coordinates. The two chart factors combine by the chain rule for the one-dimensional group. The resulting exact full logarithmic determinant is

```text
L_t(v) = t + log cosh(v) − log cosh(H_t(v))
log|det DF| = Σ_i [L_{ℓ_i}(z_i) + L_{g(z'_i)−g(z_i)}(x_i)].
```

This includes the effect of differentiating through contextual parameters. Those terms appear in the off-diagonal block in chart coordinates and do not enter the determinant. The inverse uses the same slope formula at its input to the relevant scalar function. At finite input such that `|v|>16`, the implementation scales the `sinh` equation before forming it.

```text
a = |v|, r = exp(t)(1−exp(−2a))/2, e = exp(−a)
d = log(hypot(e,r)+r)
|H_t(v)| = a+d
L_t(v) = t−d + log1p(exp(−2a)) − log1p(exp(−2(a+d))).
```

This expression evaluates the slope without subtracting two logarithms of large hyperbolic cosines. The FP16 implementation uses the same tail formula from absolute value four to avoid overflowing the central hyperbolic sine. The independent audit corrected the order of the last two terms in the written derivation and checked the implementation against an 80-digit reference. [Numerical audit](../../research/independent_audit/proofs/mathematical_audit.md#corrected-signed-fibre-tail-equation)

## No fixed linear projection in generic cases

Fix nonzero `λ` and any `N≥1`. There is an admissible readout with no nonconstant linear invariant. Use the same scalar readout independently at each token with `ℓ=0` and `b(u_i)=B tanh(c + γ tanh(u_i))`, where `B>0`, `c≠0`, and `γ≠0`. It can be represented by the local signed input of the implemented readout. Write `b(0)=β≠0`. Suppose the linear form `Σ_i α_i x_i+η_i z_i` were fixed for every input. Differentiate its invariance with respect to `x_j` at `x_j=0`. The construction acts independently at each token, so the resulting identity for all `z_j=w` is

```text
α_j (exp(g(w+β)−g(w))−1) + η_j b'(0) exp(−g(w)) = 0.
```

As `w→+∞`, the first term vanishes and the factor multiplying `η_j` tends to a nonzero constant. Thus `η_j=0`. At any finite `w`, strict monotonicity of `g` gives a nonzero first factor, so `α_j=0`. This holds for every `j`. Consequently the set of whole-sequence displacements spans `ℝ^{2N}`. Choose `2N` independent displacements at specified inputs of this witness. The determinant of the same displacements in the analytic parameterized family is a real analytic function of the weights and is nonzero at the witness. By the real analytic identity principle its nonzero set is open and dense. On that set no nonconstant linear projection can remain fixed, including for all sufficiently small generic contextual perturbations of the witness. There remain `N` nonlinear conditioning coordinates `u`.

## Complementary signed fibres

Give the swapped role its own hard-bounded gauge `h(x)=μ tanh(x)` and labels `v=H_{−h(x)}(z)`. For one token, the chart derivatives obey

```text
du/∂ₓu = dx − λ sech²(z) tanh(x) dz
dv/∂_z v = dz − μ sech²(x) tanh(z) dx.
```

In the first row, `∂ₓu=exp(−g(z)) cosh(x)/cosh(u)>0` and `tanh(u)/∂ₓu=tanh(x)`. The second row follows by symmetry. The determinant of the normalized rows is bounded below by

```text
1 − λμ[tanh(x) sech²(x)][tanh(z) sech²(z)]
≥ 1 − 4|λμ|/27 ≥ 11/27     if |λ|,|μ| ≤ 2.
```

Indeed, `max_{|t|≤1} |t(1−t²)|=2/(3√3)`. The determinant bound holds also at zero coordinates and repeated tokens. Each token gives its own two-dimensional block, hence the two spans `span(du_i)` and `span(dv_i)` intersect trivially everywhere in the cotangent space of the full sequence. The combined map `(x,z)↦(u,v)` is a global change of coordinates. It is a local diffeomorphism by this determinant bound, and it is proper because `|u_i−x_i|≤|λ|` and `|v_i−z_i|≤|μ|`. A proper local diffeomorphism from a connected Euclidean space to itself is a covering of the simply connected space and therefore a global diffeomorphism.

Now allow independent constant shifts of the active chart coordinate at every token in each role, with `ℓ=0`. These mathematical families are `(u,z)↦(u,z+c)` and, with the roles swapped, `(x,v)↦(x+d,v)` for vectors `c,d∈ℝᴺ). Any continuously differentiable scalar invariant under the first family has differential in `span(du_i)`, by differentiating each active-coordinate translation at zero. Invariance under the second family puts its differential in `span(dv_i)`. Their intersection is zero, so any common scalar invariant is constant on the connected Cartesian domain. The argument needs access to shifts near zero in each of the independent token directions. A single broadcast shift supplies only one infinitesimal active direction, and a fixed finite stack or a shared-weight readout need not realize all independent shifts. The result establishes complementarity of chart invariants and makes no universality claim for any such restricted stack.

## Global conditioning with normalized attention

The scalar derivative

```text
∂_v H_t(v) = exp(t) sqrt(1+sinh²(v)) / sqrt(1+exp(2t)sinh²(v))
```

lies between `min(1,exp(t))` and `max(1,exp(t))`. The complete chart and its inverse are uniformly Lipschitz, with one common bound `C_g=exp(|λ|)+1+|λ|`. To bound the conditional block, let `L≥sup|ℓ_i|`, `B_b≥sup‖Db‖₂`, and `B_ℓ≥sup‖Dℓ‖₂`. The forward chart-coordinate block has norm at most `1+exp(L)+B_ℓ+B_b`. The inverse block has norm at most `1+exp(L)+B_ℓ+exp(L)B_b`, since shift subtraction precedes the inverse scalar. Multiplication by `C_g²` bounds the original forward and inverse Jacobians in Euclidean sequence norm. The bound is uniform over the Cartesian input domain. It depends on the network parameters and architecture. The same scalar slope bound gives `|log|det DF||≤N(L+2|λ|)`.

For the implemented reader, each head has query and key entries in `[1/2,3/2]` and bounded values. Write its output as `m_i=Σ_j p_ij v_j` with `p_ij=(q_i·k_j)/Σ_l(q_i·k_l)`. Each weight is at most `9/N`. Queries, keys and values are differentiable tokenwise with bounded derivatives, since their inputs are bounded signed or energy descriptors with bounded derivatives. Positional terms are input independent. Writing `w_ij=q_i·k_j` gives

```text
∂_{u_l} m_i = p_il v'_l + Σ_j p_ij (v_j−m_i) ∂_{u_l} log(w_ij).
```

The last derivative vanishes unless `i=l` or `j=l`, and is bounded because `w_ij≥head_width/4`. Therefore every coordinate of `∂_{u_l}m_i` is bounded by `C (1_{i=l}+1/N)` for a constant depending on finite head parameters. The direct descriptor, final bounded shift and contraction readouts obey bounds of the same form. Both maximum row sum and maximum column sum are at most `2C`, so the ℓ² operator norms `B_b,B_ℓ` are bounded independently of sequence length for fixed shared weights. No contractivity is required. The implementation factors the attention in `O(N h k²)` computation and `O(N h k+h k²)` activation memory for `h` heads of width `k`. Both directions have the same order. Position-free versions are permutation equivariant.

## Scope and prior art

A full-rank nonlinear conditioning chart places this map in the conjugated coupling family. Regular conditioning fibres still constrain a single layer. In particular every first-channel sign event is fixed. With a centered symmetric base, a target whose first coordinate has positivity probability `p≠1/2` has total variation error at least `|p−1/2|` in every one-layer fit from this family. Alternating channel roles breaks that particular obstruction without establishing universality. The chart keeps direct local signed values while updating every generic raw coordinate and admits a length-independent conditioning proof. It can be a controlled baseline for any proposed replacement with weaker fibre invariants.

Jones and Pewsey give the exact scalar `asinh(δ sinh(v))` as a dual transformation in Section 3 and examine its limitations as a marginal distribution family. Here `δ=exp(t)` and the scalar acts in both an input-dependent chart and a conditioned active warp. The scalar map has prior art. The block is a curved-coordinate coupling, whose ordinary triangular ancestor is explicit in RealNVP. These facts preclude claiming a new general mechanism for invertibility from this result alone. [Jones and Pewsey, “Sinh-arcsinh distributions”](https://oro.open.ac.uk/22510/1/sinhasinh.pdf#page=1) · [Dinh et al., “Density estimation using Real NVP”](https://arxiv.org/abs/1605.08803)

## Synthetic comparisons

The CPU audit uses independent Gaussian training and development inputs, eight combinations of layer type and training objective, three seeds, and two teachers. Each teacher is generated from the same analytic family to isolate whether the specified structure can be learned. The curved teacher uses `λ=0.65`. The control teacher sets `λ=0` and keeps its other coefficients fixed. Training uses either a paired two-direction loss or normalized likelihood with a standard Gaussian prior. Both use the same 512 training windows, 160 steps, optimizer, learning-rate schedule and minibatch draws. The density objective evaluates only the target. Scores are computed on 512 independent 12-token windows per seed. The signed, raw and energy controls have 124 trainable parameters. Omitting the direct signed path retains those parameter slots and removes the effect of their two coefficients.

On the curved teacher, the paired fit's mean forward RMSE is `0.01412` for signed curved, `0.12154` for signed raw, `0.41658` for curved energy, and `0.06321` for curved without direct signed input. The mean density-only excess test NLL over the exact teacher is `0.000466`, `0.012029`, `0.080615`, and `0.012215` nats per coordinate in the same order. On the raw teacher the ordering of the signed curved and raw controls reverses. Their density-only excess NLLs are `0.011092` and `0.000455`. The paired RMSEs are `0.10788` and `0.01395`.

The raw fixed-channel control has unavoidable receiver MSE equal to the true teacher's squared movement in that channel. Its mean on curved test pairs is `0.02622`. For the energy control, fixing `z` and reversing every sign of `x` leaves the observed descriptor identical. An arbitrary energy-only readout must produce one moving-channel output for two different teacher outputs. The pair-average movement-channel MSE is at least one quarter of their squared separation, since the unconstrained best common prediction is the midpoint. Its measured mean lower bound on curved test pairs is `0.31504`. The runner checks the inequalities on exactly paired signed opposites. These are pairing obstructions. They do not imply likelihood bounds for an unfixed latent correspondence.

A separate experiment learns `λ=2 tanh(raw_gauge)` from zero using a single additional parameter and otherwise matched schedules. Paired training recovers `0.65608±0.00084` for the curved teacher and `0.00087±0.00140` for the raw teacher, where uncertainties are standard deviations across three seeds. Likelihood-only training gives `0.62929±0.03423` and `−0.02251±0.02321`, with held excess NLL `0.000528` and `0.000470` nats per coordinate. This provides a limited structure-selection check without supplying the teacher gauge.

The independent dense reference matches the factored FP64 output and determinant to `4.5×10⁻¹⁶`. The worst FP64 analytic–autodiff determinant error is `1.34×10⁻¹⁵`. The audit includes both independent composition directions, the inverse–forward Jacobian product, conservation, and input and parameter finite differences. Maximum cross-token derivative magnitude is `0.0540` and a distant-token edit changes the off-diagonal derivative blocks by up to `0.00813`. Full-Jacobian sampled singular values lie in `[0.338,2.973]` across four lengths from 4 to 96 and three input scales. Reconstruction sweeps to input scale `10⁶` give worst scaled error `2.92×10⁻¹⁶` in FP64, `1.63×10⁻⁷` in FP32, and `4.64×10⁻³` with BF16 outputs. These are tests of the specified synthetic cases with small models. Practical likelihood and throughput on measured data remain open.

Use the repository's `python311` environment to run `python -m experiments.signed_fibre_transport_checks`, then `python -m experiments.signed_fibre_gauge_learning`. [Primitive](../../src/candidates/signed_fibre_transport.py) · [Fixed-gauge evidence](../../experiments/results/signed_fibre_transport_checks.json) · [Learned-gauge evidence](../../experiments/results/signed_fibre_gauge_learning.json)
