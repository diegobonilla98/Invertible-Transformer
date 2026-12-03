# Temporal summary affine transport

## Inverse and density

Write a two-channel sequence as `(x,z) ∈ ℝᴺ × ℝᴺ`. Fix an orthonormal frame `U` and let `Q=I−UUᵀ`. Let `a=Uᵀx`, `v=Qx`, and `e=‖v‖²`. Suppose `R(a,e)` is a continuously differentiable orthogonal map on `range(Q)` and `b(a,e), s(a,e) ∈ ℝᴺ` are continuously differentiable. Define

```text
y = Ua + R(a,e)v
w = exp(s(a,e)) ⊙ z + b(a,e).
```

The output preserves `Uᵀy=a` and `‖Qy‖²=e`. Compute these from any `(y,w)` and reconstruct

```text
x = Ua + R(a,e)ᵀQy
z = exp(−s(a,e)) ⊙ (w−b(a,e)).
```

These formulas give a global diffeomorphism and apply at `Qx=0`. The two inverse arms can execute in parallel since both use the same summaries of `y`.

The Jacobian in input order `(a,v,z)` and output order `(a,Rv,w)` is block lower triangular aside from the `v` derivative of `R v`, which is part of its own diagonal block. At fixed `a), that block is

```text
Jv = R + 2(∂ₑR)v vᵀ
   = R [I + 2(Rᵀ∂ₑR)v vᵀ].
```

Differentiating `RᵀR=I` gives skew-symmetry of `Rᵀ∂ₑR`. The determinant lemma gives

```text
det(Jv) = det(R) [1 + 2 vᵀ(Rᵀ∂ₑR)v] = det(R).
```

The term contributed by the contextual derivative is exactly zero for the determinant. The off-diagonal derivatives can still be substantial. The full log-absolute-determinant is `sumₜ sₜ(a,e)`. The formula also holds when `v=0`, when the rank-one term vanishes directly. Composition adds log-determinants, with sign reversal for the inverse likelihood. For the Jena generative parameterization, the exact log density in preprocessed coordinates is `log p_base(F⁻¹(y,w)) + log|det J_{F⁻¹}| + log|det J_prefix|`, plus the stored preprocessing correction.

## Implementation and scope

The code uses the real Fourier DC coordinate and the first two sine/cosine pairs when available. It recovers the first-channel total energy `(‖a‖² + e)/N` as a bounded rational coordinate. Receiver readouts depend only on this energy and the five signed linear moments. In exact arithmetic these recover the same summaries as `(a,e)`. The code evaluates the bounded energy with a detached scaling factor. The resulting rational function is algebraically identical for each fixed positive scaling factor, so its Cartesian derivative remains the derivative of the same rational function wherever floating-point arithmetic is exact.

The rotation acts on the next available Fourier pair, uses a smooth angle of DC and bounded energy, and updates the signal by a rank-two outer product. For short sequences without this pair the rotation is the identity. At lengths with the pair, every row of its frame is nonzero and a generic changing rotation modifies every raw first-channel coordinate. The proof depends on preserved summaries. It still has a triangular dependency between the two channels. For positive sequence length, the projection and rotation cost `O(N(m+1))` with `m` fixed Fourier orders. The archived readout costs `O(N h k²)` for `h` heads of width `k` and positive pooled-key denominator. The determinant adds one length-`N` sum.

The scale bound controls the conditional slopes in the second channel between `exp(−0.75)` and `exp(0.75)`. The full Jacobian has no corresponding uniform bound. For example, fix the DC at zero and send the norm of the rotated complementary pair to infinity. The angle derivative with respect to DC stays nonzero as bounded energy tends to one. The derivative of the first-channel output with respect to DC then grows in proportion to the pair norm. A nonconstant conditional scale can also cause growth with the active channel. The fixed Fourier frame supplies temporal positions and breaks arbitrary token-permutation equivariance. The code changes volume and can couple distant tokens through the signed summaries, but its summary-only readout cannot use arbitrary local first-channel information on a fixed fibre.

The experimental raw-receiver control first reconstructs the whole first channel by this rotation inverse, then applies the original-style raw affine readout. Its determinant follows from the same triangular argument. It retains the full conditioning channel as recoverable information and changes its physical coordinates. It can equivalently be factored into two ordinary triangular invertible maps, so the control is evidence about the distinction between an unchanged channel and a recoverable channel.

## Archived Jena development replay

Three existing trained wall-time checkpoints were scored on the same 2014 development windows and prefix. Summary and receiver regressions used 1,536 training windows. Feature transports, base density, gains and archived score correction were kept fixed. Results are nats per coordinate.

- Frozen linear coupling `0.69411599`.
- Compressed global summaries with both raw receiver paths `0.69444562`.
- Projected receiver paths with identity rotation `0.69894881`.
- Projected receiver paths with active rotation `0.69903242`.
- Mean query with active rotation `0.69902279`.
- Training-only ridge receiver distillation with active rotation `0.69885275`.
- Raw direct affine input alone with projected queries `0.69504518`.
- Raw direct shift input alone with projected queries `0.69675621`.
- Raw direct log-scale input alone with projected queries `0.69795030`.
- Raw query alone with projected direct affine input `0.70058698`.
- Recoverable raw receiver with active rotation `0.69452120`.
- Frozen static density `0.70039321`.

Projecting both receiver paths costs `0.00450319` versus the matched compressed-global-summary arm with raw receivers. The paired monthly 95% interval is `[0.00361437, 0.00547672]`. Restoring the raw direct affine input recovers 86.7% of that mean gap. Restoring raw shift alone recovers `0.00219260` and restoring raw log-scale alone recovers `0.00099850`. Restoring only the raw query worsens the score by `0.00163818` relative to the fully projected identity-rotation arm. Recovering both raw paths while rotating the first channel costs `0.00007558` relative to the matched stationary raw control, with interval `[0.00001201, 0.00014154]`. The replay attributes the observed loss to removing local receiver information from these checkpoints. Its frozen weights and train-only distillation leave open the likelihood achievable by training the reduced architecture end to end.

The score was recomputed from normalized density terms in every arm. Float64 primitive checks include both independent compositions, analytic–autodiff determinant agreement, the inverse–forward Jacobian product, zero first-channel inputs, conserved projections and complementary energy, and nonzero distant-token influence. On the trainable synthetic receiver, directional finite differences agree with the input and parameter autodiff derivatives within `1.27×10⁻¹⁰` in both directions. Across random sequences of length 1–128, the worst scaled round-trip errors were `2.30×10⁻¹⁶` in Float64, `1.28×10⁻⁷` in Float32, and `3.45×10⁻³` with BF16 outputs. The replay and per-window evidence are in [jena_temporal_summary_affine_replay.py](../../experiments/jena_temporal_summary_affine_replay.py) and [jena_temporal_summary_affine_replay.json](../../experiments/results/jena_temporal_summary_affine_replay.json).

Run with the repository's `python311` environment using `python -m experiments.jena_temporal_summary_affine_replay`. Matched numerical reproduction requires the original checkpoint files referenced by the previous Jena residual benchmark.
