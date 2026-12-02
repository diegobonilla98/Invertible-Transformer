---
title: "Recoverable Context in Invertible Sequence Transforms"
subtitle: "Exact Jacobians, limits on token exchange, and reversible contextual transport"
date: "2 December 2026"
geometry: margin=23mm
fontsize: 11pt
colorlinks: true
---

# Abstract

We study exact sequence transformations whose learned interactions can be recomputed from the output. An equivariant statistic yields a quotient-level test for global inversion and a factorization of the full nonlinear determinant, including at singular fibres. Weighted temporal cuts bound uniform approximation and cross-token Jacobian rank when local pair channels and finite shared summaries carry information across a stack. Contextual paired rotations exchange distinct values with a direct inverse and unit determinant. For fully invariant isometric actions the contextual derivative has a square-zero correction, giving a depth-uniform conditioning certificate for a complete density-changing stack. Moving Gram and fibre splines give further exactly invertible volume changes. On controlled sequence teachers, the routing and attention mechanisms improve specific tasks. On Fashion-MNIST development, stronger contextual stacks still trail spline coupling. These results locate trade-offs among recoverability, communication capacity, density fit and numerical fidelity.

# 1. Recoverability and the full determinant

Let \(T_g\) be a smooth Lie-group action on an open set \(E\), \(R_g\) its action on an open statistic space \(B\), and \(\pi:E\to B\) a smooth equivariant statistic. Let \(a:B\to G\) be a smooth learned selector. Write \(z=\pi(x)\), \(F(x)=T_{a(z)}(x)\), and let \(\eta(z)=R_{a(z)}(z)\).

**Theorem 1.** If \(\eta\) is bijective on attainable \(z\), then \(F\) is bijective and

\[
F^{-1}(y)=T_{a(\eta^{-1}(\pi(y)))^{-1}}(y).
\]

Conversely, bijectivity of \(F\) implies bijectivity of \(\eta\) on attainable \(z\). Each individual action is a bijection from its source fibre onto the fibre indexed by \(R_g z\). A collision or absence of fibres therefore transfers between the two spaces. Both inverse compositions and the equivalence have been checked in Lean 4.3.0 without axioms.

Let \(P\) be the input derivative of \(T_{a(z)}\) holding \(z\) fixed, \(U=P^{-1}D_z T_{a(z)}(x)\), \(V=D\pi(x)\), and \(Q\) the derivative of \(R_{a(z)}\) holding \(a(z)\) fixed. Then

\[
DF=P(I+UV), \qquad D\eta=Q(I+VU).
\]

The second identity follows by differentiating equivariance and applying the chain rule. Sylvester's determinant identity yields

\[
\log|\det DF|=\log|\det P|+\log|\det D\eta|-\log|\det Q|.
\]

This conventional proof includes every derivative through the conditioner and needs no constant-rank assumption on \(\pi\). For an invariant statistic, \(VU=0\). The derivative through the conditioner remains in \(DF\), even though it cancels from the determinant. Large shears can survive that cancellation.

For \(F(X)=XB(C)\), \(C=X^\top X\), set \(H(C)=B(C)^\top C B(C)\). Congruence on symmetric \(D\times D\) matrices has absolute determinant \(|\det B|^{D+1}\), giving \(|\det DF|=|\det B|^{N-D-1}|\det DH|\) with the ambient symmetric-matrix derivative. This also applies at rank-deficient attainable Grams when \(B\) has a smooth invertible extension.

# 2. What the orthogonal-attention seed permits

Let \(X\in\mathbb R^{N\times D}\), \(M^\top=-M\), \(S=XMX^\top\), and \(F_t(X)=e^{tS}X\). Then \(S(F_t(X))=e^{tS}Se^{-tS}=S(X)\). The inverse is \(F_{-t}\). The complete directional derivative at \(X\) is

\[
DF_t(X)[H]=e^{tS}H+
t\int_0^1 e^{(1-u)tS}(HMX^\top+XMH^\top)e^{utS}X\,du.
\]

The same map is \(X e^{tM X^\top X}\). It is the exact flow of \(\dot X=XMX^\top X\). The divergence vanishes by the skew-symmetric/symmetric trace contraction, yielding \(\det DF_t=1\). With invertible \(M\), the construction is an instance of a classical collective Hamiltonian with quartic energy. The forward identity-value core is already present in [Zhang and Martens, Orthogonal Self-Attention](https://arxiv.org/html/2602.05996v1). The momentum maps appear in [McLachlan, Modin and Verdier](https://arxiv.org/abs/1308.6620).

The seed preserves feature Gram, rank and token-space column span. The last restriction is structural: a bijective \(O(N)\)-equivariant map must preserve the common fixed space of the orthogonal maps that fix \(X\), which is its column span. The inverse gives inclusion in the opposite direction. Replacing the exponential by a compact Cayley solve preserves the key guarantees. If \(S=ZJZ^\top\), with rank at most \(r\), the action is

\[
X+Z(I-JZ^\top Z/2)^{-1}JZ^\top X.
\]

For fixed \(D,r\), computation and memory scale linearly with \(N\) in both directions. The nonlinear Jacobian of the unbounded seed can nevertheless have arbitrarily large condition number, even at rank-one inputs where the orthogonal matrix is the identity.

**Theorem 2.** For fixed \(N,D\ge2\), finite compositions of translated seed layers and a shared analytic scalar warp approximate smooth orientation-preserving diffeomorphisms in compact \(C^r\) topology. The forward and inverse can be approximated simultaneously in compact \(C^1\). Standard Gaussian change-of-variables models from this family are dense in total variation among Lebesgue densities.

The proof uses finite differences of translated quartic Hamiltonians to generate quadratic fields on selected feature pairs. Brackets and a scalar warp supply all linear directions and then all polynomial vector fields by conjugation and polarization. Polynomial field approximation and compact flow-product limits yield the map approximation. For density approximation, one can approximate a smooth Gaussian transport on an exhaustion of compact sets and apply Scheffé's lemma. The theorem needs positional translations indexed by individual coordinates and allows unbounded depth. It does not bound depth, likelihood, or the optimization cost of recovering the construction.

# 3. From radius-conditioned attention to phase exchange

With one complex coordinate per feature pair, a radius-conditioned attention layer can act on its circle phase for every token and head. Learned, noncausal queries and keys are functions of invariant per-token radii. Its forward and inverse recompute the same conditioner. The angular determinant supplies the full Cartesian determinant because radii are retained. The formulas extend smoothly through zero radius. A compact, elliptically conjugated action reduces repeated-layer contraction.

The conditioning restriction is substantial. Given all radii, a fixed-partition angular stack maps each phase independently. With a Gaussian base it cannot reproduce conditional phase dependence between distant tokens. For our independently generated phase target, that obstruction gives a population KL floor of 0.08879 nats per coordinate at even sequence lengths. Mean-mode conjugation can break phase blindness and produce a full-rank cross-token derivative block. Its pilot gain in likelihood was small.

## 3.1 Balanced relative-phase action

Let \(z_a,z_s\in\mathbb C\) be two matched Cartesian feature pairs. Write \(r_a=|z_a|\), \(r_s=|z_s|\), \(q=z_a\overline{z_s}\), and

\[
k=\frac{C}{(1+r_a^2)\sqrt{1+r_s^2}}, \quad
\alpha=\arg(1+k\bar q), \quad
\lambda=\frac{\sqrt{1+r_s^2}}{\sqrt{1+r_a^2}+\sqrt{1+r_s^2}},
\quad |C|<2.
\]

Use the principal argument on the right half-plane, since \(|kq|<1\). Both endpoints move:

\[
z_a'=z_a \exp(2i\lambda\alpha),\qquad
z_s'=z_s \exp(-2i(1-\lambda)\alpha).
\]

The phase difference follows the exact circle Möbius transform \(q'=(q+k|q|^2)/(1+\bar k q)\). The radii are invariant, and the term determining \(\alpha\) after replacing \(C\) by \(-C\) is a positive real multiple of its reciprocal. Thus \(\alpha\) negates, \(\lambda\) stays the same, and both endpoints invert. The per-edge logdet is

\[
\log(1-|kq|^2)-2\log|1+k\bar q|.
\]

In coordinates \((r_a,r_s,\delta,\theta_s)\) with relative angle \(\delta\), the angular derivative is triangular. This determinant includes dependence of \(C\) on every radius, even if a global attention conditioner assigns each edge its own \(C\). The Cartesian formula and inverse extend smoothly through zero endpoints.

With independent uniform input phases conditional on radii, the source phase is still uniform conditional on the transformed relative phase. This gives exactly the same output law as a one-sided teacher with the same relative-angle transformation. It does not require the two maps to send the same latent input to the same output. Allocating rotation by \(\lambda\) damps amplification by a large source radius, a failure of the equally split action. Four-component adversarial Jacobians at source magnitude \(10^8\) gave maximum singular values about 1.62 for balanced motion and \(4.52\cdot10^7\) for the symmetric version.

## 3.2 Content-dependent matching

Radii also give recomputable routing keys. One exact construction sorts keys and generally pairs adjacent ranks. An endpoint multiplies its edge strength by smooth gates of the separation of its key from every other key. Gating each edge's global attention descriptors as well as its update matters. When keys cross, every changing edge has a zero update and a zero data descriptor on a neighborhood. Remaining edges use a symmetric separation product and retain smoothness. The unchanged odd endpoint and tied cases are included. A sparse screening algorithm implements the symmetric products in \(O(N\log N)\) arithmetic and \(O(N)\) memory at fixed width.

Bounded scalar keys have a packing limit. A fixed separation cutoff can make the active fraction vanish as \(N\) increases. A cutoff proportional to \(1/N\) can sustain activation. For the implemented gates we exhibited a Jacobian norm growing as \(\Omega(N)\) at a family of near-tied inputs. An independent dense reference produced weights above 0.001 for 38.1% of edges at length 12 and 35.6% at 256 on its iid Gaussian fixture.

## 3.3 Joint amplitude and feature exchange

Let \(z=(x,y)\) be a pair of real feature groups with total squared norm \(s\). Recover a positive multiplier \(A\) from \(s\) and contextual statistics made from other pair totals. The complementary radial transport uses \(B=1+(A-1)\|x\|^2/s\), sends \((x,y)\) to \((\sqrt{A/B}\,x,y/\sqrt B)\), and preserves \(s\). The inverse replaces \(A\) by \(A^{-1}\). If both endpoints have width \(d\), the logdet is \(d\log A/2-d\log B\). The implemented \(A-1=O(s)\) removes the Cartesian singularity at the origin.

A more general action uses \(A_z=I+\gamma ab^\top\) with unit-bounded directions and \(|\gamma|<1\). It sends \(z\) to \(A_z z\sqrt{s}/\|A_z z\|\) and can transfer content to an initially zero endpoint. For \(\gamma=O(s)\), the map extends smoothly through \(z=0\). The inverse applies the rank-one Sherman--Morrison factor to the output with its recovered total. The exact logdet on a \(p\)-dimensional pair is

\[
\log(1+\gamma b^\top a)-\frac p2\log\!\left(\frac{\|A_z z\|^2}{s}\right).
\]

Nonlocal conditioning derivatives cancel from these determinants because all pair totals are invariant. Dampening the contextual coefficient by inverse pair scale gives a finite uniform-in-input bound for fixed matching and parameters. Same-pair compositions are still one projective linear action on each fixed-total sphere. Their conditional directions from a Gaussian base form angular central Gaussians, so some smooth antipodally symmetric targets have positive total-variation distance from every depth in that restricted class. [Linear-project flows on the sphere](https://arxiv.org/html/2510.04762v1#S3.SS2)

## 3.4 Trainable sequence blocks

A block is \(B_\ell=M_\ell\circ W_\ell\circ L_\ell\), where \(M_\ell\) is a reversible contextual mixer, \(L_\ell(X)=(XQ_\ell)\operatorname{diag}(e^{\sigma_\ell})+\mathbf1 b_\ell^\top\), and \(Q_\ell\) is orthogonal by a feature-space Cayley parameterization. The shared scalar map in feature \(j\) is \(W_{\ell j}(x)=x\sqrt{(1+a_{\ell j}x^2)/(1+x^2)}\) with \(a_{\ell j}>0\). Its inverse uses the nonnegative root of \(a u^2+(1-v)u-v=0\) for \(u=x^2\), \(v=W_{\ell j}(x)^2\), and retains the sign. If \(u=x^2\), its derivative is

\[
W_{\ell j}'(x)=
\sqrt{\frac{1+a_{\ell j}u}{1+u}}\,
\frac{1+2a_{\ell j}u+a_{\ell j}u^2}{(1+u)(1+a_{\ell j}u)} .
\]

Thus \(B_\ell^{-1}=L_\ell^{-1}\circ W_\ell^{-1}\circ M_\ell^{-1}\). At a block input \(X_\ell\), the logdet is the sum of \(N\sum_j\sigma_{\ell j}\), the scalar logderivatives at \(L_\ell(X_\ell)\), and the mixing logdet at \(W_\ell(L_\ell(X_\ell))\). In the \(L\)-block stack \(F=B_L\circ\cdots\circ B_1\) the inverse reverses the order. For a standard Gaussian \(Z=F(X)\),

\[
\log p_X(X)=-\tfrac12\|Z\|_F^2-\tfrac{ND}{2}\log(2\pi)
 +\sum_{\ell=1}^{L}\log|\det DB_\ell(X_\ell)|.
\]

All reported stacks use trainable PyTorch operators in this form or direct compositions of the same mixer and feature maps. The forward and inverse run on the given state and learned parameters without retaining intermediate activations for reconstruction.

## 3.5 Changing the Gram through a moving direction

Let \(z=Xv,\ s=z^\top z,\ A=1+\|X\|_F^2,\ r=1+\gamma s/A\), with \(\|v\|\le1,\ |\gamma|<1\). The rank-one transport sends

\[
X\longmapsto Y=X+\frac{\gamma}{A(1+\sqrt r)}\,z(z^\top X).
\]

It multiplies \(z\) by \(\sqrt r\) and adds \(\gamma (Cv)(Cv)^\top/A\) to \(C=X^\top X\). The output therefore recovers the original moving direction. With \(A'=1+\|Y\|_F^2,\ z'=Yv,\ s'=\|z'\|^2,\ h'=(s'A'-\|Y^\top z'\|^2)/(A')^2\), the nonzero gain is recovered from

\[
r-1=\frac{2\gamma s'}{A'(1+\sqrt{1+4\gamma h'})}.
\]

For \(P_z=zz^\top/s\) and \(U=\|P_zX\|_F^2\), the full determinant is

\[
r^{(N+D-1)/2}\left(1+\gamma\frac{s(A-U)}{r A^2}\right).
\]

The expression extends to determinant one at \(z=0\). A bounded noncausal attention readout may select \(\gamma\) from \(z/\|z\|\) without altering the formula. Varying the gain moves within a level set of that direction, so the additional determinant term vanishes. A moving-fibre variant changes the probe radius and uses independent bounded rational-quadratic splines on companion projections \(b_j\), leaving the direction and orthogonal residuals fixed. In a sphere chart the determinant is \((f(l)/l)^{N-1}f'(l)\prod_j g'_j(b_j)\), where \(l=\|z\|\), \(f\) is the radial warp and \(g_j\) is the relevant spline. The inverse uses one algebraic radial step followed by parallel algebraic spline inverses. This version can change the feature row span at rank-deficient inputs.

## 3.6 Shared summaries and full-rank exchange

Suppose layer \(\ell\) updates token \(i\) using only its current state and a shared continuous summary in \(\mathbb R^{k_\ell}\). For a stack the outputs on a receiver set \(A\) depend only on its initial states and the concatenated summaries of size \(K=\sum_\ell k_\ell\). For disjoint token sets \(A,B\) of equal size, let the target send \((X_A,X_B)\) to \((-X_B,X_A)\). This target is an orientation-preserving isometry. If \(K<|B|D\), fix the other inputs and vary the source tokens over a radius-\(a\) sphere. Borsuk--Ulam gives two antipodal source values with equal summaries and therefore equal receiver outputs. Their target receiver outputs differ by \(2a\). Hence the worst receiver error is at least \(a\), as in the classical manifold-width radius bound. With differentiable local factors the cross-cut Jacobian rank is at most \(K\), giving operator-norm error at least one from the target cross block. Lean verifies the abstract receiver factorization and associated collision implication. [Optimal Nonlinear Approximation](https://doi.org/10.1007/BF01171759)

A single moving-probe layer sends at most \(D\) shared scalars because its output has the form \(X+Xv c(X)^\top\), even if its gain uses dense attention. A rank-\(r\) Fourier conjugation of an \(H\)-head associative angular layer with width \(w\) sends at most \(2rD+H(w^2+w)\) scalars. At fixed width and depth these bounds apply even with nonzero derivatives between every pair of tokens. A quarter-turn at the highest-bit matching implements the target exactly in one paired-rotation layer on power-of-two lengths. More generally, each pair and feature head rotates its two rows by an angle selected from normalized invariant pair Grams, with amplitude damping. The angle is recovered from the output. Negation inverts, and the total logdet is zero. Exact associative attention requires linear work at fixed widths. The paired layer alone preserves the isotropic Gaussian. Its role in a trainable density model is value exchange coupled with volume-changing layers.

The same argument applies to a stack's temporal computation graph. The transcript of any source-to-receiver vertex cut consists of the states stored on that cut. The sum of their dimensions bounds the possible receiver rank. This rank bound needs only continuity of the transcript and differentiability of the complete receiver map. A small antipodal sphere in an injective derivative subspace would otherwise give a contradictory receiver collision. Independent quarter-turn switches attain the direct rank capacity associated with disjoint paths. An additional average error bound follows if both the transcript map and the decoder have controlled Lipschitz constants. [Stable nonlinear approximation](https://arxiv.org/abs/2009.09907)

Uniformly positive bounded scores dilute a single source as the number of pairs grows. Enriching them with an invariant source mass \(m_j=\sigma/P+\sum_h\rho_{jh}^2/(1+\rho_{jh}^2)\) allows an isolated active source to carry a length-independent weight when the total active mass is bounded. Using recipient damping \(1/(1+\rho_{ih}^2)\) controls the accumulated derivative through the source mass. The full determinant stays one. A fixed sparse intervention from 8 to 2,048 tokens retained an output change near 0.047 in the weighted model, while the otherwise matched uniform-source version fell from 0.019 to \(7.14\cdot10^{-5}\).

## 3.7 Grouped contextual fibres with a limited scalar slope

We also assign an independent probe direction to each fixed token group. The shared noncausal attention sees probe directions and orthogonal companion residuals from every group. For each probe length \(l\), multiply its normalized direction and damped residual signatures by \(l^2/(1+l^2)\). The zero signature then extends with zero derivative at zero probe, even while other groups remain active. To keep residual derivatives controlled at large along-probe coefficients \(b\), normalize residuals with the tail coordinate \((|b|-B)_+^2\), invariant under every spline with support \([-B,B]\) and identity tails. The inverse first recovers all original probe radii, then independently reconstructs the attention tables and active coefficients in parallel. In the complete determinant, inactive coefficients and residuals carry the contextual derivatives outside the active diagonal blocks.

A bounded-slope variant interpolates scalar derivatives linearly on a fixed grid. End slopes are one, and centered positive interior slopes have mean one, ensuring the integrated warp fixes both support endpoints. Each interval therefore has a quadratic inverse and logderivative given by its interpolated slope. A fixed slope deviation \(\delta<1\) bounds all scalar derivatives in \([1-\delta,1+\delta]\). Bounded slopes constrain local freedom compared with independent rational-quadratic knot locations and slopes. This does not certify conditioning of a full trained composition.

## 3.8 A depth-uniform derivative bound

For an isometric group action whose statistic is invariant under every frozen action, the correction \(S=UV\) in Theorem 1 is square-zero. Indeed differentiating invariance in the selector and in the held-fixed input gives \(VU=0\). In an orthogonal decomposition induced by \(\ker S\), the nonzero singular values of \(S\) reduce \(I+S\) to two-dimensional shears. The maximum and reciprocal minimum singular values of the full map are exactly \(\exp[\operatorname{arsinh}(\|S\|/2)]\). This formula includes the derivative of the recoverable conditioner.

For paired token rotations, bounded positive-kernel attention and the radial damping give an explicit state- and length-independent upper bound on \(\|S\|\). We rescale the contextual angle by a smooth function of the learned query, key, value and readout matrix norms to keep \(\|S\|\le2b_\ell\) in layer \(\ell\). Base angles can still implement a full quarter-turn. Add a pointwise feature Cayley map, affine log scales in \([-a_\ell,a_\ell]\) and a bounded quadratic spline with scalar derivatives between \(e^{-s_\ell}\) and \(e^{s_\ell}\). Then any finite stack with \(\sum_\ell(a_\ell+b_\ell+s_\ell)\le T\) has \(\|DF\|,\|DF^{-1}\|\le e^T\), uniformly in length, depth, admitted weights and state. Its logdet is the exact sum of affine and scalar terms. The budget constrains volume change and the amplitude of nonlocal contextual gain. On untrained CPU fixtures up to depth 64, two-sided FP32 reconstruction error stayed below \(10^{-5}\) while BF16 storage gave relative errors near 0.17.

The budget extends to mass-weighted attention. We can replace the per-position mass floor with a fixed contribution to the shared key--value and key sums. Anchoring the feature map at zero then gives an exact relation for padding when positions are absent and no matching crosses the old boundary. New zero tokens leave the original queries and moments unchanged and stay zero. Their full Jacobian contribution is a known feature logdet per added token. On FP64 fixtures, padding a fixed 16-token prefix to lengths up to 2,048 changed either directional prefix by less than \(1.7\cdot10^{-16}\) in relative norm.

# 4. Experimental evidence

The numerical evaluator forms the full Jacobian with automatic differentiation. It tests both round trips on independent inputs, the inverse Jacobian product, the two logdets and derivatives with respect to inputs and parameters. Cases include zero, repeated tokens, rank-one input and large-scale input. It measures conditioning by singular values and deliberately optimizes parameters and inputs to find larger distortion. The code and recorded cases accompany this report.

![Three-seed supervised and density pilots. Bars are means and error bars are sample standard deviations across training seeds.](experiments/plots/stage_bc_pilot.png){width=100%}

Gram-Cayley reached forward NMSE 0.000333 on a teacher with its score geometry. Positional fibre led on the separately generated positional rotation at 0.05085. Matched attention coupling performed better on delayed-token recovery and both density tasks. For sequence-mixture likelihood, the matched coupling gap was 0.07367 nats per coordinate, compared with 0.19556 for Gram-Cayley and 0.18671 for the positional fibre.

![Phase transport with a supplied graph. Error bars show sample standard deviation over three training seeds. The oracle uses the balanced two-endpoint action with analytically chosen strength.](experiments/plots/stage_e_relative.png){width=100%}

The 378-parameter relative-phase model reached 0.000318 excess nats per coordinate on held-out data. The graph-informed affine comparator had 392 parameters and reached 0.031752. Wrong token or feature matchings left about 0.0884 excess nats. The exact oracle matched teacher log density pointwise in small FP64 tests to better than \(10^{-13}\). This isolates a benefit from the relative-phase geometry when the graph is given and explicitly demonstrates the graph dependence.

The graph-informed affine comparator has a population diagonal-conditional-Gaussian floor of about 0.02705 nats per coordinate for this teacher, by numerical integration of its optimal conditional first and second moments. Much of the gap is explained by its restricted likelihood class. The correct angular map with a single scalar coefficient can represent the teacher, so this first comparison alone does not establish a need for attention.

On the independently implemented content-sorted teacher, a three-key training-data likelihood search selected the correct radial key in all three seeds. The fitted model had 0.000103 excess nats per coordinate. Gradient-only training started at equal weights and recovered more than 98% of active test routes in two seeds. The third recovered 3.95%. Here the bank contains the true key, and the teacher induces the same sparse sorted-matching structure as the candidate.

In a two-head extension requiring different keys, a four-choice training-only bank selected both keys correctly in all three seeds and recalled every active edge at lengths 12 and 24. At length 12 it left 0.000102 excess nats per coordinate. The tied-key control left 0.010376, with an independently calculated missing-edge lower bound of 0.009685. Gradient-only cold starts had roughly 15--16% active recall per head and 0.019301 excess nats. The result supports head specialization with a constrained key bank and identifies a remaining optimization problem for continuous routing.

To isolate the conditioner we generated a second phase teacher whose gains change sign with pair-dependent attention over remote edge radii. All learned models use the same supplied graph, balanced circular action and 366 trainable parameters. At 16 tokens, local, pooled, linear and softmax conditioning had mean excess nats per coordinate of 0.03378, 0.01592, 0.01214 and 0.00380, respectively, over three seeds. The corresponding sample standard deviations were 0.00057, 0.00096, 0.00113 and 0.00088. Holding the selected pair fixed while changing remote radii can flip the target gain. The teacher favors the ability to represent a softmax interaction and does not establish general task superiority.

On all 10,000 official MNIST test images, mean uniform-dequantization upper bounds after 500 updates were 1.851 bits per pixel dimension for matched attention coupling, 1.951 for mean-mode torus, 2.190 for balanced edges and 2.221 for feature-only transport. Every model used the same exact logit chart and four blocks. The comparison spans three seeds, four-by-four raster patches, a Gaussian base, and modest model sizes. This pilot supports the importance of a richer amplitude and feature transport for public data. [TorchVision MNIST source](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) · [Uniform dequantization comparison](https://proceedings.mlr.press/v97/ho19a.html)

A matched follow-up found 2.226 bits per dimension for complementary radial blocks, 2.205 for their angular composition, and 2.170 for the projective operator. A controlled synthetic teacher with both phase and amplitude changes showed 0.00555 excess nats per coordinate for the composition and 0.00587 for the angular-only model. Their seed spreads exceed this difference. The validated amplitude mechanism therefore gave no clear advantage in these pilots.

Conjugating angular attention by a rank-25 real Fourier chart improved the best noncoupling result to 1.910 bits per dimension. The same-parameter premix scored 2.006, the static spectral control 2.341, and spectral-augmented coupling 1.947. The original matched coupling remained best at 1.851. The static invertible chart itself contributes no volume factor under conjugation. Repeated exploration on the same test split leaves this improvement to be confirmed independently.

![Official MNIST test likelihood upper bounds and training time, with means and sample standard deviations across three seeds. Blue denotes coupling controls.](experiments/plots/stage_d_mnist_comparison.png){width=100%}

In a separately registered confirmation on the 10,000 Fashion-MNIST test images, matched coupling reached \(4.119\pm0.023\) bits per dimension, fixed Fourier conjugation \(4.246\pm0.018\), and learned modal orientation \(4.254\pm0.019\). The deviations are sample standard deviations across the three training seeds. All three arms used the same 500-step budget and the model choices were fixed before this confirmation. The learned rotation inside the Fourier span validated numerically but gave no density improvement here. [Fashion-MNIST data and checksums](https://github.com/zalandoresearch/fashion-mnist#get-the-data)

FP64 power iteration on two test inputs at the actual 49-token shape gave condition-number lower bounds of 1,232 and 1,328 for the trained mean-mode torus stack. The original coupling estimates were 189 and 177. These observations concern a single training seed and two examples, but establish that per-layer stability is insufficient as a full-stack certification.

At batch eight, length 4,096 and width 64, linear angular attention took 3.53 ms forward and 3.46 ms inverse on an RTX 4050 Laptop GPU. The corresponding softmax operator took 33.55 and 33.66 ms. The linear operator used 236.53 MiB extra tensor memory through backward, compared with 196.50 MiB for efficient SDPA in the softmax variant. Ordinary SDPA led at length 16. These are matched-shape operator timings across different function classes, separate from likelihood.

The follow-up hardware sweep at the same largest shape took 7.94 ms forward, 7.78 ms inverse, and 19.06 ms through backward for static linear relative-phase attention. Static softmax took 11.16, 10.83, and 42.13 ms. These operators attend over pairs, around half as many positions as ordinary self-attention. Sorted linear relative attention had overlapping forward timing ranges and a 22.64 ms backward median. Its worst FP32 round trip was \(1.47\cdot10^{-4}\), compared with \(2.31\cdot10^{-7}\) across the other reversible candidates in this sweep. The result supports static linear routing's hardware-fidelity advantages in this setting.

## 4.1 Changing the conditioner and graph

On an independently implemented inverse-quadratic phase teacher at 12 and 24 tokens, the same-parameter softmax model reached 0.01041 and 0.00826 excess nats per coordinate. Pooling reached 0.02320 and 0.01748, and linear attention reached 0.01862 and 0.01412. The graph and circular transform were identical across models. A separate teacher for multiscale phase dependence supplied a position-based butterfly graph. At 16 and 32 tokens, the matched schedule reached 0.001008 and 0.000865 excess nats per coordinate. The reordered schedule had the same global receptive field and parameter count, with 0.006863 and 0.007120 excess nats. The adjacent model missed antipodal phase dependencies, and the sorted control was subject to a permutation-symmetry gap. These experiments isolate query-specific conditioning and useful routing order on controlled tasks.

On a mixed three-dimensional hidden key absent from the bank, training-only likelihood search recovered 99.5 and 99.1 percent of active routes at 12 and 24 tokens. A separate eight-dimensional study found 47.7 and 29.5 percent active directed recall after moment initialization and refinement at 24 and 48 tokens. In a separately fixed fresh-seed experiment, cubic phase moments and a smooth projection contrast improved recall to 90.1 and 82.3 percent with the same 242 exact likelihood probes. Random refinement on those seeds attained 3.4 and 1.7 percent. The teacher routing rule and observable phase planes were supplied. A separate algorithmic audit factors the cubic moment exactly and approximates the Gaussian contrast and its gradient using trigonometric features, both with linear sequence work at fixed plane count and accuracy. These evaluations leave practical long-sequence search and generic route identification open.

On an independently implemented variable-angle paired-rotation teacher, equal-parameter softmax and pair-local fits reached contextual map errors of 0.190 and 0.273 at length 16 in mean normalized squared error across three seeds. The softmax fit beat the local control in every seed at length 16 and in two of three at length 32. Replacing the supplied antipodal graph with adjacent pairs raised error sharply. Both inverse compositions in the trained FP32 study had worst state error below \(1.6\cdot10^{-7}\).

On a volume-changing grouped teacher, the three-seed forward error at 12 and 24 tokens was 0.348 and 0.386 for the rational-quadratic full-attention model and 0.327 and 0.365 for the bounded-slope variant. Both use about 575 trainable parameters, with different table and attention widths. The bounded-slope model also improved aggregate determinant fit. Its squared error on an isolated far-group intervention was still 6.24 times the error from predicting no response. A matched 20-step input and parameter search produced a maximum condition number of about 3.46 for the bounded-slope version and 23,400 for the rational-quadratic version. Both models gave pointwise condition numbers close to one on the sampled trained states, distinct from the constructed primitive stress cases.

On a different, fully independent paired-rotation and amplitude teacher, the three fixed distortion budgets 0.18, 2.1 and 9 yielded forward errors 0.45950, 0.04578 and 0.00944, and logdet RMSE per coordinate 0.26500, 0.02691 and 0.00314 respectively. The tightest budget provably excludes the teacher. The broadest fit recovered only 0.6 percent of the teacher's intervention response RMS. Tightening the weight norm certificate alone scarcely changed this intervention. Training with paired response supervision improved normalized intervention error to 0.814 relative to predicting no response, while nominal forward error rose to 0.0203. This separates map-wide fit from recovery of a particular remote response.

## 4.2 Stronger feature transports on image development data

We set aside 6,000 images from the Fashion-MNIST training archive and did not use the official test archive in this development study. Each of six four-block variants trained for 500 updates under three seeds. The mean upper-bound BPD was 4.21348 for the rational feature shell, 3.88390 for the spline shell, 3.87044 with an added shared scalar warp, 3.86791 with a singular-value warp, and 3.86287 with a moving rank-one probe. Spline attention coupling reached 3.80814. Sample standard deviations were 0.00591, 0.01274, 0.01247, 0.03113, 0.01242 and 0.02921 in that order. The equal-parameter scalar control explains much of the apparent gain of applying a singular-value map. At two development inputs per seed, the median pointwise condition lower bound was 919 for the spline contextual stack, 747 for the added moving probe and 309 for spline coupling. These are pointwise lower bounds from exact VJPs at selected unit directions. [Rational-quadratic splines](https://arxiv.org/abs/1906.04032) · [Fashion-MNIST data](https://github.com/zalandoresearch/fashion-mnist#get-the-data)

For \(64\times49\times16\) matrices on the same laptop GPU, the direct singular-value operator required a median 92.23 ms through backward, QR plus small SVD 13.19 ms, and a feature Gram eigensolver 3.73 ms. All compute the same real-arithmetic map. The Gram method squares the spectral scale before factorization. On a near-rank-one FP32 input with leading singular value about 4,096, its full logdet error was about 22 against an FP64 reference despite a small relative state error. A Rayleigh refinement fixed the particular near-rank-one witness while leaving substantial errors on a mixed-scale witness. At extreme magnitude a moving-fibre map can also lose an order-one projected change below the representable ambient spacing. Such cases expose a separate likelihood risk beyond measured inverse reconstruction.

In the next 15 development runs, the weighted directional probe reached 3.84382 BPD. This was lower than the similarly parameterized extra pointwise spline in all three seeds. The moving-fibre spline averaged 3.86972 BPD, above the extra pointwise spline's 3.85658. Size normalization improved the mean singular-value result to 3.84790, with heterogeneous paired effects. Spline coupling remained better than every directional-probe seed. A separate precision stress reused each trained four-block stack up to four times on the same state. At depth four, the directional probe's worst measured FP32 two-sided state error was \(2.5\cdot10^{-6}\), reaching \(6.4\cdot10^{-3}\) at depth 16 on independently drawn output states. BF16 storage of intermediate states gave order-one errors at depth 16 for all four audited systems. This is a repeated-weight stress rather than evidence about separately trained deeper networks.

Static, mean-query and full-query paired patch rotations reached 3.87576, 3.87196 and 3.88347 BPD. The full-query variant trailed its equal-parameter mean-query control in all three seeds. Whole-stack backward timing on the laptop GPU at batch 64 and length 49 was 203.66 ms for the directional probe and 69.87 ms for coupling. At batch eight and length 4,096 the rank-limited direct stack took 185.56 ms versus 301.04 ms for coupling, while allocating about 750 versus 410 MiB through backward. These separate timing shapes establish a throughput crossover and a memory cost, rather than a likelihood gain at long sequences.

The grouped rational-quadratic fibre reached 3.83224 BPD, compared with the directional probe's 3.84382 and coupling's 3.80814. It used 16,536 parameters versus 13,760 for coupling, and beat coupling in one of three seeds. The bounded-slope grouped models were less accurate on this development task, and full queries did not improve on mean queries. These three arms used the same image prior of alternating row and column groups.

At approximately 65 seconds per model and seed, the grouped rational-quadratic stack reached \(3.83155\pm0.00755\) BPD and coupling \(3.67058\pm0.01173\). The paired gap was \(0.16097\pm0.01434\). Coupling performed 1,430--1,690 updates versus 440--500 for the grouped stack. The optimizer, initialization seeds, data and evaluation stayed fixed. The larger gap at equal time is a direct negative result for the practical image comparison at length 49.

![Fashion-MNIST held-out development scores after 500 updates. Blue, green and orange circles mark seeds 113, 227 and 349 respectively. Diamonds mark means. The lower panel expands the scale around the main refinements.](experiments/plots/stage_d_development.png){width=100%}

\clearpage

# 5. Sparse long-context transfer

On an independent sparse-energy teacher, a weighted paired-rotation model trained at 16 tokens had receiver error 0.0164 at 512 tokens. An equal-size uniform model with the same recipient damping reached 0.6678. Replacing only the weighted fit's source masses with uniform masses reduced its content-intervention response RMS from 0.212 to 0.0038, with teacher RMS 0.216. Under added fixed per-slot noise at length 512, weighted receiver error rose to 0.0353. This tests a supplied graph with three active pairs and a known energy-sparsity structure.

Composing the sparse teacher with a nonlinear amplitude chart gives a volume-changing map. At distortion budget nine, the anchored weighted stack transferred its complete state fit exactly from length 16 to 512, with forward receiver error 0.15745. The uniform comparator rose from 0.09050 to 0.11212. A fixed-angle-limit control with the same virtual mass and anchored shell reached 0.01214 at both lengths, at a parameter-dependent derivative bound. This isolates an accuracy cost attributable to universal angle rescaling and distinguishes exact transfer of an existing fit from quality of the fit.

# 6. Scope and prior art

The recoverability theorem, the temporal cut bounds and the depth-uniform certificate establish intermediate results toward a general Fully Invertible Transformer. Candidate performance varies with target geometry. Improvements on supplied graphs leave open robust graph discovery, finite-depth directional capacity and broadly competitive density modelling. The flow-closure approximation result leaves practical depth open. Lean checks the fibre-level inverse identities, bijectivity equivalence and receiver factorization. The ambient Jacobian, topology, approximation and statistical results use conventional proofs and independent numerical checks.

The design uses established circle Möbius maps, hyperbolic boosts and collective Hamiltonians. [Rezende et al.](https://proceedings.mlr.press/v119/rezende20a.html) use circle maps in normalizing flows, [Kato and Pewsey](https://doi.org/10.1093/biomet/asv003) give bivariate Möbius-induced circular laws, and [Marvel, Mirollo and Strogatz](https://arxiv.org/abs/0904.1680) relate exact oscillator dynamics to Möbius actions. [Pierce](https://arxiv.org/html/2611.11061v1#S4) uses amplitude-conditioned symplectic changes of chart. [Sparse Sinkhorn Attention](https://proceedings.mlr.press/v119/tay20a.html) uses content sorting. Priority for the joint recoverability, balanced updates and smooth recomputed matching combination remains open.

Nonlinear manifold widths and real-valued communication transcripts supply mathematical precedents for the dimension bounds. ButterflyFlow contains static paired rotations. The narrower paired contribution is the globally conditioned and exactly recovered angle on distinct value channels, together with the scoped stability result. The routing estimates use established spectral and Gaussian contrast objectives with a conditional phase moment specific to the teacher. [Communication complexity](https://www.mit.edu/~jnt/Papers/J047-93-luo-algebr.pdf) · [ButterflyFlow](https://proceedings.mlr.press/v162/meng22a.html)
