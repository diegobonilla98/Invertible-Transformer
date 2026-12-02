---
title: "Recoverable Context in Invertible Sequence Transforms"
subtitle: "Exact Jacobians, geometric constraints, and relative-phase transport"
date: "2 December 2026"
geometry: margin=23mm
fontsize: 11pt
colorlinks: true
---

# Abstract

We study exact sequence transformations whose learned interactions can be recomputed from the output. An equivariant statistic gives a quotient-level condition for invertibility and a factorization of the full nonlinear determinant. The result applies at singular fibres and exposes a restriction of the orthogonal-attention seed: its feature Gram and token-space column span remain fixed. Positional conjugation and a shared analytic scalar warp give a fixed-dimension approximation theorem. A practical construction jointly moves paired endpoints by a Möbius map of their relative phase. When the matching is supplied, it reaches 0.000318 excess nats per coordinate against an exact synthetic oracle. With the graph and transport fixed and remote gain varied, softmax attention achieves 0.00380 excess nats compared with 0.01592 for pooled context. Matched attention coupling still leads on the MNIST pilot. These results establish exact contextual primitives and identify stable routing and finite-depth density modelling as unresolved requirements.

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

# 4. Experimental evidence

The numerical evaluator forms the full Jacobian with automatic differentiation. It tests both round trips on independent inputs, the inverse Jacobian product, the two logdets and derivatives with respect to inputs and parameters. Cases include zero, repeated tokens, rank-one input and large-scale input. It measures conditioning by singular values and deliberately optimizes parameters and inputs to find larger distortion. The code and recorded cases accompany this report.

![Three-seed supervised and density pilots. Bars are means and error bars are sample standard deviations across training seeds.](experiments/plots/stage_bc_pilot.png){width=100%}

Gram-Cayley reached forward NMSE 0.000333 on a teacher with its score geometry. Positional fibre led on the separately generated positional rotation at 0.05085. Matched attention coupling performed better on delayed-token recovery and both density tasks. For sequence-mixture likelihood, the matched coupling gap was 0.07367 nats per coordinate, compared with 0.19556 for Gram-Cayley and 0.18671 for the positional fibre.

![Phase transport with a supplied graph. Error bars show sample standard deviation over three training seeds. The oracle uses the balanced two-endpoint action with analytically chosen strength.](experiments/plots/stage_e_relative.png){width=100%}

The 378-parameter relative-phase model reached 0.000318 excess nats per coordinate on held-out data. The graph-informed affine comparator had 392 parameters and reached 0.031752. Wrong token or feature matchings left about 0.0884 excess nats. The exact oracle matched teacher log density pointwise in small FP64 tests to better than \(10^{-13}\). This isolates a benefit from the relative-phase geometry when the graph is given and explicitly demonstrates the graph dependence.

The graph-informed affine comparator has a population diagonal-conditional-Gaussian floor of about 0.02705 nats per coordinate for this teacher, by numerical integration of its optimal conditional first and second moments. Much of the gap is explained by its restricted likelihood class. The correct angular map with a single scalar coefficient can represent the teacher, so this first comparison alone does not establish a need for attention.

On the independently implemented content-sorted teacher, a three-key training-data likelihood search selected the correct radial key in all three seeds. The fitted model had 0.000103 excess nats per coordinate. Gradient-only training started at equal weights and recovered more than 98% of active test routes in two seeds. The third recovered 3.95%. Here the bank contains the true key, and the teacher induces the same sparse sorted-matching structure as the candidate.

To isolate the conditioner we generated a second phase teacher whose gains change sign with pair-dependent attention over remote edge radii. All learned models use the same supplied graph, balanced circular action and 366 trainable parameters. At 16 tokens, local, pooled, linear and softmax conditioning had mean excess nats per coordinate of 0.03378, 0.01592, 0.01214 and 0.00380, respectively, over three seeds. The corresponding sample standard deviations were 0.00057, 0.00096, 0.00113 and 0.00088. Holding the selected pair fixed while changing remote radii can flip the target gain. The teacher favors the ability to represent a softmax interaction and does not establish general task superiority.

On all 10,000 official MNIST test images, mean uniform-dequantization upper bounds after 500 updates were 1.851 bits per pixel dimension for matched attention coupling, 1.951 for mean-mode torus, 2.190 for balanced edges and 2.221 for feature-only transport. Every model used the same exact logit chart and four blocks. The comparison spans three seeds, four-by-four raster patches, a Gaussian base, and modest model sizes. This pilot supports the importance of a richer amplitude and feature transport for public data. [TorchVision MNIST source](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py) · [Uniform dequantization comparison](https://proceedings.mlr.press/v97/ho19a.html)

A matched follow-up found 2.226 bits per dimension for complementary radial blocks, 2.205 for their angular composition, and 2.170 for the projective operator. A controlled synthetic teacher with both phase and amplitude changes showed 0.00555 excess nats per coordinate for the composition and 0.00587 for the angular-only model. Their seed spreads exceed this difference. The validated amplitude mechanism therefore gave no clear advantage in these pilots.

At batch eight, length 4,096 and width 64, linear angular attention took 3.53 ms forward and 3.46 ms inverse on an RTX 4050 Laptop GPU. The corresponding softmax operator took 33.55 and 33.66 ms. The linear operator used 236.53 MiB extra tensor memory through backward, compared with 196.50 MiB for efficient SDPA in the softmax variant. Ordinary SDPA led at length 16. These are matched-shape operator timings across different function classes, separate from likelihood.

# 5. Scope and prior art

The recoverability theorem, its full Jacobian, and the matched graph transport establish concrete intermediate results. The present evidence does not establish a competitive general Fully Invertible Transformer. Candidate performance varies with the target geometry. Improvements on a supplied graph leave open robust graph discovery, finite-depth directional capacity and broadly competitive density modelling. The flow-closure approximation result gives no practical depth estimate. The available Lean proof covers fibre-level inversion and bijectivity. The Jacobian, approximation, routing and statistical results use conventional proofs and independent numerical checks.

The design uses established circle Möbius maps, hyperbolic boosts and collective Hamiltonians. [Rezende et al.](https://proceedings.mlr.press/v119/rezende20a.html) use circle maps in normalizing flows, [Kato and Pewsey](https://doi.org/10.1093/biomet/asv003) give bivariate Möbius-induced circular laws, and [Marvel, Mirollo and Strogatz](https://arxiv.org/abs/0904.1680) relate exact oscillator dynamics to Möbius actions. [Pierce](https://arxiv.org/html/2611.11061v1#S4) uses amplitude-conditioned symplectic changes of chart. [Sparse Sinkhorn Attention](https://proceedings.mlr.press/v119/tay20a.html) uses content sorting. Priority for the joint recoverability, balanced updates and smooth recomputed matching combination remains open.
