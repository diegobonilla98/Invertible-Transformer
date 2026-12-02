# Independent review of radial and projective pair transport

## Findings

The analytic inverses, complete Cartesian log-determinants and global derivative bounds of both damped mixers hold in real arithmetic under their stated strength assumptions. I independently checked the inverse normalization and the complete three-mode stack. The odd-length mixer explicitly copies one slot per head while drawing context from its energy. The cover schedule ensures that each head slot is paired at least once by depth two for \(N\ge2\). The historical MNIST pilot uses a different schedule. The full-stack numerical evidence below is CPU evidence.

## Complementary radial action

For a fixed packed pair \((x,y)\), put \(r=\|x\|^2\), \(s=\|y\|^2\), \(S=r+s\), \(\rho=S/(1+S)\), \(p=r/(1+S)\), \(A=1+c\rho\) and \(B=1+cp\). The applied factors are \(\sqrt{A/B}\) and \(B^{-1/2}\). The identity \(Ar+s=SB\) preserves the pair total, hence all readout inputs, including the total of an odd slot packed with a zero partner. Where \(S>0\), \(u=r/S\) changes to \(Au/[1+(A-1)u]\). Its inverse is the same fractional-linear form with \(A^{-1}\). Swapping the two endpoint groups before and after the original transformation realizes that inverse because \(1-M_A(1-u)=M_{1/A}(u)\). The swap is applied in the coordinate layout after the partner-feature roll. Its conjugate on original coordinates is still an involution. This matches the implementation's two swaps and preserves an odd tail and its context. Smooth Cartesian quantities give the same result at zeros.

At fixed \(S\) the share derivative is \(A/B^2\). The measure in squared endpoint radii and angles carries \(r^{d/2-1}s^{d/2-1}\), up to constants, with an additional \(S\) from changing \((r,s)\) to \((S,u)\). Turning the share derivative into a Cartesian determinant therefore gives

\[
J=(A/B^2)(A/B)^{d/2-1}(1/B)^{d/2-1}=A^{d/2}B^{-d}.
\]

Placement of all totals first makes the differentiation through attention block triangular. The result includes derivative terms through \(c\); they are off the diagonal in these local coordinates. Positivity and continuity give the same determinant on zero sets, including scalar endpoint groups. The inverse swaps have absolute determinant one. [Radial derivation](../proofs/derivations/radial_pair.md) · [Radial implementation](../src/candidates/radial_pair.py)

## Projective action

With \(m=2d\), \(z=(x,y)\), \(L=I+\gamma ab^\top\), and \(\gamma=c\rho\), the actual map is \(R Lz/\|Lz\|\) when \(R=\|z\|>0\). The denominator factor

\[
B=1+2c(a^\top z)(b^\top z)/(1+S)
  +c^2\rho\|a\|^2(b^\top z)^2/(1+S)
\]

equals \(\|Lz\|^2/S\) and establishes a smooth extension \(Lz/\sqrt B\) across zero. The normalization branch used for \(\rho>1/4\) computes this same function by dividing two scaled squared norms. The origin-normalized formula and the ratio agree analytically across that branch boundary. The detached scale in the implementation is algebraically irrelevant before rounding and its derivative is zero in the scale direction.

Recovered totals yield the same \(c\) and \(L\). The Sherman–Morrison inverse coefficient is \(c'=-c/(1+\gamma b^\top a)\), matching the code. It can individually exceed the forward strength bound in magnitude, as expected, while \(L^{-1}\) remains well defined. The singular-value bound on \(L^{-1}\) follows from that of the original \(L\). For any invertible \(M\), the normalized actions satisfy \(P_{M}P_L=P_{ML}\) on the unit sphere; the positive intermediate norm cancels. This gives the two-sided inverse. On the tangent space at \(\omega=z/\|z\|\) the output derivative is \((I-\omega'\omega'^\top)L/\|L\omega\|\). Add the radial unit column \(\omega'\) and remove the tangential projections by column operations. The angular determinant is \(\det L/\|L\omega\|^m\). The radial volume factor cancels, so the complete Cartesian logdet is

\[
\log(1+\gamma b^\top a)-d\log B .
\]

All cross-group context derivatives are in the radial-to-angular block. At an odd tail the copied state adds an identity determinant factor even though its norm affects other angles. At the paired origin the Cartesian derivative is identity. [Projective derivation](../proofs/derivations/projective_pair.md) · [Projective implementation](../src/candidates/projective_pair.py)

## Independent conditioning check

In both cases the nonlocal readout \(h\) is bounded by one and is scaled by \(\eta_i=(1+R_i^2)^{-1/2}\) in the default damped implementation. The actual strength is \(c_i=\gamma_0\tanh(b_i+w_i\rho_i+\eta_i h_i)\), with \(|w_i|\le1\). On the disjoint packed groups, including the odd tail with a zero partner,

\[
\|D\rho\|\le1,\qquad
\|\operatorname{diag}(R)D\rho\|\le\tfrac12,\qquad
\|\operatorname{diag}(R)Dp\|\le2,\qquad
\|\operatorname{diag}(R)D\eta\|\le1 .
\]

These follow by differentiating each scalar statistic. The cross-group term is bounded by \(L_h\) because \(R_i\eta_i\le1\). Thus \(\|\operatorname{diag}(R)Dc\|\le\gamma_0(3/2+L_h)\), and \(\|\operatorname{diag}(R)D(\rho c)\|\le\gamma_0(2+L_h)\). This independently verifies the factors entering the quoted radial and projective forward and inverse bounds. Setting the damping flag to false removes this step. A coefficient can then have fixed sensitivity to a remote group while the differentiated output multiplies it by an arbitrarily large local radius.

The normalized softmax and positive linear readouts do admit a fixed-width, fixed-parameters \(L_h\) independent of length. Bounded logits imply attention entries \(O(1/P)\) over \(P\) groups. Their row and column sums are bounded independently of \(P\), giving a bounded \(\ell_2\) norm for the value and key derivative terms. The query derivative contributes row-local blocks. Fixed projections and the readout add factors depending on their weight norms. The layer bounds are uniform over inputs and length at fixed weights. They are not uniform over learned weight norms or depth.

The actual FeatureTransport is a shared orthogonal Cayley rotation, positive affine feature scale and bias, and scalar warp \(w_a(x)=x\sqrt{(1+ax^2)/(1+x^2)}\). For \(u=x^2\), \(v=w_a(x)^2\) obeys \(au^2+(1-v)u-v=0\). Its nonnegative root gives \(u/v=2/(1-v+\sqrt{(1-v)^2+4av})\). For \(v\ge1\) factoring out \(v\) gives \((1-1/v+\sqrt{(1-1/v)^2+4a/v})/(2a)\). Both branches in the code are correct and agree at \(v=1\). The warp derivative is the product of \(\sqrt{(1+au)/(1+u)}\) and \((1+2au+au^2)/[(1+u)(1+au)]\). The first factor lies between \(\min(1,a)^{1/2}\) and \(\max(1,a)^{1/2}\), and the second between \(\min(1,a)\) and \(\max(1,a)\). Since \(a\in[e^{-0.9},e^{0.9}]\) and the affine scale is in \([e^{-1},e]\), both derivative and inverse derivative norms are at most \(e^{2.35}\) in real arithmetic. Each stack bound follows by multiplying its feature and mixer factors. The angular-amplitude variant also uses the radius-balanced relative-angle bound. [FeatureTransport](../src/architectures/fit.py) · [Balanced edge proof](../proofs/derivations/edge.md#p3-conditioning-and-the-radius-balanced-split)

## Actual stack and odd-length scope

A block applies FeatureTransport and the configured pair mixer. The angular-amplitude mixer composes the radial and radius-balanced relative-angle pair actions. For all three modes SequenceFlow reverses block order and each sublayer on inversion, summing the correct signed log-determinants. The feature map may change norm and has freely learned bias, so mixer-only norm and sign invariants below do not by themselves restrict the full stack. Mixer-only projective interactions transfer two-endpoint directions inside each pair, while in a single layer a remote pair is observed through its total. A remote pure angular change at fixed totals leaves every other pair's controller unchanged. The dense feature Cayley solve gives \(O(D^3+ND^2)\) arithmetic per block in addition to the linear-in-length pair computation at fixed widths.

For odd \(N>1\), each head exposes one unchanged mixer slot as context. Its norm goes through the same attention projections as a matched group norm. An explicit two-feature, three-token linear-attention witness with zero queries and keys and tangent value depending on the total gave norms \(0.01933\) and \(0.01897\) for the radial and projective derivatives from tail to paired outputs. The reverse blocks were zero and the tail was exactly copied. The full block can still change its tail row through FeatureTransport.

The current cover schedule begins with two adjacent matchings at shifts zero and one. For odd \(N=2m+1\), their unmatched token indices in head \(h\) are \(2m+h\) and \(h\) modulo \(N\), hence distinct. The union of these first two token graphs is a path at odd lengths and connected at even lengths. This is coverage of token edges. Learned directions and readout parameters determine the actual nonzero derivatives. At depth one an odd mixer still has tails, and at \(N=1\) all pair mixers are identity, leaving the rowwise feature map.

The historical pilot schedule uses an adjacent, a bipartite, and an adjacent matching at shifts zero, one and six. At \(N=3\) their unmatched token is \(2+h\) modulo three in all three stages. With \(H=1\), that entire token's output is independent of other tokens through depth three, even though its radii condition earlier outputs. A CPU check measured exactly zero reverse cross-block through pilot depth three and a nonzero block at depth four. The cover schedule had a nonzero reverse block already at depth two, around \(0.0340\) in the same seeded test. Historical MNIST extension results still use the pilot schedule by explicit configuration. New defaults should be evaluated under the cover schedule when comparing held-out lengths or reporting performance. [Architecture](../src/architectures/pair_transformer.py) · [Pilot experiment configuration](../experiments/stage_d_mnist_extension.py)

## Fixed-matching obstruction at arbitrary depth

Use the same packing of feature groups and token pairs in every layer and use only projective pair mixers. Each fibre is defined by a fixed vector \(\mathbf{s}\) of pair energies and any fixed tail totals. On this fibre every attention readout is fixed. For edge \(e\), any depth realizes just

\[
\omega_e\mapsto
 P_{L_{e,k}(\mathbf{s})\cdots L_{e,1}(\mathbf{s})}(\omega_e).
\]

This statement is an upper bound on the function class, independent of which matrix products are reachable by the shared parametrization. The map is equivariant under independent antipodal reversal of each complete packed pair, since every \(P_L\) is odd and all readouts are functions of invariant totals. It preserves the full joint law of \(\mathbf{s}\) for any base. If the base is an isotropic Gaussian, conditioned on all pair energies, the input directions are independent and uniform. The output directions are therefore conditionally independent and each follows an angular central Gaussian distribution with shape \(\Sigma_e(\mathbf{s})=L_eL_e^\top\). This is the direction of a centered Gaussian with that covariance and has uniform-sphere density proportional to

\[
|\det \Sigma_e|^{-1/2}(\omega^\top \Sigma_e^{-1}\omega)^{-m/2}.
\]

Unconditional directions can depend on one another through shared radii. Unconditional norm differences bound total-variation error from below by data processing. Any non-antipodally symmetric target also has a total-variation lower bound, at least half the distance from that target to its own antipodal image. [Tyler, Angular Central Gaussian, Biometrika 1987](https://doi.org/10.1093/biomet/74.3.579) · [Fisher-Bingham-like normalizing flows, Section 3.2](https://arxiv.org/html/2510.04762v1#S3.SS2)

There is an obstruction even when the target has exactly the same total law and respects antipodal symmetry. Let one pair's conditional direction at every total have smooth strictly positive even density \(q(\omega)\) proportional to \(1+\epsilon \omega_1^2\omega_2^2\), with \(\epsilon>0\). Its maxima are four isolated points in the first two coordinate dimensions. For a nonconstant angular central Gaussian, the maxima form the unit sphere in the minimum eigenspace of the inverse shape matrix. A one-dimensional eigenspace yields two maxima, while higher-dimensional eigenspaces give continuous sets. Thus \(q\) is outside the family. It is also outside the family's total-variation closure. To see this, normalize every shape matrix to trace one and take a converging subsequence in the compact positive semidefinite trace-one set. For common standard Gaussian \(g\), \(\Sigma_n^{1/2}g/\|\Sigma_n^{1/2}g\|\) converges almost surely to the direction under the limiting nonzero positive semidefinite matrix. A positive definite limit yields another angular central Gaussian. A singular limit gives a distribution supported on a proper subsphere. Neither can equal this everywhere-positive \(q\). Thus its total-variation distance from all angular central Gaussians is bounded below by some positive constant. When target and model use the same total law, disintegration integrates this uniform conditional gap into a global positive TV gap at every depth.

Varying matchings removes the specific conserved pair-energy tuple and the conditional projective product argument. Without feature transport it still preserves the total Frobenius norm and global antipodal symmetry. Shared learned feature warps, affine scales and biases remove those premises in the actual stack. This argument makes no density-universality or approximation-efficiency claim for the full architecture.

## Numerical audit and precision limitations

A Python 3.11 CPU FP64 audit with initial seed 20261203 exercised all three actual stack modes, at \((N,D,H,\mathrm{depth})=(3,4,2,4),(5,4,2,3),(4,6,1,2)\). It perturbed initially neutral affine, warp and local parameters with independent normal noise of standard deviation \(0.23\), introduced a zero feature pair, and used independently sampled outputs for the reverse roundtrip. Across the cases the maximum discrepancy over both roundtrips, both full explicit autodiff log-determinants and the inverse Jacobian product was \(3.78\times10^{-15}\). The maximum two-direction input or parameter directional derivative error was \(2.18\times10^{-9}\). A separate shape test used two batch axes of sizes two and three. The branch boundary test at \(y=(1,-1)\) with warp shape \((0.63,-0.84)\) reconstructed exactly at the reported FP64 precision, had zero reported logdet cancellation and directional errors below \(2.84\times10^{-11}\). [Executable mixer checks](../experiments/radial_pair_checks.py) · [Executable projective checks](../experiments/projective_pair_checks.py) · [Shared Jacobian evaluator](../src/evaluators/mathematics.py)

Two initial CPU numerical counterexamples led to changes now present in the implementation. First, direct conversion of entire models and inputs to FP16 or BF16 originally failed in the feature Cayley solve with the corresponding unsupported CPU LU dtype. FeatureTransport now promotes its computation to FP32 and returns the state in the input dtype and the logdet in its working precision. In a follow-up \(N=17,D=4,H=2,\mathrm{depth}=4\) audit with batch four and perturbed weights, all three full modes completed both roundtrip directions. The worst relative reconstruction error across modes was \(7.42\times10^{-4}\) for FP16 and \(7.24\times10^{-3}\) for BF16. The respective maximum absolute logdet cancellations over full sequences were \(4.40\times10^{-3}\) and \(3.08\times10^{-2}\). These tests use FP32 internal computations and repeated state rounding, with no CUDA result implied.

Second, the constructor admits strengths arbitrarily close to one in real arithmetic. With FP32 and a limit of \(1-10^{-10}\), strength and normalized energy can both round to one. For a one-feature layer, input \((10^8,0)\), and a very negative local bias, the initial radial forward returned nonfinite values. So did projective when its read and write directions approached the first basis axis. The implementation now promotes to FP64 when the configured strength margin is below 32 FP32 epsilons. The follow-up test reproduced the same witness parameters and observed finite outputs and determinants, exact displayed state recovery, and zero displayed logdet cancellation for both mixers. This checks the selected witness. A mathematically admissible margin close to one still permits very poor conditioning, and finite-precision global guarantees do not follow from the real-arithmetic proof.
