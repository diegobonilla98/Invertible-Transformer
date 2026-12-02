# Extensive phase interactions on a banked cycle

## Independent exact teacher

Let \(N=2m\), with even \(m\ge4\). Use two banks of \(m\) complex planes, indexed by \(0,\dots,m-1\) and \(m,\dots,2m-1\). Bankwise indices are cyclic. For \(\sigma_i=(-1)^i\), define the \(m\) angular characters

\[
\chi_i=(\theta_i-\theta_{i-1})+\sigma_i(\theta_{m+i}-\theta_{m+i-1}),\qquad \chi=K\theta\pmod{2\pi}.
\]

Each row of \(K\) has four unit-magnitude coefficients. Two neighboring rows share two physical coordinates a distance \(m\) apart, and their inner product is \(-1-\sigma_i\sigma_{i+1}=0\). Other rows have disjoint support, so \(KK^\top=4I_m\). Each coordinate belongs to two character supports. In particular these are \(m=N/2\) overlapping interactions, each containing a cross-bank dependency at distance proportional to length.

The base makes independent scale choices \(\{0.55,1.52\}\) for the two banks. Given these scales, the real and imaginary parts are independent centered Gaussians of that bank's scale. The phase law conditional on all observed radii is uniform Haar measure on the full torus. The matrix \(K\) is integer and full row rank, so its torus homomorphism is surjective, and pushforward of Haar is Haar. One can also prove this by integrating \(e^{i k^\top K\theta}\), which has zero expectation for every nonzero \(k\in\mathbb Z^m\) since \(K^\top k\ne0\). Thus the preimage characters are independent uniform conditionally on the radii.

Each center \(A_i(r)\) is a complex coefficient determined by positive-radius descriptors. The implementation uses bounded \(\tanh\) responses to two bank means of \(r^2/(1+r^2)\), a product of local contrasts, and a phase consisting of a hidden axis selected by parity plus an optional smooth local rotation. For \(S_i\) the four-plane support, it multiplies the center by

\[
G_i(r)=\frac{1}{\sqrt{1+d\sum_{j\in S_i}r_j^2}}\,
\prod_{j\in S_i}\frac{r_j}{\sqrt{f^2+r_j^2}} .
\]

The Poisson density \(p_A(u)=(1-|A|^2)/|1-\bar A u|^2\) on the unit circle is the image of uniform under the disk Möbius map \(u\mapsto (u+A)/(1+\bar A u)\). Its branch-safe angular increment is \(\Delta_i=-2\arg(1+\overline A_i e^{i\chi_i})\). Its inverse negates \(A_i\). The oracle lifts these increments with

\[
B'=\frac{K^\top}{4}+\frac{\eta}{m}v\mathbf1^\top,\qquad
v_j=\mathbf1_{\{j<m\}},\qquad KB'=I_m,\qquad \theta'=\theta+B'\Delta.
\]

The constant-on-bank term is an independent choice of lift gauge and leaves all characters unchanged. It can change the ambient samples even at the same base phase. The radii are fixed and the output recovers all centers, so reversing the character maps restores the physical angles by the same lift. The angular derivative is \(I+B'\operatorname{diag}(\Delta_i')K\). The determinant lemma gives the product of the scalar angular Jacobians, so the exact conditional density relative to uniform at the observed state is

\[
p_r(\theta)=\prod_i p_{A_i(r)}(e^{i\chi_i}).
\]

In the full Cartesian Jacobian, radius derivatives only enter an off-diagonal block and the unchanged radial volume factors cancel. Bias toward the origin in \(G_i\) gives the smooth Cartesian expression \(r_j e^{i\theta_j}/\sqrt{f^2+r_j^2}=z_j/\sqrt{f^2+|z_j|^2}\), removing the polar singularity before computing the increment. The guarded forward, inverse and determinant extend by continuity to zero planes. The null term is an oracle comparison gauge and can rotate a large idle plane due to increments elsewhere. Deployment conditioning bounds for a local lift do not follow from this oracle.

For Haar as the phase control, the conditional KL gap is \(H=\sum_i h_i\), where \(h_i=-\log(1-|A_i|^2)\). The default bounded responses and positive finite guards give a strictly positive asymptotic mean \(h_i\) for each parity. To see this, condition on the two bank scale choices, hold the four supported radii in the expectations, and let the other radii grow in number. The empirical bank means converge to the means of their scale laws. The local contrast product remains nonconstant with positive density in a neighborhood, so the limiting response is nonzero on a set of positive probability for the default nonzero local gain. Dominated convergence applies since the strengths are strictly below one. This proves an extensive expected gap \(E H=\Theta(N)\) for this configured teacher, as well as a pointwise upper bound proportional to \(N\).

## Exact controls by phase scopes

The torus Fourier coefficients of \(p_r\) are supported on \(K^\top k\) for \(k\in\mathbb Z^m\). A coefficient is a product of the corresponding moments of the independent Poisson kernels. Fourier support surviving projection onto physical positions \(S\) is obtained by requiring \(K^\top k\) to vanish wherever the scope omits a plane. Its two physical entries at edge \(i\) are

\[
(k_i-k_{i+1},\ \sigma_i(k_i+k_{i+1})).
\]

An omitted first-bank position forces \(k_i=k_{i+1}\), an omitted second-bank position forces \(k_i=-k_{i+1}\), and omitting both forces both entries zero. The signed equality graph gives the exact eligible row set \(U(S)\). A connected component can carry a nonzero row frequency precisely when it contains no forced-zero vertex and the equality signs are consistent. When permitted, frequencies \(\pm1\) on the component suffice even though the full Fourier analysis permits arbitrary integers.

If a model's conditional log score is a sum of arbitrary phase functions on scopes \(S_f\) and an arbitrary radius-only term, let \(U=\bigcup_f U(S_f)\), possibly evaluated at separately fixed radii. Form \(p_U\) by setting centers outside \(U\) to zero. The Fourier rule shows that \(p_r\) and \(p_U\) agree on every score function's phase marginal, since all retained Fourier terms have \(k_i=0\) for \(i\notin U\). With the same conditioning radii and normalized model phase density \(q_r\),

\[
D(p_r\|q_r)=\sum_{i\notin U}h_i+D(p_U\|q_r).
\]

The lower bound follows and is attained by \(p_U\) whenever the declared score family can represent it. For a contiguous cyclic window of length \(<m\), the scope has no complete bank-pair index and misses both entries at at least one edge. The forced zero propagates around the entire cycle, making every such conditional marginal uniform. Any collection of score scopes of this type has exact optimum equal to Haar. The bound assumes the complete log-score scope claim, including all inverse or forward light-cone dependencies of a model. An operation that changes radii or reads foreign phases can invalidate a claimed scope decomposition.

An independent-banks control may access the entirety of each bank's phase vector and all radii in both factors. Its minimal KL is the joint phase entropy deficit less the two bank marginal entropy deficits. With only the first bank observed, the second is absent and surviving \(k_i\) are proportional to \(\sigma_i\). The first-bank marginal is a single Poisson kernel pulled back to the character \(2\sum_i\sigma_i\theta_i\), with center \(\prod_{i\text{ even}}A_i\prod_{i\text{ odd}}\bar A_i\). For the second bank the missing first bank implies constant \(k_i\), giving character \(2\sum_i\sigma_i\theta_{m+i}\) and center \(\prod_i A_i\). Both have magnitude \(\prod_i|A_i|\). Thus the exact conditional gap of the best bank-factorized model is

\[
\inf_{q_U q_V} D(p_r\|q_U q_V)
=H+2\log\left(1-\prod_i|A_i|^2\right).
\]

The small correction is exponentially bounded in \(m\). For the independent control the optimum is the product of exact bank marginal densities, not generally uniform. This distinction matters at short sequences even though the correction is tiny at larger sizes.

## Identifiability and empirical recovery

The Fourier support of \(\log p_r\) consists of the primitive rays \(\pm nK_i\) for nonzero \(A_i\), with no collisions between different rows. This follows by the absolutely convergent expansion of \(-2\log|1-\overline A_i e^{i\chi_i}|\). Ideal conditional density therefore identifies each primitive row and its complex center up to row order and sign. For this banked cycle there is also a fourth-moment identification criterion without taking a logarithm. A nonzero physical vector \(v\in\{-1,0,1\}^N\) with at most four nonzero entries can lie in \(K^\top\mathbb Z^m\) only if it equals \(\pm K_i\). In fact each edge's pair of Fourier indices has the same parity. An edge carrying unit entries must carry two, and then one adjacent row coefficient is \(\pm1\) and the other zero. Two nonzero edge pairs are necessary and sufficient for one nonzero row coefficient. Combining different rows cannot form such a four-slot unit-signed frequency. Every marginal on three or fewer physical phases is in fact uniform. If a nonzero row-frequency vector uses a proper subset of rows, its two cycle boundaries require at least four physical entries. If it uses every row, each of the \(m\ge4\) edge pairs contributes at least one physical frequency.

The train-only diagnostic randomly permutes the positions within the second bank. It supplies the bank boundary and the first-bank cyclic-neighbor contrasts, plus the fact that a character has one second-bank ordered contrast. It scans every ordered second-bank endpoint pair, with no supplied dyadic or cross-bank permutation bank. Chiral orientation is inferred from which ordered second-bank contrast has nonzero support against each oriented first-bank contrast. Neighboring inferred edges intersect in the corresponding permutation entry. Exact population fourth moments exhibit this support after conditioning on any radial region with nonzero mean center. Unconditional complex means can cancel across the two bank regimes. Empirically the runner uses observable training medians of both bank means to separate four strata, measures weighted fourth-moment magnitudes, and estimates a separate complex response per stratum and inferred chirality by guarded moment regression. The hidden axes, true permutation, oracle scores and test labels enter evaluation only. The supplied radius guards and first-bank cyclic prior materially reduce the search.

At three independent seeds, the diagnostic recovers every oriented factor and permutation entry from \(10{,}240\) observations at 32 planes. A frozen tiling extension gives full oriented recovery also at 64 and 96 planes, with mean held excess \(0.00700\) nats per plane at 96. A wholly new arbitrary permutation at 64 cannot be inferred by tiling the old coordinates. The frozen control recovered zero oriented rows in each seed and had mean gap \(0.12923\). A separate unpaired calibration cohort for each new layout recovered all oriented rows and gave mean held gap \(0.00805\). No held sample was used to fit either graph or responses. A control that pools all radial observations recovered \(93.75\%\), \(96.88\%\), and \(100\%\) of oriented rows on the fresh layouts. Physically local second-bank candidates, reversed edge chiralities and ordinary pairwise contrasts remained well below true rows in the audited strata. The exhaustive offline scan costs \(O(Bm^3)\) arithmetic and \(O(Cm^2+m^3+Bm)\) storage with batch \(B\) and chunk \(C\). At the measured lengths the computation took about 0.04 seconds at 32 and 0.09 seconds at 64 on two CPU threads, excluding sample generation. This is a structure-recovery diagnostic under stated geometry, not an asymptotically efficient or zero-shot graph learner. [Runner](../../experiments/extensive_phase_moment_checks.py) · [Raw results](../../experiments/results/extensive_phase_moment_checks.json)

## Verification and scope of precedent

The teacher audit checks 4,352 scopes against explicit enumeration of signed Fourier frequencies, compares the full forward and inverse against an independent NumPy angle oracle, and checks complete ambient autograd determinants in both directions. The mean analytic phase gain is 0.5261 nats at length 8 and 72.1277 at length 1024, corresponding to 0.06577 and 0.07044 nats per plane. The audited likelihood consistency holds for both the uniform and optimal independent-bank controls within Monte Carlo error. [Teacher](../../src/evaluators/extensive_phase_cycle_teacher.py) · [Audit](../../experiments/extensive_phase_cycle_teacher_checks.py) · [Raw results](../../experiments/results/extensive_phase_cycle_teacher_checks.json)

Wrapped Cauchy variables and Fourier-selected toroidal densities are established. The scoped construction here supplies a specific extensive banked-cycle benchmark, an overlapping linear-time character lift and two exact obstructions for restricted phase models. The diagnostic studies a permutation hidden within a known geometric family. It does not claim priority for Fourier identification, circular Möbius laws, or unrestricted topology discovery. [Kato and Pewsey, toroidal wrapped Cauchy family](https://doi.org/10.1093/biomet/asv003) · [Kato, Pewsey, and Jones, Fourier circulas](https://link.springer.com/article/10.1007/s11749-021-00790-y)
