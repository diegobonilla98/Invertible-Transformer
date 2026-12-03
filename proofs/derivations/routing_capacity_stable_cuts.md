# Stable routing across mixed local and global cuts

Exact differential rank can overstate how many independent donor directions a receiver group can distinguish at finite distortion. The results here count singular values above a fixed positive threshold. They complement the [exact normalized moment bound](normalized_attention_cut_rank.md) and [shared-summary obstruction](shared_summary_obstruction.md).

## Mixed communication bound

Take a differentiable depth-\(L\) map and freeze its layer derivatives at a particular input trajectory. In layer \(\ell\), write \(J_\ell=M_\ell+U_\ell+E_\ell\). The block support of \(M_\ell\) describes all explicit local paths, including any designated hard routes. The term \(U_\ell\) describes differentiation through shared summaries and has rank at most \(k_\ell\). The remaining term obeys \(\|E_\ell\|_{\mathrm F}\le b_\ell\). These hypotheses are on actual derivatives, including the derivatives of gates and route weights. Discrete switching requires a smooth region or a verified smooth extension with the stated support.

In the graph of the \(M_\ell\), take a separator of donor inputs \(B\) from receiver outputs \(A\). Let \(s\) be the sum of the separator node dimensions. The local-only cross block \(M=(M_L\cdots M_1)_{A,B}\) has rank at most \(s\). To see this, treat the separator node values as new inputs to their descendants, cutting their incoming edges. The receiver values then depend on the original donor values solely through those separator node values, since every remaining donor-to-receiver path was cut. The claim also applies to edge-specific messages by representing the messages as explicit nodes. In a one-layer direct graph, any set of donor or receiver endpoints covering all crossing edges is a separator. Counting every nominal crossing edge can be unnecessarily loose.

The product difference telescopes as

\[
J_L\cdots J_1-M_L\cdots M_1
=\sum_{\ell=1}^L
  (J_L\cdots J_{\ell+1})(U_\ell+E_\ell)(M_{\ell-1}\cdots M_1).
\]

The \(U_\ell\) terms have total rank at most \(\sum_\ell k_\ell\). For the \(E_\ell\) terms put

\[
b=\sum_{\ell=1}^L
 \|J_L\cdots J_{\ell+1}\|_{\mathrm{op}}\,
 b_\ell\,\|M_{\ell-1}\cdots M_1\|_{\mathrm{op}} .
\]

Their sum has Frobenius norm at most \(b\), including after restricting to the cut. For any \(\delta>0\), the receiver-by-donor Jacobian block therefore has at most

\[
s+\sum_{\ell=1}^L k_\ell+\left\lfloor b^2/\delta^2\right\rfloor
\]

singular values at least \(\delta\). Indeed the sum of squared singular values beyond the indicated rank \(s+\sum k_\ell\) is at most \(b^2\) by best low-rank approximation in Frobenius norm. This is a fixed-trajectory result. It also gives sequence-length-uniform bounds when the depth, summary dimensions, and propagator norms are controlled uniformly. It places no bound on a sparse matching with a linear-capacity separator, even when each row has only one crossing edge.

## Diffuse normalized attention contributes only bounded stable capacity

Suppose one head uses normalized positive weights \(p_{ij}=\operatorname{softmax}_j(s_{ij})\), values \(v_j=v(x_j)\), and a local donor and receiver score \(s_{ij}=s(x_i,x_j)\). With the raw receiver \(x_i\) fixed, for \(j\ne i\) the exact donor derivative of \(c_i=\sum_j p_{ij}v_j\) is

\[
D_jc_i=p_{ij}\left[Dv_j+(v_j-c_i)D_j s_{ij}\right].
\]

Assume \(\|v_j\|_2\le V\), \(\|Dv_j\|_{\rm F}\le B_V\), \(\|D_js_{ij}\|_2\le B_S\), and a subsequent receiver-local readout with operator norm derivative \(B_G\) in its context argument. Then each remote block has Frobenius norm at most \(C p_{ij}\), \(C=B_G(B_V+2VB_S)\). The same proof applies to other strictly positive normalized kernels with \(s_{ij}\) their log weights. The factor \(p_{ij}\) already accounts for differentiation of the denominator.

Any designated subset of the remote blocks has squared Frobenius norm at most \(C^2\sum_{(i,j)}p_{ij}^2\). If its maximum row probability is at most \(a/n\), the sum is at most \(a\) across at most \(n\) receiver rows. With \(\max_j s_{ij}-\min_j s_{ij}\le\Delta\), one can take \(a=e^\Delta\). Consequently with fixed feature/head widths and derivative constants, an isolated diffuse dense head has only \(O(\delta^{-2})\) singular values above \(\delta\) when the score ranges stay fixed. Achieving \(\Omega(n)\) such directions with a single such head requires a score range growing at least as \(\log n-O(1)\), or escaping another assumption. In particular exact rank of a dense normalized softmax is insufficient.

One can assign heavy entries to \(M_\ell\), send pooled moments through \(U_\ell\), and bound the remaining positive normalized tail in \(E_\ell\). Only dependencies of the assigned components count. A denominator can give remote derivatives of a designated local output through its global scores. Those derivatives must be included through the exact formula or separately paid for in the transcript. A receiver query depending on donor variables creates another derivative path. Disjoint exact local kernels can attain extensive capacity when their graph separator is extensive. If the graph has a small separator and the remaining normalized tail stays diffuse, the bound forbids extensive stable capacity at fixed depth. Pairwise context is not itself a low-dimensional shared summary, so the exact rank theorem alone cannot give this conclusion.

## Centered signed dense carrier

Let \(n\ge4\), \(m\) be the next power of two at least \(n\), and \(H\) the upper-left \(n\times n\) submatrix of the orthonormal Sylvester Walsh matrix of order \(m\). Thus \(\|H\|_{\rm op}\le1\) and \(|H_{ij}|=m^{-1/2}\). Put \(Q=\mathbf 1\mathbf 1^{\mathsf T}/n\) and \(P=I-Q\). In the carrier with tied input and output lengths, let \(q,k\in[-1,1]^n\) be input-invariant descriptors, possibly varying across receivers and donors. At fixed descriptors the linear payload readout is

\[
C(v)=Qv+\lambda P W P v,\qquad
W=H+\rho\operatorname{diag}(q)H\operatorname{diag}(k),
\]

with \(\lambda>0\) and \(0<\rho<1\). Before centering the response to each donor is signed with magnitude between \((1-\rho)m^{-1/2}\) and \((1+\rho)m^{-1/2}\). The magnitudes respond separately to the receiver query and donor key whenever both descriptors vary and the relevant derivative is nonzero. This is a restricted bilinear modulation of a fixed positional carrier.

For general \(n\), take \(r=m/4\), the first \(r\) receiver rows \(A=\{0,\dots,r-1\}\) and donor columns \(B=\{r,\dots,2r-1\}\). These indices exist. The block \(H_{A,B}\) is half an orthonormal order-\(r\) Walsh matrix. When \(m=n\) one can instead use the two halves, \(r=n/2\), with factor \(1/\sqrt2\). In either case write \(H_{A,B}=\xi H_r\) with \(\xi=\sqrt{r/m}\). The descriptor modulation in this block has norm at most \(\rho\xi\), so all \(r\) singular values are at least \((1-\rho)\xi\). The correction \(Q+\lambda PWP-\lambda W=Q-\lambda QWP-\lambda WQ\) has rank at most two, also after restricting the cut. Hence \(D_B C_A\) has at least \(r-2\) singular values at least \(\lambda(1-\rho)\xi\). The centered entries are bounded by \(1/n+4\lambda(1+\rho)/\sqrt m\). The stable singular values force squared Frobenius mass \(\Omega(n)\) across the cut. The entry bound then implies that \(\Omega(n^2)\) entries of this cut have magnitude \(\Omega(n^{-1/2})\), by discarding entries below a sufficiently small multiple of \(n^{-1/2}\) and bounding the contribution of the rest.

The result applies to payload tangent directions that leave the query and key descriptors fixed. If the descriptor maps share the same underlying degrees of freedom as payload, this tangent subspace must be established or the relevant derivatives included. No claim follows for arbitrary positional cuts. The result uses signed coefficients of row sum one at fixed descriptors. Signed cancellations permit a much larger absolute row sum than the positive-head assumption.

## Conditioning obstruction and guarded realization

The linear content modulation can have a length-growing derivative even when its fixed-descriptor operator norm is uniformly bounded. At a power-of-two length choose distinct nonzero Walsh character indices \(i,b\), payload \(v=p_*\chi_b\), key \(k=\kappa\chi_{i\oplus b}\), and query \(q=0\). Here \(\chi_b=\sqrt n H e_b\), \(|p_*|\le1\), and \(0<\kappa\le1\). Both \(\chi_b\) and \(\chi_i\) have mean zero. The unmodulated transform of \(Pv\) is \(p_*\sqrt n\,e_b\), and the modulated key-side transform is \(p_*\kappa\sqrt n\,e_i\). Differentiating with respect to \(q_i\) gives

\[
\partial_{q_i} C_i=\lambda\rho p_*\kappa\sqrt n(1-1/n).
\]

The reference \(C_i=-\lambda p_*/\sqrt n\) is near zero, so a tanh placed after this complete readout still permits \(\Omega(\sqrt n)\) derivative growth. Independent scalar descriptors near this fixture give the same obstruction in a Cartesian implementation if their query derivative and the receiving motion's gain are bounded below independently of \(n\). This is a worst-case conditioning claim. It need not describe typical inputs to a fit.

Instead separately saturate the two responses before their receiver-dependent product:

\[
u=HPv,\quad w=H(k\odot Pv),\qquad
C(v,q,k)=Qv+\lambda P(\tanh u+\rho q\odot\tanh w).
\]

For regular Cartesian input \(z_i\in\mathbb C^2\) take two plane energies \(e_{ic}=|z_{ic}|^2/(1+|z_{ic}|^2)\). Use bounded \(C^1\) local query and key maps \(q_i=q(e_{i1}), k_i=k(e_{i1})\in[-1,1]\) with bounded derivative, and payload \(v_i=e_{i2}-1/2\). Rotating both planes of every token by the phase

\[
\phi_i=\eta(1+\|z_i\|^2)^{-1/2} C_i(v,q,k),\qquad
F(z)_i=e^{\mathrm i\phi_i}z_i,
\]

gives a differentiable bijection on \((\mathbb C^2)^n\). This is a simultaneous motion of all tokens. The plane energies and therefore all phases are recovered from the output, including at a zero plane. The inverse uses the same formula with \(-\phi_i\). In polar charts both radii are fixed and angular outputs are translations with an identity angular block. The radial block is identity, the polar volume terms cancel, and the full Cartesian determinant is one. Continuity extends the determinant across zero planes. Two fast Walsh transforms cost \(O(n\log n)\) arithmetic and \(O(n)\) workspace in either direction at this width. This is an analytical bound with no hardware comparison.

To bound the differential, let \(L_v,L_q,L_k\) be the corresponding dimension-independent Cartesian derivative norms. They exist as block-diagonal local maps. With \(\|v\|_\infty\le1/2\), centering gives \(\|Pv\|_\infty\le1\). Hence

\[
\|C\|_\infty\le \tfrac12+2\lambda(1+\rho),\qquad
\|DC\|_{\rm op}\le L_v+\lambda[(1+\rho)L_v+\rho(L_q+L_k)] .
\]

Indeed coordinatewise tanh is 1-Lipschitz and its output magnitude is at most one. Orthogonal projections and the truncated Walsh map have norm at most one. The receiver rotation derivative has magnitude \(\|z_i\|\) in its angle; with \(g_i=(1+\|z_i\|^2)^{-1/2}\), both \(\|z_i\|g_i\) and \(\|z_i\|\|Dg_i\|\) are bounded by one. It follows that \(\|DF^{\pm1}\|_{\rm op}\le1+\eta(\|C\|_\infty+\|DC\|_{\rm op})\) uniformly over radii and lengths. Integrating along Cartesian straight lines gives the same global Lipschitz bounds for both directions.

The guard retains extensive stable directions on a fixed product of annuli. Require \(|z_{ic}|\in[1/2,2]\) for both planes. Then \(|v_i|\le0.3\) and \(\|u\|_2^2\le0.09 n\). At most \(0.09n\) receiver rows can have \(|u_i|>1\). Restrict the earlier receiver block \(A\) to \(I=\{i\in A: |u_i|\le1\}\). At a fixed input vary only the donor second-plane radial directions. On the invariant payload coordinates the readout derivative is \(Q+\lambda P W'P\), where

\[
W'=\operatorname{diag}(\operatorname{sech}^2 u)H+
\rho\operatorname{diag}(q\odot\operatorname{sech}^2 w)H\operatorname{diag}(k).
\]

The cut \(H_{I,B}\) is a scaled row isometry. The main term of \(W'_{I,B}\) has every row singular value at least \(\xi\operatorname{sech}^2(1)\). The perturbation norm is at most \(\xi\rho\). For \(0<\rho<\operatorname{sech}^2(1)\), centering again loses at most two singular values, leaving at least \(r-\lfloor0.09n\rfloor-2\) directions with singular values at least \(\lambda\xi(\operatorname{sech}^2(1)-\rho)\). Donor radial coordinates multiply these values by at least \(0.16\), the smallest energy derivative on \([1/2,2]\). Projection onto receiver angular tangents supplies an additional factor at least \(\eta/\sqrt3\). A restriction and orthogonal projection cannot increase the singular values of the full Cartesian block. Thus the Cartesian cross-cut has \(\Omega(n)\) singular values uniformly bounded away from zero throughout the declared annuli. This conclusion neither needs a shrinking favorable input neighborhood nor asserts that every input outside the annuli has the same capacity.

The layer preserves both plane energies and their relative angle within each token, and leaves conditional uniform phase measure unchanged. The Walsh order supplies fixed positional geometry. Varying query and key amplitudes changes how that geometry is used while the formula retains the fixed matching geometry. Fast positional token mixing appears in FNet and factored shared statistics in associative attention. Hahn's bounded-logit sensitivity lemma supplies a direct precedent for \(O(1/n)\) per-token influence. Chiang and Cholak give length-dependent score scaling as a route outside fixed-score assumptions. The result here counts stable singular directions over a simultaneous cut, accounts for sparse local paths and finite shared summaries, and gives a signed recoverable witness. Literature priority for that combination remains open. [FNet](https://aclanthology.org/2022.naacl-main.319/) · [Associative attention](https://proceedings.mlr.press/v119/katharopoulos20a.html) · [Hahn, Lemma 5](https://doi.org/10.1162/tacl_a_00306) · [Chiang and Cholak](https://aclanthology.org/2022.acl-long.527/)

## Orthogonal channel routing with order-one selectivity

The scalar perturbation above uses small \(\rho\) to retain stable singular values. A two-channel payload can instead apply per-token orthogonal channel rotations before and after the same positional transform. Use \(O_q=\operatorname{diag}_i R(q_i)\) and \(O_k=\operatorname{diag}_j R(k_j)\) for real angles \(q_i,k_j\), with \(R\) the ordinary planar rotation. Write \(H_2=H\otimes I_2\), \(P_2=P\otimes I_2\), \(Q_2=Q\otimes I_2\), and define the radial saturation \(f(t)=t/\sqrt{1+\|t\|^2}\) on each two-dimensional carrier output. The centered readout is

\[
C(v,q,k)=Q_2v+\lambda P_2 O_q f(H_2 O_k P_2v).
\]

Without centering and at zero payload, the derivative block from donor \(j\) to receiver \(i\) is \(\lambda H_{ij}R(q_i+k_j)\). Its two singular values are \(\lambda|H_{ij}|\) for every descriptor setting. The query and key reallocate directions within each block while its gain is fixed. For example, take two donor roles with keys \(0\) and \(\pi/2\) and vary only the first payload coordinate. A receiver with query zero reads the entire first-channel signal from the first role and has zero first-channel sensitivity to the second. Changing its query to \(-\pi/2\) interchanges the roles. The orthogonal companion channel carries the directions missed by the first channel. This is data-dependent source-channel selection across a dense signed positional carrier. It does not select donor token identities with variable block norms. Centering generally adds nonzero entries to nominally zero channels; the exact routing example omits centering.

On the earlier cuts, the uncentered linear sandwich \(O_q H_2 O_k\) has all \(2r\) nonzero cut singular values exactly \(\xi\), regardless of the angles. For the saturated readout, fix descriptors on the payload tangent and write \(u=H_2 O_kP_2v\). Its derivative is \(Q_2+\lambda P_2 W'P_2\), with \(W'=O_q\operatorname{diag}_i Df(u_i)H_2 O_k\). The derivative of \(f\) has radial eigenvalue \((1+\|t\|^2)^{-3/2}\) and tangential eigenvalue \((1+\|t\|^2)^{-1/2}\). For \(I=\{i\in A:\|u_i\|\le T\}\), all \(2|I|\) row singular values of \(W'_{I,B}\) are at least \(\xi(1+T^2)^{-3/2}\). This follows by left multiplication of a scaled row isometry by invertible \(2\times2\) blocks, and right multiplication by an orthogonal matrix. The centered correction \(Q_2-\lambda Q_2W'P_2-\lambda W'Q_2\) has rank at most four, so at least \(2|I|-4\) directions retain a singular value at least \(\lambda\xi(1+T^2)^{-3/2}\). The loss comes from the two input and two output mean directions. It does not depend on the angle variation.

For a directly invertible Cartesian realization, use three complex planes per token, \(v_{ic}=|z_{ic}|^2/(1+|z_{ic}|^2)-1/2\) for \(c=1,2\), and local query and key angles based on the third plane energy. Use \(g_i=(1+\|z_i\|^2)^{-1/2}\). Rotate the first two planes by their respective components of \(\eta g_i C_i\) and rotate the third plane by their mean angle. The rotations change all three planes on generic inputs while preserving all radii. The output supplies every required descriptor and both directions cost \(O(n\log n)\). In the polar chart the Jacobian is block triangular with unit diagonal. The ambient determinant follows by cancellation of the polar factors and then continuity at zero planes.

The readout is uniformly bounded because \(\|f(t)\|\le1\) and \(\|(Q_2v)_i\|\le1/\sqrt2\). Its Cartesian derivative is bounded uniformly in \(n\), since \(Df\), \(H_2\), \(P_2\) and \(Q_2\) have operator norm at most one, the input-side angle derivative multiplies the bounded row vector \((P_2v)_j\), and the output-side angle derivative multiplies \(f(u_i)\). Bounded local derivative norms for the query and key angle maps are assumed. The outer radial guard gives finite global Lipschitz bounds for the same reason as in the one-channel chart, with a fixed factor for copying the mean angle into the third plane. No bound on \(u_i\) individually is needed.

On the product annuli with each plane radius in \([1/2,2]\), \(\|u\|_2^2\le0.18n\). With \(T=\sqrt2\), at most \(0.09n\) receiver blocks are removed. Pulling back using first and second donor-plane radial directions leaves the descriptors fixed and gives a minimum tangent multiplier 0.16. Pulling forward to the first two physical receiving tangents gives a multiplier at least \(\eta/(2\sqrt{13})\), since each active plane radius is at least \(1/2\) and each token squared radius is at most 12. Thus this explicit chart has \(\Omega(n)\) Cartesian cross-cut singular values bounded uniformly from zero. For a different chart, invariant recovery, lower bounds on the selected donor/receiver pullbacks, and independence of the descriptor tangent remain separate proof obligations.

The [FP64 CPU audit](../../experiments/routing_capacity_checks.py) compares independent dense and fast Walsh evaluations, both Cartesian inverse identities, full log determinants and inverse Jacobian products with zero planes, plus the conditioning adversary and the stable singular count at truncated lengths. The two-channel check verifies the centered cut and the exact channel switch in the uncentered control. [Reusable Torch readout](../../src/candidates/routing_capacity.py) · [Raw output](../../experiments/results/routing_capacity_checks.json)
