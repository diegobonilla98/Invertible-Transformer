# Quotient controllability of balanced relative phase layers

Fix positive radii \(r_1,\ldots,r_m\), and condition on all external controls and recoverable descriptors. In the subfamily considered here, the readouts depend on the conditioned data and never on the active angles. Fix the physical plane layout throughout the stack. On an oriented edge \(e=(i,j)\), set \(a_i=\sqrt{1+r_i^2}\), \(b_e=e_i-e_j\), \(\delta_e=b_e^\top\theta\), and

\[
D=\operatorname{diag}(a),\qquad v_e=\frac{D^{-1}b_e}{b_e^\top D^{-1}b_e},
\qquad g_e=\frac{r_i r_j}{(1+r_i^2)\sqrt{1+r_j^2}} .
\]

The [balanced relative map](edge.md) adds \(v_e\Delta_e\) on a continuous angular lift, with \(\Delta_e=2\arg(1+g_eC_e e^{-i\delta_e})\) for a sufficiently small freely signed complex control \(C_e\). The two endpoints move in opposite directions, with the shares \(a_j/(a_i+a_j)\) and \(a_i/(a_i+a_j)\). Positive optional damping only changes \(g_e\). The relative angle follows the circle Möbius map with center \(g_eC_e\). Its exact inverse and full ambient determinant are those of the implemented edge layer.

## Invariants and a map obstruction

Fixed-graph stacks commute with a simultaneous angle rotation on each connected component. Because \(a^\top v_e=0\), the real displacement of the canonical lift obeys

\[
\sum_{i\in S}a_i(\widetilde F_i(\theta)-\theta_i)=0
\]

for every component \(S\), including when the subsequent matchings differ. In particular at fixed radii, \(a^\top D_\theta\widetilde F=a^\top\) for a connected graph. A component with commensurate \(a_i\) preserves the torus character corresponding to the primitive integer vector proportional to \(a\) on it.

With individually addressable edges in a connected graph, the point orbits are exactly the translates of the projected hyperplane \(a^\perp\) in the torus. The span of the edge directions is \(a^\perp\), by the rank of the connected incidence matrix. At each point, one real control on each spanning-tree edge has a nonzero first variation in the edge direction by choosing a suitable quadrature. The finite product of these \(m-1\) local controls spans an open neighborhood in the immersed leaf by the inverse function theorem. The same holds at every point, and the leaves are connected. Thus each leaf consists of one orbit. When no nonzero integer vector is proportional to \(a\), every continuous invariant of all independently addressable edges is constant. Its Fourier coefficients are supported on the integer annihilator of \(a^\perp\), since it is invariant under translation by every projected member of that hyperplane.

For a connected fixed torus, let a target isotopic to the identity have a real periodic displacement \(U(\theta)\) on a lift. If balanced stacks converge uniformly to it, then \(a^\top U\) must be constant in \(\theta\). In a uniform ball of angular radius less than \(\pi\), the displacement lifts differ from their circular separation by one constant vector in \(2\pi\mathbb Z^m\). Taking differences between inputs eliminates that vector. In maximum coordinate geodesic distance, the equivariant target

\[
\theta\longmapsto\theta+c\sin(\theta_1-\theta_2)\mathbf1,\qquad 0<|c|<\pi ,
\]

stays at distance at least \(|c|\) from every stack. The map has an explicit inverse obtained by negating \(c\), preserves torus volume, and leaves relative angles unchanged. The bound is the half oscillation of \(a^\top U\) divided by \(\sum_i a_i\). It applies even at irrational weights with dense leaves.

On a product positive-radius box with every interval of nonzero width, joint uniform limits retain the weighted restriction for some real lift. The same lattice adjustment vector must work at all radii by connectedness. Uniform closeness bounds its weighted dot product uniformly on the box. Varying just \(r_i\) between its endpoints bounds its \(i\)-th coordinate because \(a_i(r_i)\) changes strictly. Take a subsequence of constant lattice vector to get the restriction at the limit. In particular, a common constant angle shift \(c\notin2\pi\mathbb Z\) cannot be approximated uniformly on that box by this subfamily. These lift statements require common balance weights across layers. Relative-angle inputs and radii-only controls still give common-rotation equivariance for other splits.

## Theorem on the relative-angle quotient

Suppose the graph is connected, \(m\ge3\), and each edge of a spanning tree can be independently controlled, with both axes. With the radii fixed, the generated quotient Lie algebra contains every trigonometric-polynomial vector field on \(\mathbb T^{m-1}\). Finite stacks approximate, in every finite \(C^s\) topology, every smooth quotient diffeomorphism admitting an isotopy from the identity. Starting from independent phase Haar at the conditioned radii, the model densities approximate every smooth strictly positive joint phase density invariant under simultaneous rotation, uniformly and in KL.

Let \(B\) have the oriented tree edges as columns. The quotient coordinates are \(y=B^\top\theta\). Adjoining a root phase gives an integral unimodular change of torus coordinates since each vertex angle is a signed sum of differences along its tree path plus the root phase. Write

\[
G=B^\top D^{-1}B,\qquad Y_i=Ge_i,\qquad E(\omega,w)=e^{i\omega^\top y}w\cdot\nabla_y .
\]

The matrix \(G\) is positive definite. Distinct indices have \(G_{ij}\ne0\) precisely when their edges meet. Since tree edges meet at at most one vertex, \(|G_{ij}|<G_{jj}\) for \(i\ne j\). The initial complex modes are \(E(\pm e_i,Y_i)\) after dividing by nonzero scalar multiples of their control derivatives. Normalize the complex bracket by \(1/i\), so

\[
[E(\omega,v),E(\eta,w)]_* = E(\omega+\eta,(v\cdot\eta)w-(w\cdot\omega)v).
\]

If the \(i\)-th and \(j\)-th edges meet, the double bracket of \(E(e_i,Y_i)\) with \(E(e_j,Y_j)\) and then on the right with \(E(-e_j,Y_j)\) is

\[
G_{ij}E(e_i,(G_{ij}+G_{jj})Y_i-2G_{jj}Y_j).
\]

Subtract the known \(Y_i\) direction and rescale to isolate \(E(e_i,Y_j)\). For propagation, suppose \(E(e_i,Y_j)\) is known, \(i\ne j\), and the \(j\)-th and \(k\)-th edges meet. Bracket \(E(e_i,Y_j)\) with the now-known \(E(e_j,Y_k)\), and then on the right with \(E(-e_j,Y_j)\). The direction at frequency \(e_i\) becomes

\[
-(e_j^\top A)Y_j-(G_{ij}+G_{jj})A,\qquad A=G_{jj}Y_k-G_{ik}Y_j.
\]

The coefficient of \(Y_k\) is \(-G_{jj}(G_{ij}+G_{jj})\ne0\). Subtract and rescale to get \(E(e_i,Y_k)\). Propagate along simple paths in the connected line graph of the tree and conjugate. For every \(i\) the algebra then contains \(E(\pm e_i,w)\) for every direction \(w\), since the columns of \(G\) form a basis.

The [local and shear completion](joint_phase_controllability.md#lie-generation) now gives all Fourier modes. For \(j\ne i\), bracket \(E(e_i,e_j)\) twice on the left of \(E(e_j,e_j)\) to get \(E(2e_i+e_j,e_j)\). Left-bracket with \(E(-e_j,e_j)\), rescale to \(E(2e_i,e_j)\), and bracket on the right with \(E(e_j,e_i)\). This yields \(E(2e_i+e_j,e_i-2e_j)\). Add twice the known \(E(2e_i+e_j,e_j)\), then bracket on the left with \(E(-e_j,e_j)\) to obtain \(E(2e_i,e_i)\). This uses \(m-1\ge2\). The first and second scalar harmonics generate all pure nonzero frequencies and their conjugates. For \(i\ne j\), the bracket of \(E(e_j,e_i)\) with \(E((p-1)e_j,e_j)\) gives \(-E(pe_j,e_i)\) for \(p\ne1\). The \(p=1\) field was already available. To build a general frequency in direction \(e_i\), start with its nonzero frequency in coordinate \(i\), or frequency one if the intended entry is zero. Apply the shears on the left to insert each other coordinate of the frequency. If needed, remove the temporary frequency one with the opposite local mode. Real and imaginary parts recover the real algebra.

Small-control maps approximate their tangent flows by repetition. The Lie–Trotter and flow-commutator formulas extend this conclusion to sums and brackets. Smooth Fourier approximation and time discretization give smooth isotopies in finite-order differentiable topology, as in the [annular argument](harmonic_annulus_closure.md#passage-from-fields-to-maps). In the root-phase and quotient chart a lifted map has the form \((\psi,y)\mapsto(\psi+s(y),h(y))\). The periodic real lift of its displacement is determined by the quotient displacement via the inverse of \(B^\top:a^\perp\to\mathbb R^{m-1}\). Approximation to a quotient isotopy also approximates the corresponding weighted lift by lifting its smooth vector fields.

Conditional Haar at each quotient point stays Haar on its rotation fibre. For a smooth positive target density \(p(y)\) of integral one, solve \(\operatorname{div} w=1-p\) on the quotient using Fourier coefficients, then use the field \(w/(1-t+tp)\). Its flow maps Haar to \(p(y)\,dy\). A \(C^1\) map approximation gives uniform approximation of the positive angular densities and convergence in KL. The common rotation constraint forbids targets lacking that symmetry. Each individual angle marginal of an invariant density is Haar. Independent components without intervening phase-sensitive observations stay independent at fixed radii and context.

## Shared matching controls and ties

One shared complex bias in an ordered matching can replace independently controlled edges at a fixed radius vector if the effective \(g_e^2\) are pairwise distinct within each matching. The two real tangent fields of a matching are proportional to \(\sum_e g_ev_e\cos\delta_e\) and \(\sum_e g_ev_e\sin\delta_e\). Since matching edges are disjoint, their bracket gives the constant field \(Z=\sum_e g_e^2 v_e\) after rescaling. Acting by \(\operatorname{ad}_Z\) multiplies the complex positive mode of edge \(e\) by \(i g_e^2\), using \(b_e^\top v_e=1\). Polynomial interpolation on these eigenvalues isolates each edge at that radius vector. The undamped \(g_e^2\), and the optionally damped gain in the cited edge layer, are nonconstant analytic functions of disjoint local radii in a matching. Thus their pairwise equality sets have Lebesgue measure zero. A finite set of matchings whose union is connected has the preceding fixed-radius positive result for almost every positive radius vector. Coefficients depend on radii and can diverge near ties. This argument makes no shared-stack approximation claim over a radial box.

At ties direct isolation can fail. On a cycle of even length at least four, take equal radii and two cyclically shifted adjacent matchings, with a shared radius-only bias, oriented neighbors and no boundary or positional codes. Every map commutes with rotation by two vertices. For a target density \(p\) that distinguishes one of these edges, let \(\bar p\) be its mean under the cyclic symmetry. Every model density \(q\) invariant under that same group obeys \(D(p\|q)=D(p\|\bar p)+D(\bar p\|q)\), by averaging the expectation of \(\log(\bar p/q)\). The first term is a strictly positive floor when \(p\ne\bar p\). Independent edge control, positional readouts, or asymmetric boundary layouts need not obey this symmetry.

## Exact likelihood separation with two and three planes

Write \(P_c(\delta)=(1-|c|^2)/|1-\bar c e^{i\delta}|^2\), with \(|c|<1\). With two planes and first-harmonic relative controls only, Möbius automorphisms compose within their group. From Haar the only attainable conditional densities have the form \(P_b(\theta_1-\theta_2)\). All \(|b|<1\) are attainable at fixed positive radii by repeated small same-axis Möbius maps, using hyperbolic tangent addition. The split between endpoints has no effect on this two-plane density class. Conditionally independent one-angle models pay the exact floor \(-\log(1-|c|^2)\) against \(P_c(\theta_1-\theta_2)\), whose two angle marginals are Haar. One balanced layer models the target exactly when the requested center lies in its one-layer range.

A sharper witness against unlimited two-plane depth is \(p=P_c(2(\theta_1-\theta_2))\) for \(0<|c|<1\). Its marginals are again Haar. The even Fourier moments of the phase difference are \(c^k\), and the odd ones vanish. From the absolutely convergent logarithm series,

\[
\mathbb E_p\log P_b(\theta_1-\theta_2)=\log(1-|b|^2)-\log|1-c\bar b^2|
\le \log\frac{1-|b|^2}{1-|c||b|^2}\le0 .
\]

The best Möbius density is Haar and the exact population gap is \(-\log(1-|c|^2)\), the entropy relative to Haar of the Poisson kernel. The second harmonic can be reached approximately with three positive planes on a connected graph by the theorem. The target can leave the third plane independent Haar in the resulting law, even though approximating transports temporarily involve it.

More generally, with a fixed Haar-conditional base and invariant external data, a stack of one-angle maps at those fixed data remains conditionally product. Its best possible KL against any conditional law with every one-angle marginal Haar is the conditional KL to joint Haar. A phase-sensitive radial change, unrelated external angle observations, a correlated base, or intervening physical layout mixing changes that comparison class. The theorem leaves practical depth and simultaneous approximation over varying radii open.

Earlier finite Fourier controllability constructions on tori supply the general Lie extension strategy. Here the control frequencies arise from tree incidence, and their direction mixing is proved from the weighted Gram matrix forced by radial balancing. The earlier coupled proof in this repository uses independent local angle controls. [Agrachev and Sarychev, §6.2](https://arxiv.org/abs/2008.12702) · [Earlier joint phase theorem](joint_phase_controllability.md)

The independent executable check validates 46 bracket identities in rational arithmetic across four oriented trees. Uniform circular quadrature agrees with the Poisson entropy and expected-score formulas within \(4.45\times10^{-16}\). Direct evaluations of the production edge preserve the weighted lift within \(8.89\times10^{-16}\) and the equal-radius cyclic rotation symmetry within \(2.23\times10^{-16}\). [Runner](../../experiments/balanced_relative_quotient_checks.py) · [Raw output](../../experiments/results/balanced_relative_quotient_checks_v1.json)
