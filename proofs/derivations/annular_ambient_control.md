# Ambient transport from exact phase and radial maps

## Statement

Fix \(m\ge2\) complex planes with a connected relative-phase graph. Allow the local and relative first-harmonic maps and independently addressable local readouts of [simultaneous phase control](radial_parameter_phase_control.md). Add the existing [compact pair-radial map](compact_pair_radial.md) with one signed scalar table and one angular value channel at a selected plane. Fixed relayouts are undone after each step.

Let \(K\) be a compact positive radial box times \(\mathbb T^m\) inside \((\mathbb C^\times)^m\). Let \(F_t\) be a smooth isotopy there with \(F_0=\mathrm{id}\). Suppose the full trajectory tube of \(K\), including a neighborhood of \(K\), is contained in the interior of a larger compact positive radial box \(K'\) times \(\mathbb T^m\). Then for any finite \(s\) and \(\varepsilon>0\), there is a finite composition of these exact maps with joint \(C^s(K)\) error at most \(\varepsilon\) from \(F_1\) in the ambient coordinates. The composition may change both the radial marginal and the joint phase law. Its inverse is explicit and its full ambient log determinant is exact in real arithmetic. The construction permits the spline interval to depend on \(K'\). It gives qualitative approximation at fixed \(m\), with no useful depth bound or training guarantee.

In particular, from a smooth globally positive base density on \(\mathbb R^{2m}\), these compositions are dense in total variation among Lebesgue probability densities. The map theorem excludes compacts meeting the coordinate-zero strata or target isotopies crossing them.

## Smooth radial generators on the whole trajectory tube

The compact spline is globally \(C^1\) with piecewise-polynomial branches. For a \(C^s\) control argument with arbitrary \(s\), choose the active interval \((a,b)\) so that **every** radius in \(K'\) lies strictly inside the first bin. In detail let \(a\) be below all lower radial bounds of \(K'\), and \(w=(b-a)/4\) satisfy \(a+w>\max_{r\in K',i}r_i\). Choose strictly larger guard support as in the compact radial map. The radius guard is one over the whole box. A small inverse step remains in the first bin there because the box is separated from its endpoints. This confines the control argument to a smooth region of the existing implementation.

Relayout all real parts as one row and all imaginary parts as the other row, giving one paired slot with \(m\) features. With four bins and logits \((u,0,-u)\) at the \(i\)-th feature, the initial slope node has deviation zero and the next node has deviation \((\delta/2)\tanh u\), where \(0<\delta<1\) is the spline slope budget. Table centering leaves this pattern unchanged. Integrating the linearly interpolated slope in the first bin gives exactly

\[
r_i'=r_i+q(r_i)\tanh u,\qquad
q(r)=\frac{\delta(r-a)^2}{4w}>0 \quad (a<r<a+w).
\]

The other radii are fixed and every angle is fixed. A varying base table provides the constant reader. For an angular reader set every query and key to zero and choose one value coordinate with preactivation \(\lambda\cos\theta_i\) or \(\lambda\sin\theta_i\). This uses a single bounded projected weight from the paired Cartesian unit direction, with \(0<\lambda<1/\sqrt{2m}\). At one paired slot normalized attention returns the value. Set only its readout weights into the first and third table entries of \(i\), with opposite signs and zero base. Their small-parameter derivatives are opposite nonzero constants. Absorbing the fixed readout normalization into a time scaling gives the two tangent fields

\[
Y_{i,1}=q(r_i)c_1(\theta_i)\partial_{r_i},\qquad
Y_{i,2}=q(r_i)c_2(\theta_i)\partial_{r_i},
\quad c_1(t)=\tanh(\lambda\cos t),\quad c_2(t)=\tanh(\lambda\sin t).
\]

This exact readout uses recoverable angular data. On the full domain the usual taper and endpoint conditions of the original radial map apply. Its output recovers all active signatures, and no new divide-by-\(q\) step is needed at run time.

## Generate all radial velocities

The simultaneous phase theorem provides every smooth vertical vector field on \(K'\) in the joint \(C^\infty\) closure of the angular generator algebra. In particular it provides \(X=f(r,\theta)\partial_{\theta_i}\) for arbitrary smooth \(f\). The bracket with \(Y_{i,k}\) is

\[
[X,Y_{i,k}]
= q(r_i) f(r,\theta)c_k'(\theta_i)\partial_{r_i}
  -q(r_i)c_k(\theta_i)\partial_{r_i}f(r,\theta)\partial_{\theta_i}.
\]

The second term is itself a smooth vertical field, so it can be cancelled in the Lie-algebra closure. The two derivatives \(c_1',c_2'\) have no common zero. In fact their squared sum is at least \(\lambda^2\operatorname{sech}^4\lambda\). For any smooth target radial coefficient \(h(r,\theta)\), use the two vertical input coefficients

\[
f_k(r,\theta)=\frac{h(r,\theta)c_k'(\theta_i)}
 {q(r_i)\big(c_1'(\theta_i)^2+c_2'(\theta_i)^2\big)} .
\]

After cancelling the corresponding vertical terms and adding the brackets, the result is \(h(r,\theta)\partial_{r_i}\). This applies to every radial coordinate and puts every smooth ambient vector field on \(K'\) in the joint \(C^\infty\) Lie-algebra closure. The lower bounds on \(q\) and the squared derivative sum hold on this positive compact set. They do not assert a global bound for the synthesis coefficients.

## Approximate the isotopy inside the tube

The isotopy has a smooth time-dependent Eulerian field on its image neighborhood. If it is specified only near the trajectory tube, extend the field by a smooth cutoff supported inside the open annular region of \(K'\), equal to one around the tube. For example, the map \((t,x)\mapsto(t,F_t(x))\) identifies the neighborhood with a smooth open time-space domain around the compact tube, permitting an extension by zero after cutoff. This leaves every target trajectory starting in \(K\) unchanged.

Approximate the field by time slabs and approximate each slab field in \(C^{s+1}\) on \(K'\) by a finite Lie combination of the primitive tangents. Use Euler composition for the primitive tangent flows, sums via flow splitting and brackets via signed commutators. Every fixed finite Lie expression admits local approximation on an interior compact set, with intermediate excursions tending to zero as the macro-step shrinks. For a bracket step of size \(h\), the component steps have size \(\sqrt{|h|}\); the same reasoning applies recursively to its finite lower-order words. Replacing these component flows by sufficiently accurate shorter compositions keeps all local state paths in the same smooth neighborhood. All constants are for the fixed expression and compact set. The positive margin from the target tube to the boundary of \(K'\) therefore lets each refinement execute and evaluate derivatives on the first spline bin. Classical continuous dependence and commutator Taylor estimates give the stated \(C^s\) endpoint approximation. The polar-to-Cartesian charts are smooth with bounded derivatives on these positive compact sets.

Every elementary map is a global \(C^1\) bijection even outside the analysis tube. The relative and local phase maps preserve the radius vector and use their direct Jacobian factors. The radial map has angular coordinates fixed, triangular polar Jacobian, and for its changed plane an ambient factor \(f'(r)f(r)/r\), where \(f\) is its scalar spline. An exact composed log determinant sums these factors in logarithmic form. The analytic generation proof uses small-step limits to prove the existence of finite approximants. Evaluation of a selected finite composition requires neither ODE integration nor numerical root-finding.

## Total variation and local likelihood

First consider \(p>0\) a globally smooth base density and a smooth compactly supported isotopy \(F_t\) inside the complement of the coordinate-zero planes. Any high-mass positive annular compact set has trajectories in some larger positive radial box, so the approximation applies in \(C^1\) on a neighborhood of that compact set. Standard local inverse stability gives uniform convergence of the inverses and their first derivatives on its image. One direct justification is to compose the approximants locally with \(F_1^{-1}\), giving functions close to identity on balls of a fixed positive radius around the starting compact set. Their images contain each ball's center by degree, and uniform closeness bounds the inverse error there. Derivative inversion gives the first-derivative result. The pushed-forward densities thus converge uniformly, with their log densities, on the image compact set. If this compact set has \(p\)-mass at least \(1-\eta\), its image has target mass at least \(1-\eta\); the approximants have asymptotically the same mass there. The total \(L^1\) error outside is bounded by the sum of those two tails. Since \(\eta\) is arbitrary, one can approximate \(F_{1\#}p\) in global total variation.

To reach an arbitrary smooth strictly positive target density \(q\), choose a smooth cutoff \(0\le \chi\le1\) supported in a positive open annular product and equal to one on a compact set of arbitrarily high mass under both \(p,q\). Set

\[
q_\chi=(1-\chi)p+\kappa\chi q,\qquad
\kappa=\frac{\int\chi p}{\int\chi q}.
\]

This is positive, normalized, and equal to \(p\) outside that support. Its \(L^1\) difference from \(q\) is at most \(\int(1-\chi)(p+q)+|\int\chi(p-q)|\), which tends to zero as the two masses tend to one.

On the positive polar coordinates, write \(P(r,\theta)=p(re^{i\theta})\prod_i r_i\) and \(Q(r,\theta)=q_\chi(re^{i\theta})\prod_i r_i\), relative to product \(dr\,d\theta\). The smooth difference \(H=P-Q\) has compact radial support and integral zero. Write \(g(r)\) for its angular average. The angular Poisson equation for \(H-g\) gives a smooth periodic angular field with divergence \(H-g\), compactly supported in the same radial region. To solve radial divergence for \(g\), successively integrate out coordinates. Let \(g^{(0)}=g\) and \(g^{(j)}=\int g^{(j-1)}\,dr_j\). Pick smooth compactly supported bumps \(\beta_j(r_j)\) of unit integral in the enclosing radial intervals. The \(j\)-th radial component is

\[
W_j(r)=\left(\prod_{\ell<j}\beta_\ell(r_\ell)\right)
\int_{-\infty}^{r_j}
\left[g^{(j-1)}(t,r_{>j})-\beta_j(t)g^{(j)}(r_{>j})\right]dt .
\]

Each integral vanishes at both ends of its interval. The components are smooth with compact support. Their derivatives telescope to \(g\) since \(g^{(m)}=0\). Combining the angular and radial fields gives a compactly supported \(W\) with divergence \(P-Q\). Divide \(W\) by \((1-t)P+tQ\) and integrate its smooth time-dependent flow. The continuity equation shows that this compactly supported isotopy pushes \(p\) to \(q_\chi\). The flow is extended by identity outside the positive annulus. This is the usual interpolation-of-volume-forms argument with an explicit compact divergence solution in product polar coordinates. Therefore one can approximate \(q\) by the finite phase/radial compositions in TV. For a merely integrable probability density, first convolve with a Gaussian approximate identity to reach smooth positive densities in \(L^1\).

Global KL convergence does not follow from these arguments. The approximations control log densities on chosen compact sets, with remaining likelihood tails uncontrolled. If the base itself has a hard boundary, approximants may also move its support boundary and leave a positive-target set of zero model density.

## Topological and architectural limits

Each primitive preserves every coordinate-plane zero set \(z_i=0\). On the positive complement each is homotopic to identity by continuously shrinking its parameters or active readout. Hence compositions act trivially on the fundamental group \(\mathbb Z^m\). On a fixed annular torus, sufficiently close uniform Cartesian approximation to a target with positive minimum radius forces the same winding classes by straight homotopy in the punctured planes. An angular shear such as \((\theta_1,\theta_2)\mapsto(\theta_1+\theta_2,\theta_2)\) has a different integer action there. A target that moves a point across a coordinate-plane zero set is also outside the stated isotopy tube. For the bounded local and relative phase maps and compact radial step described here, the full derivative at the all-zero input is identity, since angular changes vanish at least quadratically there and radial motion is zero near zero. This also excludes \(C^1\) approximation of a nonidentity uniform scaling near zero. These limits concern maps. The TV proof uses smooth positive targets attainable by a compactly supported isotopy in the connected complement, and the zero strata have Lebesgue measure zero.

At fixed head width and four spline bins, each proof primitive costs linear work in the number of planes, in either of its fixed relayouts, and stores no auxiliary reconstruction state. Use the existing factored linear attention branch for the relative matching layers. It returns the same shared bias amplitude when the readout weights are zero. Scalar time refinement and nested Lie words can cause large depth, while positive radii and independent per-plane addressability remain essential hypotheses of the proof. Shared parameters across sequence lengths, learned graph selection and data-driven efficiency remain open.

## Independent control audit and one finite-depth refinement

The CPU audit uses five FP64 inputs in the first spline bin \((0.25,2.15)\). It checks the three tables at each addressed plane, obtaining maximum tangent and finite-displacement errors \(1.46\cdot10^{-11}\) and \(2.42\cdot10^{-16}\), respectively. Both inverse compositions match at displayed precision, with maximum full ambient autograd logdet discrepancy \(1.18\cdot10^{-16}\). The exact symbolic bracket identifies both radial and angular components. An actual four-map word with the phase and radial modules matches them to \(1.11\cdot10^{-4}\) after normalizing by time step squared at step \(0.005\). Other planes have zero reported movement.

For a fixed bracket field \(G\) in a smooth interior bin, denote that word by \(C(t)\). Its expansion is \(C(t)=\mathrm{id}+t^2G+t^3E+O(t^4)\), with uniform derivative estimates on compact subsets. Pair the opposite signs \(C(-t)\circ C(t)\). The cubic terms cancel and the pair is \(\mathrm{id}+2t^2G+O(t^4)\). Repeating to fixed time with \(t\) proportional to the inverse square root of the number of words gives first-order macro-step convergence, compared with half-order convergence for the single-sign word. Both still execute only exact maps and sum exact layer log determinants. This rate concerns one fixed bracket word, so it leaves the general theorem's depth cost open.

An independent numerical oracle integrates the analytic bracket field and the Cartesian divergence over time \(0.12\). At 512 exact layers the opposite-sign word reaches maximum state and full-logdet errors \(3.78\cdot10^{-6}\) and \(8.43\cdot10^{-6}\), versus \(1.12\cdot10^{-4}\) and \(1.98\cdot10^{-4}\) for the ordinary word at the same count. This is a fixed control synthesis fixture. In particular it uses no trained graph and provides no practical universal-depth bound. [Runner](../../experiments/annular_ambient_control_checks.py) · [Raw JSON](../../experiments/results/annular_ambient_control_checks.json)

## Primary context

Earlier work proves universal approximation for coupling-based invertible networks, and support-controlled divergence transport follows the Moser tradition. Polynomial ensemble control and graph generation of angular fields underpin the separate radial-parameter theorem. The contribution examined here is the concrete spanning argument for radial velocities using the existing direction-conditioned compact spline and jointly adjustable phase maps, with exact finite-composition likelihood. This leaves priority questions for the precise primitive family open. [Moser, volume elements](https://www.math.tecnico.ulisboa.pt/~mabreu/GD/moser.pdf) · [Dacorogna and Moser, compact-boundary Jacobian transport](https://numdam.org/item/AIHPC_1990__7_1_1_0.pdf) · [Teixeira, support control](https://arxiv.org/abs/1608.06213) · [Teshima et al., universality of coupling-based flows](https://proceedings.neurips.cc/paper_files/paper/2020/file/2290a7385ed77cc5592dc2153229f082-Paper.pdf)
