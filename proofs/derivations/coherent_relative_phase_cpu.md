# Balanced relative-phase extension and CPU verification

The [implementation](../../src/candidates/coherent_relative_phase.py) adds exact relative-phase motion to the [ordered coherent phase layer](coherent_phase_ordered.md). The **marginal** arm uses the original independent first-order angle maps. The **relative** arm assigns those two learned logits to edges instead, and the **joint** arm shares them across both actions. This changes neither the parameter layout nor the inherited readout. Two shifted width-20 spans with independent axes use 2,176 parameters and initialize at the exact identity.

## Edge construction and inverse

Use the normalized Haar detail planes \(z,w\) of neighboring physical pairs. The edge update leaves the original Haar means and both detail radii fixed. Write \(a_z=\sqrt{1+|z|^2}\), \(a_w=\sqrt{1+|w|^2}\). For harmonic \(m\in\{1,2\}\), let
\[
d=C\left(\frac{\bar z w}{a_z^2a_w}\right)^m,\qquad
\alpha=\frac2m\arg(1+d),\qquad \lambda=\frac{a_w}{a_z+a_w}.
\]
The edge maps \((z,w)\) to \((z e^{i\lambda\alpha},w e^{-i(1-\lambda)\alpha})\). Each edge center \(C\) comes from averaging the two existing first-order logits after their bounded nonlinearity, followed by \(p\mapsto Lp/\sqrt{1+\|p\|^2}\), \(0\le L<2\). The logit bank uses the [recoverable mean-phase signature](coherent_phase_window.md), positions and ordered global summaries. The radial guard above keeps \(|d|\le L/2^m<1\). Both endpoints can move whenever the relative phase changes, and both are fixed if either radius is zero.

At positive radii, define \(\zeta=z\bar w/(|z||w|)\) and \(B=C(|z||w|/(a_z^2a_w))^m\). The output satisfies \((\zeta')^m=M_B(\zeta^m)\). If \(d'\) is computed at the output with the original \(C\), then
\[
1-d'=\frac{1-|d|^2}{1+d}.
\]
Both factors on the left and in the denominator have positive real part, so negating \(C\) reverses the principal phase increment. The split between endpoints is governed by unchanged radii. Thus the inverse recomputes the same context and negates \(C\), reversing the edge passes in their opposite order. The base core runs before all edges in the forward direction and after all edges in the inverse. The fusion computes the signature only once in each direction because both the base core and every edge preserve it.

The edge angle law is triangular in the relative and nuisance angle coordinates at fixed radii, with the nuisance coordinate translated. Its full Cartesian log determinant is
\[
\log(1-|d|^2)-2\log|1+d|.
\]
All conditioned derivatives enter from the preserved signature and radii. The polar volume terms cancel. The Cartesian rotations are smooth through zero detail and the log determinant extends by continuity there. Bounded conditioning follows from the [radius-balanced rotation proof](edge.md) for \(m=1\). For \(m=2\), the derivative of the softened relative coordinate squared has the same weighted bound up to the factor \(2|\bar z w/(a_z^2a_w)|\le1\). Ordered conditioning retains its per-stage sequence-length bound. This result is for a fixed number of neighbor passes; it does not bound distortion uniformly over unbounded depth.

The pass sequence is specified by **edge_offsets**, two possible noncyclic matchings on the ordered Haar detail bank. Offset zero uses \((0,1),(2,3),\ldots\), while offset one uses \((1,2),(3,4),\ldots\). An unmatched detail stays unchanged within its pass. An odd physical tail remains unchanged by the entire block. The source supports either pass individually or both in either order. The analytic edge loop has at most two passes and linear storage and work in the number of Haar pairs, apart from the inherited conditioning.

## Conditional dependence and numerical checks

At fixed radii and center, a uniform independent input on the two-angle torus yields output density \(k_B(\zeta^m)\) relative to Haar, where \(k_B\) is the disk Poisson kernel. The two endpoint marginals stay uniform because the law is invariant under simultaneous phase rotation. Yet \(\mathbb E[(\zeta')^m]=B\), creating dependence for \(B\ne0\). An independent marginal angle law cannot match this conditional distribution. The minimum KL over product laws is the mutual information \(-\log(1-|B|^2)\): the best product uses the two uniform marginals, and the Poisson mean of \(\log|1-\bar B q|\) is \(\log(1-|B|^2)\). The synthetic check gave \(0.10359\) nats per edge at \(|B|=.31370\) for harmonic one, with individual angular moments at roundoff. This separation is for fixed conditional radii and a prescribed edge, and supplies no benchmark comparison against unrestricted shifted compositions.

The fused implementation matched an independent complex-form, separately composed reference to \(4.45\times10^{-16}\) in state and \(8.89\times10^{-16}\) in log determinant. Complete Cartesian autodiff log-determinant disagreement was \(1.78\times10^{-15}\) across balanced and ragged lengths from one to seventeen and both evaluation directions. A separate close-pole test with standalone center \(1.9995\) gave \(1.13\times10^{-12}\) log-determinant disagreement. It is outside the default model's center range. The two shifted width-20 spans at detail scale \(.01\) reconstructed independent FP32 observations and latent draws within \(4.48\times10^{-8}\) in state and \(1.55\times10^{-6}\) in log determinant. Only synthetic CPU inputs were used. [Audit](../../experiments/coherent_relative_phase_checks.py) · [Archived results](../../experiments/results/coherent_relative_phase_checks.json)
