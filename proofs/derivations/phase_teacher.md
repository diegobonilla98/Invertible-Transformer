# Angular-dependence control

This synthetic teacher couples distant token phases while preserving all feature-pair radii. Its forward and inverse functions use complex division independently of the real spherical formulas in TorusAttention.

Partition tokens into the first \(\lceil N/2\rceil\) conditioning tokens and the last \(\lfloor N/2\rfloor\) active tokens. Use an even feature dimension and identify each consecutive feature pair with a complex coordinate. Match an active token to the corresponding conditioning token, and cyclically permute the conditioning feature pairs. For each matched source \(s\) and active coordinate \(z\), define

\[
c=\beta\frac{s}{\sqrt{1+|s|^2}},\quad r=|z|,\qquad
w=\frac{z+c r^2/(1+r^2)}{1+\overline{c}z/(1+r^2)},\qquad 0<\beta<2.
\]

At \(r>0\), write \(u=z/r\) and \(a=cr/(1+r^2)\). Then \(w=r(u+a)/(1+\overline{a}u)\). Since \(|a|<1\), this is a circle automorphism and \(|w|=r\). Its inverse is obtained by changing \(c\) to \(-c\). The Cartesian formula and inverse are smooth at \(z=0\), and the denominator is bounded away from zero by \(1-\beta/2\). The conditioning coordinates are copied, so their dependence in the active transformation is below the diagonal of the full block Jacobian.

The determinant of each active block at \(r>0\) equals its angular derivative because the radius stays fixed and the polar volume factors cancel. The angular derivative is

\[
\frac{1-|a|^2}{|1+\overline{a}u|^2}.
\]

The same expression extends to determinant one at zero. Sum its logarithm over active complex coordinates. Changing the sign of \(c\) and evaluating at the output gives the inverse determinant.

For an iid isotropic Gaussian source conditioned on all pair radii, all source phases are independent uniform on the circle. An active output phase conditional on its matched source phase has a wrapped Cauchy law centered on that source direction with positive concentration \(|a|\) almost surely. The active marginal conditional on radii remains uniform by rotation invariance of the matched source. Thus the active and source output phases are conditionally dependent given the radii, while their marginal phase laws and all pair radii agree with the Gaussian base.

A stack of TorusAttention layers using the same feature partition at every depth maps each phase independently given original radii. A model of that kind with independent Gaussian base phases cannot reproduce this conditional dependence. Its KL divergence from the teacher is bounded below by the conditional total correlation of the phases. Feature transforms that alter the partition or radial coordinates remove the premise of this bound. This teacher deliberately uses a known split and is a control for the representation claim.

The conditional total correlation has an exact expectation formula. With all radii fixed, the joint product of the marginal phase distributions is uniform. The log-density gain over that product is the negative forward angular logdet averaged over the uniform input angles. The mean of \(\log|1+\overline a u|\) over the unit circle is zero for \(|a|<1\), by the mean value property for harmonic functions. The gain for each active pair is therefore \(-\log(1-|a|^2)\). The active and source squared radii for each pair are independent \(\chi^2_2\) variables. Writing them as \(2U\) and \(2V\) for iid exponentials of unit mean, the population lower bound per active pair is

\[
\mathbb E\left[-\log\left(1-\beta^2\frac{2U}{1+2U}\frac{2V}{(1+2V)^2}\right)\right].
\]

The bound is attained by the unmodified Gaussian, whose radii and marginal phases match the teacher. The test script records Gauss–Laguerre estimates at two orders and checks them against Monte Carlo forward logdet. This yields a quantitative floor for the fixed-partition angular ablation.
