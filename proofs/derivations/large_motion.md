# Sharp displacement of fixed-boundary scalar flows

## Extremal bound

Let \(f:[-A,A]\to[-A,A]\) be increasing with fixed endpoints and derivative in \([1-b,1+a]\), where \(A>0\), \(a>0\), and \(0<b<1\). For \(d(x)=f(x)-x\), integrate its derivative from either endpoint to obtain

\[
d(x)\le\min(a(x+A),b(A-x)).
\]

Applying the same argument to \(-d\) interchanges \(a\) and \(b\). Hence

\[
\sup_x |d(x)|\le \frac{2Aab}{a+b}.
\]

The tent with left slope \(a\) and right slope \(-b\) attains equality as a piecewise-linear displacement. Its peak is at \(x_*=A(b-a)/(a+b)\). Its reflection attains the negative bound. Equality would require the corresponding two slopes almost everywhere on both intervals, so it is only a supremum within the \(C^1\) class. For the symmetric slope budget \(a=b=\mu\), the bound is \(\mu A\).

## One-gain flow near the bound

Take a fixed collar \(0<\delta<1/2\), normalized coordinate \(t=x/A\), and a signed gain \(|g|\le\mu<1\). For \(s=|t|\le1\) define

\[
B_\delta(t)=
\begin{cases}
1-\delta-s^2/(2\delta),&0\le s\le\delta,\\
1-s-\delta/2,&\delta\le s\le1-\delta,\\
(1-s)^2/(2\delta),&1-\delta\le s\le1 .
\end{cases}
\]

Set \(B_\delta=0\) outside the interval and \(f_g(x)=x+A g B_\delta(x/A)\). The profile and its first derivative agree at every boundary and spline join. The derivative magnitude \(|B_\delta'|\) is at most one. On the central piece \(B_\delta'=-t/\delta\), and the other pieces have derivative \(-\operatorname{sgn}(t)\) times either one or \((1-s)/\delta\). Consequently the derivative window of this full scalar bijection is exactly \([1-|g|,1+|g|]\). Its global forward and inverse Lipschitz constants are \(1+|g|\) and \(1/(1-|g|)\). The exact peak displacement is \(A|g|(1-\delta)\).

Only one learned signed scalar is required. The forward evaluation uses elementary arithmetic and comparisons. To invert, normalize the output \(y/A\) and compare it with \(g(1-\delta)=f_g(0)/A\). Reflect the output and gain by the resulting side sign, reducing the solve to the three nonnegative pieces. For the selected input bin let \(x_0\) be its lower normalized knot, \(w\) its width, \(y_0\) its lower output knot with the reflected gain, and \(s_0,s_1>0\) its endpoint slopes. Put \(v=y/A-y_0\) in these reflected coordinates. Then the recovered fractional bin coordinate is

\[
\alpha=\frac{2v}{w\left(s_0+\sqrt{\operatorname{lerp}\big(s_0^2,s_1^2,\,2v/[w(s_0+s_1)]\big)}\right)}.
\]

This follows by integrating the linearly varying slope and solving the resulting increasing quadratic. It uses two displaced-knot comparisons after reflection and a single square root, without a bin search. The numerator and denominator remain valid in linear bins. The signed log-determinants are \(\log(1+gB_\delta'(x/A))\) forward and its negative evaluated at the recovered \(x\) inverse. For small displacements the implementation evaluates and returns \(A g B_\delta\) directly instead of subtracting nearly equal states.

The same shape can nearly attain the asymmetric limit. Stretch its left and right halves to \(L_+=2Ab/(a+b)\) and \(L_-=2Aa/(a+b)\) about \(x_*\), and use slopes \(a\) and \(b\) on their respective sides. The peak values agree since \(aL_+=bL_-\), while the derivatives vanish on both sides at the peak. The exact window is \([1-b,1+a]\), with positive displacement peak \((1-\delta)\,2Aab/(a+b)\). This is an existence and comparison construction with fixed \(a,b\). A signed parameter family using the symmetric single gain is the trainable implementation.

## Exact comparison with the centered quadratic table

The [existing implementation](../../src/candidates/grouped_quadratic_fibre.py) divides \([-A,A]\) into \(B\) uniform bins of width \(h=2A/B\). Its \(m=B-1\) internal slope deviations are \(\tfrac{\mu}{2}(u_j-\bar u)\) for \(u_j=\tanh(\mathrm{logit}_j)\in(-1,1)\). The endpoint slope deviations are zero. The displacement at any input coordinate is the integral of the piecewise-linear slope deviation. Write \(H_j\) for the integral up to that input of the triangular hat at knot \(j\). This displacement is the linear functional \(\tfrac{\mu}{2}\sum_j(H_j-\overline H)u_j\). As \(j\) increases, \(H_j\) is nonincreasing because the hats translate to the right. Maximizing over the cube of responses therefore takes a prefix of \(k\) positive signs and a suffix of negative signs. Allowing response limits \(\pm1\) gives a supremum over finite logits. Negating the signs treats the negative displacement.

For this prefix the positive and negative slope deviations are \(a=\mu(1-k/m)\) and \(-b=-\mu k/m\). The derivative changes sign between knots \(k\) and \(k+1\), at the fraction \(a/\mu\) of that bin. Integrating the initial triangle, intervening flat bins, and the final fraction gives \(h a(k-\tfrac12+\tfrac{a}{2\mu})\). Thus the exact peak of the entire existing family at unit guard is

\[
\sup|f(x)-x|=
\frac{2A\mu}{B}\frac{k(m-k)}m\left(1-\frac{1}{2m}\right),
\qquad k=\lfloor m/2\rfloor.
\]

The maximum possible absolute slope deviation of the family is \(\mu(1-1/m)\). The centered table saturates only this smaller window across all allowed parameters. For its particular peak-moving sign pattern, the preceding exact displacement is \((1-1.5/B)\) times the sharp asymmetric bound associated with that pattern's two actual slope extrema.

At \(B=6\) and \(\mu=0.8\), the comparisons give the following displacements in units of \(A\):

- The original unrestricted normalized table has supremum \(0.288\) and its full-family slope window is \([0.36,1.64]\). The new law at \(|g|\le0.64\) and \(\delta=0.1\) gives \(0.576\), exactly twice the displacement under that same uniform window.
- A symmetric one-gain control with slope deviations \((0,g,g,0,-g,-g,0)\) at the seven original knots is exactly the same implementation with \(\delta=1/3\). At the common gain limit \(0.64\) it gives \(0.426666\ldots\), so narrowing to \(\delta=0.1\) raises peak displacement by 35% with the same operation schedule and both slope extrema. This control rescales the original fixed sign template to the matched local slope window. Taken literally under the original \(0.8\) table normalization its gain limit is \(0.4\).
- The original peak-moving sign pattern can use the individual slope window \([0.68,1.48]\). At that same pair of extrema the asymmetric near-tent gives \(0.3456\), a 20% increase over \(0.288\). The sharp upper bound there is \(0.384\), setting a \(33\frac13\%\) ceiling on improvement for this stricter distortion comparison.

These are reachable point displacements under different explicitly matched definitions. A fixed near-tent profile has only one degree of freedom, while the flexible table can vary multiple shape details and differ in approximation quality on a learned task.

## Ambient determinant and conditioning caveat

If a protected frame or invariant \(z\) determines the gain, the chart action \((z,x)\mapsto(z,f_{g(z)}(x))\) is triangular. Its exact Jacobian determinant is the local scalar slope, and in a Cartesian chart the coordinate-volume ratios must still be included. When several active coordinates share such recovered gains, the same statement applies if their conditioning derivatives are restricted to invariant or inactive coordinates. The existing compact guarded-frame analysis supplies that condition when the profile support stays within the guard plateau. [Existing guard determinant](pair_polar_transport.md)

The scalar slope window alone does not match the complete contextual Jacobian. For example take \(g(z)=\mu\tanh(kz)\). At \((z,x)=(0,0)\), the state Jacobian is a shear of size \(A\mu k(1-\delta)\) even though its determinant is one. Its condition number is \(\exp(2\operatorname{asinh}(A\mu k(1-\delta)/2))\). In general, if \(|g'|\le L_g\) then \(|D_z f|\le A(1-\delta)L_g\), and inverse cross derivatives have the additional factor \(1/(1-\mu)\). A bounded contextual derivative thus gives explicit ambient bounds in these coordinates. To match a previous contextual certificate, compare the gain derivative and the chart metrics as well as local scalar slopes. As \(\delta\) shrinks the first-derivative budget stays fixed, but curvature grows as \(|g|/(A\delta)\) and very narrow collars can amplify log-determinant rounding. The default \(\delta=0.1\) avoids the limiting discontinuous tent.

Analytically invertible monotone spline transforms with identity tails are established. The scoped result here is the sharp displacement comparison for the current slope-table normalization, a fixed-cost near-extremal law, and an exact same-code one-gain control. [Neural Spline Flows](https://proceedings.neurips.cc/paper/2019/hash/7ac71d433f282034e088473244df8c02-Abstract.html)

Run \(\texttt{python -m experiments.large_motion_checks}\) for the independent input/output round trips, analytic and autodiff Jacobians, legacy equality, matching-window comparison and ambient shear witness. [Torch implementation](../../src/candidates/large_motion.py) · [CPU output](../../experiments/results/large_motion_checks.json)
