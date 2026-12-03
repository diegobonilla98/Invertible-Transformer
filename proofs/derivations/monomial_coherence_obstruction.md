# Coherent physical pairs constrain the raw monomial action

## Diagonal and tangent obstructions

Write two complex wind vectors as \(z,w\), with orthonormal mean and detail coordinates \(u=(z+w)/\sqrt2\), \(v=(z-w)/\sqrt2\). The raw monomial \(q=z^2\bar w\) has at most one nonzero diagonal point at every \(q\), since \(z=w=a\) gives \(q=a|a|^2\) and \(a=q/|q|^{2/3}\). Thus any map in this fibre that moves an exactly equal nonzero pair also creates detail.

The regular fibre action is \(z'=s e^{i\theta}z,\ w'=s^{-2}e^{2i\theta}w\). With an equal input pair, the output fraction of squared norm placed in detail is

\[
\eta'=\frac{\|v'\|^2}{\|u'\|^2+\|v'\|^2}
=\frac{1-\operatorname{sech}(3\ell)\cos\theta}{2},\qquad \ell=\log s.
\]

It is \((9\ell^2+\theta^2)/4\) to second order. For example, a 0.3-radian source rotation creates 2.233% detail energy; a 15% source dilation creates 4.095%. The total-energy and monomial-phase variant has the same singleton property on the diagonal. If \(p\) denotes the new source energy share, its corresponding fraction is \([1-2\sqrt{p(1-p)}\cos\theta]/2\), asymptotically \((p-\tfrac12)^2+\theta^2/4\). It preserves the total energy but can send coherent energy into detail.

The infinitesimal raw monomial action gives

\[
\begin{aligned}
\delta u&=\tfrac12(-\ell+3i\theta)u+\tfrac12(3\ell-i\theta)v,\\
\delta v&=\tfrac12(3\ell-i\theta)u+\tfrac12(-\ell+3i\theta)v .
\end{aligned}
\]

At equality a pure radial action changes detail three times as much as mean in norm, and a pure phase action changes detail one-third as much. More generally, if \(\|v\|\le\epsilon\|u\|\) and \(\epsilon<1/3\), then

\[
\|\delta v\|\ge\frac{1-3\epsilon}{3+\epsilon}\|\delta u\|.
\]

Apply the reverse and ordinary triangle inequalities to the two formulas, using \(\sqrt{\ell^2+9\theta^2}\le3\sqrt{9\ell^2+\theta^2}\). The statement covers all infinitesimal motions in a regular raw monomial fibre. Other layers can change the invariant, and the obstruction concerns a single declared pairing.

## A finite fixture for common gain

Ask a block to apply the common desired gain \(\lambda>0\) to both physical tokens. From a regular initial pair, the least squared Cartesian error over the entire raw monomial fibre is attained at \(\theta=0\): both angular cosine terms in the distance to \((\lambda z,\lambda w)\) are simultaneously maximal. It therefore minimizes

\[
E(s)=\|z\|^2(s-\lambda)^2+\|w\|^2(s^{-2}-\lambda)^2.
\]

The minimizer lies between \(\lambda\) and \(\lambda^{-1/2}\) because the derivative has fixed outward sign on either side. At \(\lambda=.85,1.15\) the function is strictly convex on that interval, since \(E''(s)=2\|z\|^2+2\|w\|^2s^{-6}(10-6\lambda s^2)>0\). Thus a bracketed scalar solve determines the global nearest-fibre error for this fixture. It is an evaluator, not an inverse step. At exact equality the relative error is .9540 for .85 and .9426 for 1.15, measured against the norm of the requested motion. Its small-gain limit is \(3/\sqrt{10}\), the radial projection error onto the common-gain vector.

For comparison a map conserving \(u\|v\|^2\) can use \(u'=\lambda u,v'=\lambda^{-1/2}v\). Its relative error in the same fixture is \(|\lambda^{-1/2}-\lambda|\sqrt\eta/|\lambda-1|\). The signed mean–detail monomial \(u^2\bar v\) admits \(u'=\lambda u,v'=\lambda^{-2}v\), also with error of order \(\sqrt\eta\). Each leaves zero detail exactly. A signed mean-phase invariant, with no amplitude restriction inside a suitable plateau, can use \(u'=\lambda u,v'=v\) and reach relative error \(\sqrt\eta\). These comparisons grant the stipulated actions and ignore learned readouts and support collars.

For \(q=u h(\|v\|^2)\), nonzero \(h(0)\) forces the same fixed-diagonal issue because \(q(u,0)=h(0)u\) is injective. If \(h(0)=0\) and \(h>0\) off the diagonal, the invariant permits mean scaling while leaving its direction fixed. More precisely, for \(h(t)\sim c t^k\) at zero, a smooth invertible diagonal-preserving map \((u,v)\mapsto(U,V)\) must obey \(U(u,0)=a(u)^{-2k}u\) and \(\|D_vV(u,0)n\|=a(u)\) for every unit \(n\). This follows by approaching the diagonal along \(v=\varepsilon n\) and comparing leading invariant powers. Any continuous invariant fixed under all desired mean motions along a connected diagonal region must be constant there. If it is also odd under simultaneous reversal, its constant value on a reversal-invariant such region must be zero. Thus full freedom to move coherent means necessarily weakens invariant signed donor information on those same fibres. Preserving a normalized signed mean phase leaves one coherent degree of freedom, as in the [windowed-phase construction](coherent_phase_window.md).

## NDBC training-only geometry

Read only the 24 hash-matched NDBC station-year files from 2012–2019 and their 980 eligible windows. Compare the raw training window, the registered first jitter view, and the archived monomial fit's spectral filter, position whitening, lag whitening and full odds-calibrated residual. No new or old held observations enter this diagnostic. Use a single 8 m/s physical scale across all raw stations and report the model residual in its own existing dimensionless units. The detail fraction is invariant under that common rescaling.

For even adjacent pairs in the jittered physical vectors, median \(\eta=.009915\) and 50.16% of pairs have \(\eta\le.01\). The median rises to .28408 immediately after the spectral prefilter, .45021 after lag whitening, and .47218 in the final calibrated residual. The final coherent fraction is 1.07%. The physical odd nonoverlapping interior matches this pattern, with median .009992 raw and .46347 final. The circular shifted matching also pairs the last hour to the first hour within each window. Report that seam separately: median detail fraction is .30986 in raw jittered coordinates and .93211 after calibration. It is not a one-hour physical edge.

There are 162 exact equal nonzero even pairs before jitter and 138 odd contiguous equal pairs. Under the 1% criterion, the finite common-scale fixture uses 31,462 raw even pairs. The median exact best raw-monomial error is 95.40% of requested motion for gain .85 and 94.27% for gain 1.15. The ideal signed mean-phase action leaves a median error of 5.13%, while the ideal mean times detail-energy invariant leaves 8.03% and 7.44%. The same low-detail subset is much smaller after calibration, at 671 even pairs, and its raw-fibre optimum still leaves a median 95.58% and 94.48%. These are geometric approximation errors on prescribed operations, with no fit or likelihood claim.

The fixed raw 8 m/s scale gives mean-plane norm median/p95/p99 1.005/2.200/2.578 and detail norm .0965/.2704/.4389, or a typical physical detail magnitude of .772 m/s. The raw monomial modulus is .360/3.772/6.080 at those quantiles. The final dimensionless calibrated modulus is 1.112/9.435/26.111. An illustrative mean energy plateau \([.02,4]\) covers 94.99% of raw even pairs and 94.78% of final calibrated even pairs. For a saturation \(b(e)=\lambda e/(e+e_*)\), a fixed 1 m/s detail norm on the raw chart gives \(e_*=1/128\), while \(e_*=.5\) puts the transition near the calibrated detail median. Taking a raw \(e_*=1\) would make this shear nearly dormant at typical detail values. These are training-period scale choices and can be locked before any future-site study.

[Train-only profile evaluator](../../experiments/noaa_monomial_coherence_diagnostic.py) · [Raw, stagewise, and fixture results](../../experiments/results/noaa_monomial_coherence_diagnostic.json)
