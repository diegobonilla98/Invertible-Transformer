# Radial twist support required by a bilateral distortion budget

On an annulus consider \(F(r,\theta)=(r,\theta+\phi(r))\) for a differentiable radial angle. In pair coordinates the same construction applies to \(\exp(J\phi(\|z\|))z\), with \(J\) orthogonal and skew symmetric. In an orthonormal rotating frame the differential is a shear of size \(|r\phi'(r)|\). The radial unit vector and the unit angular direction span the two-dimensional shear, and all other singular values are one. Thus \(\max(\|DF\|,\|DF^{-1}\|)=\exp(\operatorname{arsinh}(|r\phi'(r)|/2))\).

If both norms are at most \(e^b\) throughout \([r_{\rm in},r_{\rm out}]\), then \(|r\phi'(r)|\le 2\sinh b\). Integrating yields

\[
|\phi(r_{\rm out})-\phi(r_{\rm in})|
\le 2\sinh b\log\frac{r_{\rm out}}{r_{\rm in}} .
\]

Changing a quarter-turn to identity requires \(r_{\rm out}/r_{\rm in}\ge \exp(\pi/(4\sinh b))\). A logarithmic angle schedule attains equality as a piecewise-smooth map. Smoothing the two ends yields globally \(C^1\) radial twists arbitrarily close to this radius threshold from above. Hence adjusting a differentiable radial collar alone cannot remove the exponential-in-\(1/b\) radius separation for this class. Damelin and Fefferman construct near-isometric slow twists using the same weighted angle derivative idea. Gutlyanskiĭ and Martio study sharp rotation estimates and extremizing logarithmic spirals. The result here sets the radius requirement in the bilateral norm convention used for the localized matching construction. [Slow twists](https://arxiv.org/pdf/1411.2451#page=7) · [Rotation estimates and spirals](https://doi.org/10.1090/S1088-4173-01-00060-1) · [Localized matching](localized_chamber_transport.md)

A weaker dimension-free limitation applies to general compactly supported maps. Suppose \(F\) and \(F^{-1}\) are globally \(L\)-Lipschitz and \(F\) fixes every point outside a radius-\(R\) ball. For \(\|x\|\le R\) and nonzero \(d=F(x)-x\), take the two fixed anchors \(\pm R d/\|d\|\) using continuity at the sphere. The difference between the two changes in squared distance is \(4R\|d\|\) in absolute value. Each squared-distance change is bounded by \((L^2-1)\) times the original squared distance. The sum of both original squared distances is \(2(R^2+\|x\|^2)\). Therefore

\[
\|F(x)-x\|\le (L^2-1)\frac{R^2+\|x\|^2}{2R}\le (L^2-1)R .
\]

This rules out a fixed positive displacement under an arbitrarily tight bilateral distortion budget on a fixed support. It does not impose the radial exponential bound on general networks or on maps whose support is not confined to such a ball.
