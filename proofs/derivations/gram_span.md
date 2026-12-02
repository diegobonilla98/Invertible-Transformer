# Exact common scaling of a moving token span

This extends [the rank-one Gram map](gram_adaptive.md) to a \(k\)-dimensional moving span. Its implementation for \(k=2\) uses only small contractions, a determinant of order two and an explicit real cubic branch. The Cartesian formulas are smooth across rank changes and do not compute a pseudoinverse.

## Forward map

Fix \(V\in\mathbb R^{D\times k}\) with \(\|V\|_{\mathrm{op}}\le1\), and \(|\gamma|\le b<1\). Put \(\beta=k^k\gamma\). For \(Z=XV\) of rank \(k\), let \(P_Z\) be the orthogonal projection onto \(\operatorname{col} Z\), \(P=\|P_ZX\|_F^2\), \(Q=\|(I-P_Z)X\|_F^2\), \(A=1+P+Q\), and \(s=\det(Z^\top Z)\). Define \(r=1+\beta s/A^k\) and \(Y=[I+(\sqrt r-1)P_Z]X\).

The determinant inequality \(s\le(\|Z\|_F^2/k)^k\le(P/k)^k\) gives \(1-b\le r\le1+b\). Its exact cancellation at singular \(Z\) is seen using \(U=X/\sqrt A\), \(Z_u=UV\), \(K=Z_u^\top Z_u\). The formula valid for every rank is

\[
F(X)=X+\frac{\beta}{1+\sqrt{1+\beta\det K}}\,
Z_u\operatorname{adj}(K)Z_u^\top X.
\]

If \(K\) is singular, its adjugate maps into \(\ker K=\ker Z_u\), so the second term is zero. Its first derivative also vanishes there. For rank \(k-1\), \(\det K\,P_Z\) vanishes quadratically as the smallest singular value tends to zero, and near lower rank it does so at least quadratically as well. More explicitly, on the full-rank set \(\|Z_u\operatorname{adj}(K)Z_u^\top\|_{\rm op}=\det K\le C \sigma_{\min}(Z_u)^2\) on a bounded neighborhood. The largest distance from a rank-deficient \(Z_u\) to \(Z_u+H\) in its smallest singular value is at most \(\|H\|_{\rm op}\). The polynomial formula then has zero differential at the rank-deficient point.

## Scalar inverse and exact volume

On a full-rank fibre, the span, \(Q\), and \(c=s/P^k\) are invariant. With \(a=1+Q\) and \(t=P/(a+P)\), the active energy follows

\[
P'=P\bigl(1+\beta c\,t^k\bigr),\qquad
\frac{dP'}{dP}=1+\beta c\,t^k\bigl[1+k(1-t)\bigr].
\]

Since \(|\beta c|\le b\) and the function \(t^k[1+k(1-t)]\) increases from zero to one on \([0,1]\), the derivative is positive and the image is the full positive ray. Rank-deficient points stay fixed. Thus it remains to recover the scale for any full-rank output.

Form \(U'=Y/\sqrt{A'}\) with \(A'=1+\|Y\|_F^2\), \(Z'_u=U'V\), \(K'=(Z'_u)^\top Z'_u\), \(H'=\det K'\), and \(S'=(U')^\top Z'_u\). Define \(h'=H'-\operatorname{tr}(\operatorname{adj}K'\,(S')^\top S')\). On the full-rank set \(h'=H'a/A'\) with the same invariant \(a\); the polynomial expression is valid everywhere. Put \(d=r-1\) and \(w=da/A'\). Then \(rA=A'+da=A'(1+w)\), and \(s'=r^k s\). Hence

\[
w(1+w)^k=\beta h',\qquad
d=\frac{\beta H'}{(1+w)^k},
\]

where \(w>-1/(k+1)\). For a forward image, \(1+w=rA/A'>0\) and \([1+(k+1)w]/(1+w)=(dP'/dP)/r>0\), so the known scale lies on this branch. The right-hand side belongs to the range of the branch because \(h'\le(a/(a+P'))(P'/[k(a+P')])^k\le(k+1)^{-k-1}\), and \(|\gamma|\le b<1\) gives a uniform margin from the minimal branch value. The selected root in \(w\) is smooth by the inverse function theorem on this interval, including \(h'=0\). Retraction to \(X\) uses the negative correction

\[
Y-\frac{\beta\,Z'_u\operatorname{adj}(K')(Z'_u)^\top Y}
{(1+w)^k\sqrt{1+d}(1+\sqrt{1+d})}.
\]

At \(k=2\) the branch is explicit. Write \(h=\beta h'\) and \(u=\sqrt{27|h|/4}\). It is \(w=\frac43\sinh^2(\operatorname{asinh}(u)/3)\) for \(h\ge0\), and \(w=-\frac43\sin^2(\arcsin(u)/3)\) for \(h\le0\). These identities follow from the triple-angle formulas or by substitution into \(w(1+w)^2=h\). The implementation differentiates the real branch through \(dw/dh=1/[(1+w)(1+3w)]\), which is exact and finite at zero. It avoids differentiating separately through the square root at \(h=0\). The general equation has degree \(k+1\). This project has implemented the degree-three branch and makes no complexity claim for a large rank nonlinear root solve.

For the volume formula, pick a fixed orthogonal feature basis on the columns of \(V\), and choose local orthonormal frames \(W,W_\perp\) for the moving span and its complement. Let \(B\in\mathrm{GL}(k)\) be the coordinates of the first \(k\) columns, so their token matrix is \(WB\). Differentiate \(WB\) and project onto \(W_\perp\). The tangent block from Grassmann coordinates is \((W_\perp^\top dW)B\) and contributes the factor \(|\det B|^{N-k}\) since it right-multiplies each of \(N-k\) rows by \(B\). The \(W\) block gets \(dB\) with unit coefficient. Changing coordinates on the remaining columns holding \(W\) fixed is orthogonal and contributes no additional factor. Thus local ambient volume is \(|\det B|^{N-k}\) times a positive Grassmann chart density and Lebesgue measure on the data coefficients. Holding the span and all \(W_\perp\) data coefficients fixed, \(F\) multiplies the \(kD\) projected coefficients by \(\rho=\sqrt r\), while \(B\) multiplies by \(\rho\). Euler differentiation in the active coefficients gives a radial correction \(1+k\beta s a/(r A^{k+1})\). Therefore

\[
\det DF(X)=r^{k(N+D-k)/2}
\left(1+\frac{k\beta s a}{r A^{k+1}}\right)>0.
\]

The second factor is the positive radial derivative divided by \(r\). The chart ratio contributes \(\rho^{k(N-k)}\), producing the displayed total exponent. At rank loss, both sides tend to one by the Cartesian extension. For inverse evaluation the parenthetical correction beyond one is \(k w/(1+w)\). This follows by \(rA=A'(1+w)\) and \(w(1+w)^k=\beta h'\). The inverse determinant is the negative recovered forward logdet.

## Conditioning, cost and limits

Both Cartesian formulas express \(F=X+\mathcal A(U)X\) and \(F^{-1}=Y+\mathcal B(U')Y\) with bounded coefficient derivatives. For fixed \(k,b\), the determinant and adjugate on \(K\) have uniformly bounded derivatives on \(\|U\|_F\le1\), \(\|V\|_{\mathrm{op}}\le1\). The inverse scalar branch stays a positive distance from its critical point depending on \(k,b\), and \(1+d\ge1-b\). As in the rank-one proof, the factor from differentiating the normalized data cancels growth in \(\|X\|\). Both maps are bi-Lipschitz globally with constants depending on \(k,b\) and independent of \(N,D\). The contractions cost \(O(NDk+(N+D)k^2)\), in addition to the determinant and adjugate on the small matrix and the scalar inversion. The rank-two implementation uses a fixed elementary algebra path in both directions and costs \(O(ND)\). No decomposition of the token matrix occurs.

The construction still preserves the token column span. Area-based gating is conservative: near rank loss it forces no change, and at large feature dimension a probe occupying a small fraction of total energy gives attenuation to the power \(k\). Shared rank-two scaling does not offer two independent gains. The model preserves every probe's relative direction and does not have evidence of a practical advantage over sequential rank-one maps. It serves as an exact multimode mathematical extension.

The [implementation](../../src/candidates/gram_span.py) and [CPU audit](../../experiments/gram_span_checks.py) cover trainable and fixed bases, rank drops in either input or basis, \(N=1\), both gain signs, and independent round trips. The maximum audited forward full FP64 Jacobian error was \(1.03\cdot10^{-15}\). A negative-gain square fixture scaled by \(10^{60}\) showed 0.899 relative Gram change with zero displayed logdet discrepancy. The independent QR projector agreed with the projection-free result at full-rank points. [Raw checks](../../experiments/results/gram_span_checks.json)
