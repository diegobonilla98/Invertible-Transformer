# Scope of a preserved conditioning partition

## I1. Recoverable invariant statistics give a local fibre split

Let \(F\) be a diffeomorphism and \(\pi\) a smooth statistic of rank \(r\), constant in neighborhoods of \(x\) and \(F(x)\). Assume \(\pi\circ F=\eta\circ\pi\) for a smooth map \(\eta\) on the statistic image. The constant-rank theorem supplies domain and range coordinates \((u,v)\), \((u',v')\), where \(u\) and \(u'\) parameterize the corresponding local statistic images. In those coordinates \(u'=\widetilde\eta(u)\) is independent of \(v\). The layer takes the form

\[
(u,v)\longmapsto(\widetilde\eta(u),h(u,v)).
\]

In the invariant case the two charts may use the same local statistic parameterization and \(u'=u\). Thus a nontrivial invariant conditioner necessarily retains locally \(r\) smooth coordinates where its rank is regular. An explicit fixed subset of the original token or channel coordinates does not follow. The theorem does not give a single global coordinate system crossing singular rank strata. In the noninvariant case the statistic can change and remain exactly recoverable. [Ambient Jacobian without rank assumptions](recoverable_actions.md)

## I2. Any nonstationary autonomous flow has local unchanged coordinates

Let \(V\) be a smooth vector field and \(x_0\) a point with \(V(x_0)\ne0\) in dimension \(m\ge2\). Choose a smooth hypersurface through \(x_0\) transverse to \(V\), parameterized by \(g(v)\). For small \(s,v\), the map \(K(s,v)=\Phi_s(g(v))\) has invertible derivative at \((0,0)\), since the columns tangent to the hypersurface and \(V(x_0)\) form a basis. Local inversion and the flow law give

\[
K^{-1}\circ\Phi_t\circ K(s,v)=(s+t,v)
\]

for small enough times and points that remain in the chart. The transverse coordinates stay fixed locally. A ban on every local smooth preserved coordinate is therefore incompatible with a nonstationary exact autonomous flow map in dimension at least two. This does not imply a globally accessible invariant, and it does not apply to arbitrary compositions of different fields. The original task's Cartesian split requirement remains meaningful.

## I3. Permutation equivariance preserves exact equality classes

Let \(P\) transpose tokens \(i,j\) and let \(F\) be equivariant. Equality \(X_i=X_j\) is equivalent to \(PX=X\), so it implies \(PF(X)=F(X)\). If \(F\) is bijective, its inverse is also permutation equivariant and gives the reverse implication. Thus every exact duplicate class of token rows is unchanged by a permutation-equivariant bijection or any stack of them. A transform that differentiates initially identical rows by an external index must break token-only symmetry or treat that index as equivariant input metadata. For a continuous distribution these equality strata can have measure zero, so the statement alone does not establish a density approximation obstruction.
