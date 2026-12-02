# Local key preservation limits token exchange

## Exact and approximate preserved keys

Let \(F\colon\mathbb R^{N\times D}\to\mathbb R^{N\times D}\) be \(C^1\), and fix distinct receiver and donor indices \(i\) and \(j\). Suppose a \(C^1\) token-local score \(k\colon\mathbb R^D\to\mathbb R^s\) can be recovered by \(k(F_i(X))=k(X_i)\) on an open set. Set \(J_{ij}=D_jF_i(X)\) and \(B=Dk(F_i(X))\). Differentiating with respect to the donor gives \(B J_{ij}=0\). Thus

\[
\operatorname{rank}J_{ij}\le D-\operatorname{rank} B .
\]

The same statement holds for a known score update \(k(F_i(X))=h_i(k(X_i))\) that uses no donor variable. Concatenating heads' scores gives the rank of the joint score differential. A full-feature-rank token exchange at a point requires that the joint score has zero first derivative at its output. The obstruction applies to any stack with the same preserved score, irrespective of how many intermediate communication channels it uses.

For an approximate score update, suppose the residual \(e(X)=k(F_i(X))-h_i(k(X_i))\) satisfies \(\|D_j e(X)\|_2\le\epsilon\). If \(B\) has rank \(s_0>0\) and least nonzero singular value \(g\), then

\[
\sigma_{D-s_0+1}(J_{ij})\le\epsilon/g .
\]

Indeed the orthogonal projection \(P=B^\dagger B\) onto the row space of \(B\) satisfies \(\|P J_{ij}\|\le\epsilon/g\). The complementary operator \((I-P)J_{ij}\) has rank at most \(D-s_0\). The best low-rank approximation characterization of singular values gives the bound. This uses a derivative bound on the preservation error. Small errors in score values alone do not control that derivative.

A separate value obstruction requires only Lipschitz continuity of \(k\). If \(\|e(X)\|\le\delta\) and \(k\) has Lipschitz constant \(L>0\) on a set containing the candidate and target receiver values, then the target \(T_i(X)=X_j\) satisfies

\[
\|F_i(X)-T_i(X)\|\ge
\max(0,\ \|k(X_j)-h_i(k(X_i))\|-\delta)/L .
\]

The bound follows by the triangle inequality. These results identify a local restriction orthogonal to the total shared-summary dimension. Even unlimited attention width does not recover the missing output directions when a regular token-local key is preserved by the same map.

## Preserving only the multiset of keys

Suppose instead that the unordered multiset of token keys is invariant. For a fixed input with pairwise distinct \(k(X_i)\), each \(k(F_i(X))\) equals one of finitely many distinct values. The induced key-label permutation is locally constant over inputs in the distinct-key region by continuity. Along any continuous homotopy from the identity that preserves the key multiset for each input, even with repeated keys, each output key takes values in a fixed finite set. Every coordinate key therefore stays constant along the homotopy.

Consider a single smooth map \(F\) with the same multiset invariance. If \(F\) agrees with the identity anywhere in a connected component of the distinct-key region, its induced key-label permutation is the identity throughout that component. For the scalar score \(k(x)=x_1\), every strict order of the \(N\) first coordinates defines a convex component. Every such component contains inputs arbitrarily close to a tie. A gate that turns the whole map into the identity on an open neighborhood of any tie in each component cannot implement a nonidentity key-label permutation inside that component. This conclusion needs identity of the key labels at one input per component. It does not impose that the full output state be the identity at every tie.

When a fixed permutation is allowed on a component, differentiating \(k(F_i(X))=k(X_{\pi(i)})\) still gives the rank restriction for donors other than \(\pi(i)\). In the case \(j=\pi(i)\), the derivative equation is instead \(B J_{ij}=Dk(X_j)\), and a full-value transfer is possible.

## Architectural consequences

The recoverable invariant sorting mechanism uses token-local radial keys and phase-only actions, so each nonflat key consumes local value directions. The pair-polar map has no preserved regular per-token key on any neighborhood of its full-rank exchange witness. It preserves a joint pair frame and guarded chart labels, which falls outside the local-score assumption. Fixed external positional scores have zero state derivative. Stage-dependent scores, recovery from the full output or a derived chart, and an explicitly recoverable reassignment of score labels are possible alternatives to a layer that keeps a nonflat local score at its own position. Engineering a smooth, learned matching from such an alternative remains open. [Invariant sorting](sorted_routing.md) · [Pair-polar full-rank witness](pair_polar_transport.md) · [Shared-summary bound](shared_summary_obstruction.md)
