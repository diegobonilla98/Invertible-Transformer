# Lean verification

[MonomialWeights.lean](MonomialWeights.lean) checks the integer-exponent weight kernel for the signed reciprocal pair action, the minimum degree of three, and a cubic invariant witness. Lean 4.3.0 compiled the file. The kernel and degree proofs use propositional extensionality, and the witness has no axioms. The polynomial-ring interpretation, ambient determinant and tail obstruction have conventional proofs. [Monomial fibre proof](../derivations/monomial_fibre.md)

[RecoverableAction.lean](RecoverableAction.lean) checks the set-theoretic part of [Theorem R1](../derivations/recoverable_actions.md). It proves an explicit fibre preimage formula, both inverse identities, and the equivalence between bijectivity of the transport and bijectivity of the induced map on the image of its statistic. It works with abstract invertible actions and equivariance. The proof uses the Lean core library.

Run from the repository root with the Lean executable from the [official Lean 4.3.0 release](https://github.com/leanprover/lean4/releases/tag/v4.3.0).

~~~powershell
lean --version
lean proofs/formal/RecoverableAction.lean
~~~

The Windows verification ran Lean 4.3.0, commit 8e5cf6466061, on 2026-12-02 and exited 0. The official archive used was lean-4.3.0-windows.tar.zst, 190,693,840 bytes. Its measured SHA-256 was B480D7B023B1CFE1A19A7411CA33DE53C8586DE9C95635EACA0069953AAFB360.

~~~text
'RecoverableAction.fibre_preimage' does not depend on any axioms
'RecoverableAction.inverse_left' does not depend on any axioms
'RecoverableAction.inverse_right' does not depend on any axioms
'RecoverableAction.bijective_iff' does not depend on any axioms
~~~

The chain rule, determinant factorization, numerical implementation and expressivity results have conventional proofs and remain outside this Lean check.

[HomogeneousCharacters.lean](HomogeneousCharacters.lean) checks the common total charge and strict off-diagonal support of the default two-character positive cone. It also checks the minimum total of seven for two distinct same-side rows with exponents at least two, and the explicit diagonal-frequency exception for the opposite-side rows. Lean 4.3.0 compiled all statements. The common-charge and positive-cone lemmas use propositional extensionality, and the other two lemmas use no axioms. The real angular transport, determinant, and conditional KL arguments are conventional proofs. [Probability and scope](../derivations/mixed_companion_harmonic.md)

~~~powershell
lean proofs/formal/HomogeneousCharacters.lean
~~~

[SharedSummary.lean](SharedSummary.lean) checks reconstruction of a token from its initial value and all broadcast summaries in a finite stack. It also checks that equal receiver inputs and equal transcripts force equal receiver outputs. Both proofs compiled on the same Lean release, exited 0 and have no axioms. The use of Borsuk–Ulam to obtain collisions, the dimension bound and the Jacobian consequences have conventional proofs. [Theorem C1](../derivations/shared_summary_obstruction.md)

~~~powershell
lean proofs/formal/SharedSummary.lean
~~~

[GuardedFibre.lean](GuardedFibre.lean) checks recoverable guards and both inverse compositions for a parallel chart with any finite or infinite index type. Assume each frozen coordinate action preserves its plateau, fixes its exterior and comes with a two-sided scalar inverse. A whole-vector controller may depend jointly on every guard and a preserved frame. The forward and inverse guard lemmas use no axioms. The function identities use Lean's Quot.sound via function extensionality. Lean 4.3.0 compiled the file and exited 0. The real scalar spline formulas, polar frame, smooth extension and determinant remain covered by conventional proofs. [Pair-polar derivation](../derivations/pair_polar_transport.md)

~~~powershell
lean proofs/formal/GuardedFibre.lean
~~~

[ConflictMatching.lean](ConflictMatching.lean) checks that two distinct local winners under an asymmetric score comparison cannot share an endpoint, and that two frozen pair actions on disjoint supports commute pointwise. It also checks the two-threshold route used by the noncompact quadrant chart. Assume each priority class is disjoint and every eligible high-priority edge blocks adjacent low-priority edges. Two active edges cannot then share a vertex. Lean 4.3.0 compiled all three statements. Both disjointness theorems have no axioms. The function equality uses the standard Lean classical and quotient axioms reported by the file. The smooth gates, their invariance and the ambient determinant use conventional proofs. [Local competition](../derivations/localized_chamber_transport.md) · [Quadrant chart](../derivations/noncompact_quadrant_route.md)

~~~powershell
lean proofs/formal/ConflictMatching.lean
~~~

[WalshHeads.lean](WalshHeads.lean) checks that the two- and four-head integer sign charts square to \(H I\). Lean 4.3.0 compiled both identities without axioms. The result verifies the fixed coefficient tables for the Walsh right inverse. The continuous Jacobian, adaptive weighting and floating-point implementation use conventional proofs and independent numerical audits. [Overlapping head proof](../derivations/overlapping_character_heads.md)

~~~powershell
lean proofs/formal/WalshHeads.lean
~~~

[DyadicCarrier.lean](DyadicCarrier.lean) generalizes the discrete sign check to all finite binary depths. Identical Walsh rows agree at every position, and distinct rows have equal agreement and disagreement counts. The first pair of dyadic quarters contains the unscaled smaller Walsh sign chart. Lean 4.3.0 compiled the count statements with its standard quotient and propositional extensionality axioms, and the quarter identity without axioms. The real normalization, spectral perturbation estimates and guarded Cartesian pullbacks use conventional proofs. [Carrier proof](../derivations/carrier_triangular_banded.md)

~~~powershell
lean proofs/formal/DyadicCarrier.lean
~~~

[IncidenceCharacters.lean](IncidenceCharacters.lean) checks cancellation between the signed columns on every edge and proves that the complete Gram has zero off-diagonal entries and twice the incident-edge count on the diagonal, for arbitrary finite loopless edge lists. Repeated edges count separately. Lean 4.3.0 compiled both aggregate statements and reported its standard classical and quotient axioms. The implementation and continuous transport bounds have separate proofs. [Incidence geometry](../derivations/extensive_character_conditioning.md)

The same file checks every edge coefficient of the shared-pair weighted ordinary and complementary Grams. Off-diagonal coefficients vanish for both matrices, and the complementary diagonal has coefficients (+2) and (-2) on the first and second endpoint of each edge. Lean checks the signed integer coefficient lists. The weighted real sums, circle density separation and ambient transport bounds use conventional proofs. [Pair metric derivation](../derivations/pair_metric_cycle_phase.md)

~~~powershell
lean proofs/formal/IncidenceCharacters.lean
~~~
