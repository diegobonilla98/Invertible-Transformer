# Lean verification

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
