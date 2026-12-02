import Init

namespace GuardedFibre

structure Model (I : Type u) (A : Type v) (G : Type w) (U : Type x) (P : Type y) where
  active : I → A → Prop
  activeDecision : ∀ i a, Decidable (active i a)
  guard : I → A → G
  plateau : I → G
  table : U → (I → G) → P
  move : P → I → A → A
  undo : P → I → A → A
  activeImage : ∀ p i a, active i a → active i (move p i a)
  fixedOutside : ∀ p i a, ¬active i a → move p i a = a
  guardPlateau : ∀ i a, active i a → guard i a = plateau i
  leftInverse : ∀ p i a, undo p i (move p i a) = a
  rightInverse : ∀ p i a, move p i (undo p i a) = a

variable {I : Type u} {A : Type v} {G : Type w} {U : Type x} {P : Type y}
variable (d : Model I A G U P)

theorem forward_guard (p : P) (i : I) (a : A) :
    d.guard i (d.move p i a) = d.guard i a := by
  cases d.activeDecision i a with
  | isTrue inside =>
      rw [d.guardPlateau i (d.move p i a) (d.activeImage p i a inside), d.guardPlateau i a inside]
  | isFalse outside => rw [d.fixedOutside p i a outside]

theorem inverse_guard (p : P) (i : I) (a : A) :
    d.guard i (d.undo p i a) = d.guard i a := by
  have preserved := forward_guard d p i (d.undo p i a)
  rw [d.rightInverse] at preserved
  exact preserved.symm

def signature (a : I → A) : I → G := fun i => d.guard i (a i)

def forward (u : U) (a : I → A) : I → A :=
  fun i => d.move (d.table u (signature d a)) i (a i)

def inverse (u : U) (a : I → A) : I → A :=
  fun i => d.undo (d.table u (signature d a)) i (a i)

theorem forward_signature (u : U) (a : I → A) :
    signature d (forward d u a) = signature d a :=
  funext fun i => forward_guard d (d.table u (signature d a)) i (a i)

theorem inverse_signature (u : U) (a : I → A) :
    signature d (inverse d u a) = signature d a :=
  funext fun i => inverse_guard d (d.table u (signature d a)) i (a i)

theorem inverse_forward (u : U) (a : I → A) :
    inverse d u (forward d u a) = a := by
  unfold inverse
  rw [forward_signature d u a]
  exact funext fun i => d.leftInverse (d.table u (signature d a)) i (a i)

theorem forward_inverse (u : U) (a : I → A) :
    forward d u (inverse d u a) = a := by
  unfold forward
  rw [inverse_signature d u a]
  exact funext fun i => d.rightInverse (d.table u (signature d a)) i (a i)

#print axioms forward_guard
#print axioms inverse_guard
#print axioms inverse_forward
#print axioms forward_inverse

end GuardedFibre
