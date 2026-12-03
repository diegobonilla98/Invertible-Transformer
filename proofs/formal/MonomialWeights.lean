import Lean

namespace MonomialWeights

def zeroWeights (a b c d : Nat) : Prop :=
  a + b = 2 * (c + d) ∧ a + 2 * c = b + 2 * d

theorem weightKernel (a b c d : Nat) :
    zeroWeights a b c d ↔
      (a = 2 * d ∧ b = 2 * c) := by
  have twice (n : Nat) : 2 * n = n + n := by
    rw [show 2 = Nat.succ 1 from rfl, Nat.succ_mul, Nat.one_mul]
  constructor
  · intro h
    have radial := h.1
    have angular := h.2
    have same : (a + a) + (b + 2 * c) = (2 * d + 2 * d) + (b + 2 * c) := by
      calc
        _ = (a + b) + (a + 2 * c) := by
          simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
        _ = (2 * (c + d)) + (b + 2 * d) := by rw [radial, angular]
        _ = _ := by
          rw [Nat.mul_add]
          simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
    have source : a = 2 * d := by
      apply Nat.eq_of_mul_eq_mul_left (show 0 < 2 by decide)
      rw [twice a, twice (2 * d)]
      exact Nat.add_right_cancel same
    have target : b = 2 * c := by
      rw [source, Nat.mul_add, Nat.add_comm (2 * c) (2 * d)] at radial
      exact Nat.add_left_cancel radial
    exact ⟨source, target⟩
  · intro h
    have source := h.1
    have target := h.2
    unfold zeroWeights
    constructor
    · rw [source, target, Nat.mul_add, Nat.add_comm (2 * c) (2 * d)]
    · rw [source, target, Nat.add_comm (2 * d) (2 * c)]

theorem leastNonconstantDegree (a b c d : Nat)
    (active : 0 < c + d)
    (invariant : zeroWeights a b c d) :
      3 ≤ a + b + c + d := by
  have kernel := (weightKernel a b c d).mp invariant
  have source := kernel.1
  have target := kernel.2
  have degree : a + b + c + d = 3 * (c + d) := by
    calc
      _ = 2 * c + 2 * d + (c + d) := by
        rw [source, target]
        simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]
      _ = 2 * (c + d) + (c + d) := by rw [Nat.mul_add]
      _ = _ := (Nat.succ_mul 2 (c + d)).symm
  rw [degree]
  exact Nat.mul_le_mul_left 3 (Nat.succ_le_of_lt active)

theorem cubicWitness :
    zeroWeights 2 0 0 1 ∧ 2 + 0 + 0 + 1 = (3 : Nat) := by
  constructor
  · exact ⟨rfl, rfl⟩
  · rfl

#print axioms weightKernel
#print axioms leastNonconstantDegree
#print axioms cubicWitness

end MonomialWeights
