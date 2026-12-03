import Init

namespace HomogeneousCharacters

def firstFrequency (a b : Nat) : Nat := 2 * a + 3 * b

def secondFrequency (a b : Nat) : Nat := 5 * a + 4 * b

theorem charge (a b : Nat) :
    firstFrequency a b + secondFrequency a b = 7 * (a + b) := by
  unfold firstFrequency secondFrequency
  rw [Nat.mul_add]
  calc
    (2 * a + 3 * b) + (5 * a + 4 * b) =
        (2 * a + 5 * a) + (3 * b + 4 * b) := by
          simp [Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]
    _ = 7 * a + 7 * b := by rw [← Nat.add_mul, ← Nat.add_mul]

theorem positiveCone (a b : Nat) (active : 0 < a + b) :
    0 < firstFrequency a b ∧ firstFrequency a b < secondFrequency a b := by
  have lessA : a ≤ 2 * a := by
    have h := Nat.mul_le_mul_right a (show 1 ≤ 2 by decide)
    rw [Nat.one_mul] at h
    exact h
  have lessB : b ≤ 3 * b := by
    have h := Nat.mul_le_mul_right b (show 1 ≤ 3 by decide)
    rw [Nat.one_mul] at h
    exact h
  have extraA : a ≤ 3 * a := by
    have h := Nat.mul_le_mul_right a (show 1 ≤ 3 by decide)
    rw [Nat.one_mul] at h
    exact h
  have extra : 0 < 3 * a + b := Nat.lt_of_lt_of_le active (Nat.add_le_add_right extraA b)
  have relation : firstFrequency a b + (3 * a + b) = secondFrequency a b := by
    unfold firstFrequency secondFrequency
    calc
      (2 * a + 3 * b) + (3 * a + b) = (2 * a + 3 * a) + (3 * b + 1 * b) := by
        simp [Nat.add_comm, Nat.add_left_comm, Nat.add_assoc]
      _ = 5 * a + 4 * b := by rw [← Nat.add_mul, ← Nat.add_mul]
  refine ⟨Nat.lt_of_lt_of_le active (Nat.add_le_add lessA lessB), ?_⟩
  rw [← relation]
  have h := Nat.add_lt_add_left extra (firstFrequency a b)
  rw [Nat.add_zero] at h
  exact h

theorem sameSideMinimum
    (m n p q total : Nat)
    (mMin : 2 ≤ m)
    (pMin : 2 ≤ p)
    (firstSide : m < n)
    (secondSide : p < q)
    (firstCharge : m + n = total)
    (secondCharge : p + q = total)
    (distinct : m ≠ p) :
    7 ≤ total := by
  cases Nat.lt_or_ge m p with
  | inl order =>
    have pThree : 3 ≤ p :=
      Nat.le_trans (Nat.succ_le_succ mMin) (Nat.succ_le_of_lt order)
    have qFour : 4 ≤ q :=
      Nat.le_trans (Nat.succ_le_succ pThree) (Nat.succ_le_of_lt secondSide)
    rw [← secondCharge]
    exact Nat.add_le_add pThree qFour
  | inr order =>
    have strict : p < m := Nat.lt_of_le_of_ne order (fun equal => distinct equal.symm)
    have mThree : 3 ≤ m :=
      Nat.le_trans (Nat.succ_le_succ pMin) (Nat.succ_le_of_lt strict)
    have nFour : 4 ≤ n :=
      Nat.le_trans (Nat.succ_le_succ mThree) (Nat.succ_le_of_lt firstSide)
    rw [← firstCharge]
    exact Nat.add_le_add mThree nFour

theorem diagonalException :
    ((2 + 5 : Nat), (5 + 2 : Nat)) = (7, 7) := by
  decide

#print axioms charge
#print axioms positiveCone
#print axioms sameSideMinimum
#print axioms diagonalException

end HomogeneousCharacters
