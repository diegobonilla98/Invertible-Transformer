import Init

namespace DyadicCarrier

def Position : Nat → Type
  | 0 => Unit
  | depth + 1 => Bool × Position depth

def sumAt : (depth : Nat) → (Position depth → Nat) → Nat
  | 0, f => f ()
  | depth + 1, f =>
      sumAt depth (fun i => f (false, i)) + sumAt depth (fun i => f (true, i))

def isMinus : (depth : Nat) → Position depth → Position depth → Bool
  | 0, _, _ => false
  | depth + 1, (a, i), (b, j) =>
    if a && b then !isMinus depth i j else isMinus depth i j

def agreements (depth : Nat) (i j : Position depth) : Nat :=
  sumAt depth (fun k => if isMinus depth i k = isMinus depth j k then 1 else 0)

def differs (depth : Nat) (i j : Position depth) : Nat :=
  sumAt depth (fun k => if isMinus depth i k = isMinus depth j k then 0 else 1)

theorem flip_right (a b : Bool) :
    (if a = (!b) then 1 else 0 : Nat) = (if a = b then 0 else 1) ∧
      (if a = (!b) then 0 else 1 : Nat) = (if a = b then 1 else 0) := by
  cases a <;> cases b <;> decide

theorem flip_left (a b : Bool) :
    (if (!a) = b then 1 else 0 : Nat) = (if a = b then 0 else 1) ∧
      (if (!a) = b then 0 else 1 : Nat) = (if a = b then 1 else 0) := by
  cases a <;> cases b <;> decide

theorem flip_both (a b : Bool) :
    (if (!a) = (!b) then 1 else 0 : Nat) = (if a = b then 1 else 0) ∧
      (if (!a) = (!b) then 0 else 1 : Nat) = (if a = b then 0 else 1) := by
  cases a <;> cases b <;> decide

theorem same_digit (depth : Nat) (a : Bool) (i j : Position depth) :
    agreements (depth + 1) (a, i) (a, j) = agreements depth i j + agreements depth i j ∧
      differs (depth + 1) (a, i) (a, j) = differs depth i j + differs depth i j := by
  cases a with
  | false => simp [agreements, differs, sumAt, isMinus]
  | true =>
    have same := congrArg (sumAt depth) (funext fun k => (flip_both (isMinus depth i k) (isMinus depth j k)).1)
    have opposite := congrArg (sumAt depth) (funext fun k => (flip_both (isMinus depth i k) (isMinus depth j k)).2)
    simp [agreements, differs, sumAt, isMinus, same, opposite]

theorem distinct_digit_false (depth : Nat) (i j : Position depth) :
    agreements (depth + 1) (false, i) (true, j) = differs (depth + 1) (false, i) (true, j) := by
  simp [agreements, differs, sumAt, isMinus, (flip_right _ _).1, (flip_right _ _).2, Nat.add_comm]

theorem distinct_digit_true (depth : Nat) (i j : Position depth) :
    agreements (depth + 1) (true, i) (false, j) = differs (depth + 1) (true, i) (false, j) := by
  have same := congrArg (sumAt depth) (funext fun k => (flip_left (isMinus depth i k) (isMinus depth j k)).1)
  have opposite := congrArg (sumAt depth) (funext fun k => (flip_left (isMinus depth i k) (isMinus depth j k)).2)
  simp [agreements, differs, sumAt, isMinus, same, opposite, Nat.add_comm]

def mass : Nat → Nat
  | 0 => 1
  | depth + 1 => mass depth + mass depth

theorem mass_pow (depth : Nat) : mass depth = 2 ^ depth := by
  induction depth with
  | zero => rfl
  | succ depth ih =>
    rw [mass, ih, Nat.pow_succ]
    rw [show (2 : Nat) = Nat.succ (Nat.succ 0) by rfl]
    rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_zero, Nat.zero_add]

theorem counts_diagonal (depth : Nat) (i : Position depth) :
    agreements depth i i = mass depth ∧ differs depth i i = 0 := by
  induction depth with
  | zero => constructor <;> rfl
  | succ depth ih =>
    cases i with
    | mk a k => simp [(same_digit depth a k k).1, (same_digit depth a k k).2, (ih k).1, (ih k).2, mass]

theorem counts_off_diagonal (depth : Nat) (i j : Position depth) (distinct : i ≠ j) :
    agreements depth i j = differs depth i j := by
  induction depth with
  | zero => cases i; cases j; exact False.elim (distinct rfl)
  | succ depth ih =>
    cases i with
    | mk a row =>
      cases j with
      | mk b column =>
        have same : ∀ c : Bool, (c, row) ≠ (c, column) →
            agreements (depth + 1) (c, row) (c, column) = differs (depth + 1) (c, row) (c, column) := by
          intro c gap
          have tails : row ≠ column := fun coincident => gap (congrArg (fun tail => (c, tail)) coincident)
          rw [(same_digit depth c row column).1, (same_digit depth c row column).2, ih row column tails]
        cases a <;> cases b
        · exact same false distinct
        · exact distinct_digit_false depth row column
        · exact distinct_digit_true depth row column
        · exact same true distinct

theorem quarter_block (depth : Nat) (i j : Position depth) :
    isMinus (depth + 2) (false, (true, i)) (false, (false, j)) = isMinus depth i j := by
  rfl

#print axioms counts_diagonal
#print axioms counts_off_diagonal
#print axioms quarter_block
#print axioms mass_pow

end DyadicCarrier
